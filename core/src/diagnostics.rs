//! On-demand leak & orphan introspection helpers for [`Player`](crate::Player).
//!
//! All inspection is computed strictly when called (zero overhead during normal ticks/frames).

use crate::avm2::Class;
use crate::avm2::Domain;
use crate::avm2::dynamic_map::DynamicKey;
use crate::avm2::object::{LoaderStream, Object, TObject as _};
use crate::avm2::property::Property;
use crate::avm2::scope::ScopeChain;
use crate::avm2::script::TranslationUnit;
use crate::character::Character;
use crate::context::UpdateContext;
use crate::display_object::{
    DisplayObject, TDisplayObject, TDisplayObjectContainer, TInteractiveObject,
};
use crate::loader::MovieLoaderVMData;
use crate::player::PlayerRuntimeStats;
use either::Either;
use fnv::{FnvHashMap, FnvHashSet};
use gc_arena::Gc;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;

/// A grouped bucket of live orphaned display objects.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct OrphanBucket {
    /// Ruffle display-object variant (`"MovieClip"`, `"LoaderDisplay"`, `"Bitmap"`, etc.).
    pub kind: String,
    /// AVM2 class QName (e.g. `"flash.display::Sprite"`, `"com.moviestarplanet::..."`), or `"<none>"`.
    pub class_name: String,
    /// Owning SWF URL (`movie().url()`).
    pub movie_url: String,
    /// Explicit instance name, or `"instance*"` when auto-generated (`instance<digits>`).
    pub name: String,
    /// Number of live orphans in this bucket.
    pub count: usize,
    /// Number of `MovieClip` orphans in this bucket with `playing() == true`.
    pub playing_count: usize,
    /// Maximum `total_frames` (`header_frames()`) among `MovieClip`s in this bucket.
    pub max_total_frames: u16,
    /// Sample `current_frame()` from the first `MovieClip` in this bucket.
    pub sample_current_frame: u16,
    /// Total display objects (including descendants) rooted under orphans in this bucket.
    pub subtree_objects: usize,
}

/// Summary of `OrphanManager` state grouped by `(kind, class_name, movie_url, normalized_name)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct OrphanSummary {
    /// Raw entry count in `OrphanManager` (including dead weak refs or reparented entries).
    pub total_entries: usize,
    /// Number of upgraded entries with `parent().is_none()`.
    pub live_orphans: usize,
    /// Number of live `MovieClip` orphans currently playing (`playing() == true`).
    pub playing_orphans: usize,
    /// Grouped buckets sorted by `count` descending.
    pub buckets: Vec<OrphanBucket>,
}

impl OrphanSummary {
    /// Returns only buckets whose `count` grew compared to `baseline`, with delta counts
    /// sorted by growth descending. Ideal for diffing job N vs job M in leak assertions.
    pub fn diff(&self, baseline: &OrphanSummary) -> Vec<OrphanBucket> {
        let mut base_map: BTreeMap<(&str, &str, &str, &str), &OrphanBucket> = BTreeMap::new();
        for b in &baseline.buckets {
            base_map.insert(
                (
                    b.kind.as_str(),
                    b.class_name.as_str(),
                    b.movie_url.as_str(),
                    b.name.as_str(),
                ),
                b,
            );
        }

        let mut grown = Vec::new();
        for cur in &self.buckets {
            let key = (
                cur.kind.as_str(),
                cur.class_name.as_str(),
                cur.movie_url.as_str(),
                cur.name.as_str(),
            );
            let base = base_map.get(&key).copied();
            let base_count = base.map_or(0, |b| b.count);
            if cur.count > base_count {
                grown.push(OrphanBucket {
                    kind: cur.kind.clone(),
                    class_name: cur.class_name.clone(),
                    movie_url: cur.movie_url.clone(),
                    name: cur.name.clone(),
                    count: cur.count - base_count,
                    playing_count: cur
                        .playing_count
                        .saturating_sub(base.map_or(0, |b| b.playing_count)),
                    max_total_frames: cur.max_total_frames,
                    sample_current_frame: cur.sample_current_frame,
                    subtree_objects: cur
                        .subtree_objects
                        .saturating_sub(base.map_or(0, |b| b.subtree_objects)),
                });
            }
        }
        sort_orphan_buckets(&mut grown);
        grown
    }

    /// Formats a compact human-readable table of top orphan buckets (up to `max_rows`).
    pub fn format_table(&self, max_rows: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "orphans: live={} (raw={}, playing={}, buckets={})",
            self.live_orphans,
            self.total_entries,
            self.playing_orphans,
            self.buckets.len()
        );
        for b in self.buckets.iter().take(max_rows) {
            let _ = writeln!(
                out,
                "  x{:<4} kind={:<13} class={} name={} playing={} frame={}/{} subtree={} url={}",
                b.count,
                b.kind,
                b.class_name,
                b.name,
                b.playing_count,
                b.sample_current_frame,
                b.max_total_frames,
                b.subtree_objects,
                b.movie_url
            );
        }
        if self.buckets.len() > max_rows {
            let _ = writeln!(
                out,
                "  ... and {} more buckets",
                self.buckets.len() - max_rows
            );
        }
        out
    }
}

/// A grouped bucket of live `Avm2::broadcast_list` listeners.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct BroadcastBucket {
    pub event_name: String,
    pub class_name: String,
    pub kind: String,
    pub count: usize,
}

/// Full on-demand leak report combining runtime counters, orphan buckets, broadcast listeners,
/// live `MovieLibrary` SWF URLs, and top stage display-object classes.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct LeakReport {
    pub stats: PlayerRuntimeStats,
    pub orphans: OrphanSummary,
    pub broadcast_buckets: Vec<BroadcastBucket>,
    pub movie_library_urls: Vec<(String, usize)>,
    pub stage_class_counts: Vec<(String, usize)>,
}

impl LeakReport {
    /// Formats a compact multi-section report for CLI / benchmark logs.
    pub fn format_summary(&self, max_rows: usize) -> String {
        let mut out = String::new();
        let s = &self.stats;
        let _ = writeln!(
            out,
            "runtime: gc={} libs={} avm2_reg={} stage={} orphans={} broadcast={} loaders={} timers={} domain_defs={} domain_classes={}",
            s.gc_count,
            s.movie_libraries,
            s.avm2_class_registry,
            s.stage_objects,
            s.orphans,
            s.broadcast_listeners,
            s.active_loaders,
            s.active_timers,
            s.stage_domain_defs,
            s.stage_domain_classes
        );
        out.push_str(&self.orphans.format_table(max_rows));
        if !self.broadcast_buckets.is_empty() {
            let _ = writeln!(out, "broadcast_listeners (top {max_rows}):");
            for b in self.broadcast_buckets.iter().take(max_rows) {
                let _ = writeln!(
                    out,
                    "  x{:<4} event={:<16} kind={:<13} class={}",
                    b.count, b.event_name, b.kind, b.class_name
                );
            }
        }
        if !self.movie_library_urls.is_empty() {
            let _ = writeln!(out, "movie_libraries ({}):", self.movie_library_urls.len());
            for (url, count) in self.movie_library_urls.iter().take(max_rows) {
                let _ = writeln!(out, "  x{count:<4} {url}");
            }
        }
        if !self.stage_class_counts.is_empty() {
            let _ = writeln!(out, "stage_classes (top {max_rows}):");
            for (class_name, count) in self.stage_class_counts.iter().take(max_rows) {
                let _ = writeln!(out, "  x{count:<4} {class_name}");
            }
        }
        out
    }
}

fn display_object_kind(dobj: DisplayObject<'_>) -> &'static str {
    match dobj {
        DisplayObject::Stage(_) => "Stage",
        DisplayObject::Bitmap(_) => "Bitmap",
        DisplayObject::Avm1Button(_) => "Avm1Button",
        DisplayObject::Avm2Button(_) => "Avm2Button",
        DisplayObject::EditText(_) => "EditText",
        DisplayObject::TextLine(_) => "TextLine",
        DisplayObject::Graphic(_) => "Graphic",
        DisplayObject::MorphShape(_) => "MorphShape",
        DisplayObject::MovieClip(_) => "MovieClip",
        DisplayObject::Text(_) => "Text",
        DisplayObject::Video(_) => "Video",
        DisplayObject::LoaderDisplay(_) => "LoaderDisplay",
    }
}

fn qname_to_string(qname: crate::avm2::QName<'_>) -> String {
    match qname.to_qualified_name_no_mc() {
        Either::Left(s) => s.to_utf8_lossy().into_owned(),
        Either::Right(w) => w.to_utf8_lossy().into_owned(),
    }
}

fn display_object_class_name(dobj: DisplayObject<'_>) -> String {
    match dobj.object2() {
        Some(obj) => qname_to_string(obj.instance_class().name()),
        None => "<none>".to_string(),
    }
}

/// Normalizes Flash auto-generated instance names (`instance123` -> `instance*`) so
/// leaked anonymous instances group into a single bucket instead of N buckets of size 1.
fn normalize_instance_name(name: Option<&str>) -> String {
    match name {
        None | Some("") => "<unnamed>".to_string(),
        Some(raw) => {
            if let Some(rest) = raw.strip_prefix("instance")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                return "instance*".to_string();
            }
            raw.to_string()
        }
    }
}

fn count_subtree_objects(root: DisplayObject<'_>) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(obj) = stack.pop() {
        count += 1;
        if let Some(container) = obj.as_container() {
            stack.extend(container.iter_render_list());
        }
    }
    count
}

fn sort_orphan_buckets(buckets: &mut [OrphanBucket]) {
    buckets.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.class_name.cmp(&b.class_name))
            .then_with(|| a.movie_url.cmp(&b.movie_url))
            .then_with(|| a.name.cmp(&b.name))
    });
}

pub(crate) fn count_matching_orphans<'gc>(
    orphan_manager: &crate::orphan_manager::OrphanManager<'gc>,
    mc: &gc_arena::Mutation<'gc>,
    target_class_substr: &str,
) -> (usize, usize) {
    let mut matching = 0usize;
    let mut total = 0usize;
    for weak in orphan_manager.raw_orphans() {
        let Some(dobj) = weak.upgrade(mc) else {
            continue;
        };
        if dobj.parent().is_some() {
            continue;
        }
        total += 1;
        if target_class_substr.is_empty()
            || display_object_class_name(dobj).contains(target_class_substr)
        {
            matching += 1;
        }
    }
    (matching, total)
}

pub(crate) fn collect_orphan_summary(uc: &UpdateContext<'_>) -> OrphanSummary {
    let mc = uc.gc();
    let raw = uc.orphan_manager.raw_orphans();
    let total_entries = raw.len();
    let mut live_orphans = 0usize;
    let mut playing_orphans = 0usize;

    let mut groups: BTreeMap<(String, String, String, String), OrphanBucket> = BTreeMap::new();

    for weak in raw {
        let Some(dobj) = weak.upgrade(mc).filter(|d| d.parent().is_none()) else {
            continue;
        };
        live_orphans += 1;

        let kind = display_object_kind(dobj).to_string();
        let class_name = display_object_class_name(dobj);
        let movie_url = dobj.movie().url().to_string();
        let raw_name = dobj.name().map(|n| n.to_utf8_lossy().into_owned());
        let name = normalize_instance_name(raw_name.as_deref());
        let subtree = count_subtree_objects(dobj);

        let (is_playing, cur_frame, total_frames) = if let Some(clip) = dobj.as_movie_clip() {
            let playing = clip.playing();
            if playing {
                playing_orphans += 1;
            }
            (playing, clip.current_frame(), clip.header_frames())
        } else {
            (false, 0, 0)
        };

        let key = (
            kind.clone(),
            class_name.clone(),
            movie_url.clone(),
            name.clone(),
        );
        let entry = groups.entry(key).or_insert_with(|| OrphanBucket {
            kind,
            class_name,
            movie_url,
            name,
            count: 0,
            playing_count: 0,
            max_total_frames: 0,
            sample_current_frame: cur_frame,
            subtree_objects: 0,
        });
        entry.count += 1;
        if is_playing {
            entry.playing_count += 1;
        }
        entry.max_total_frames = entry.max_total_frames.max(total_frames);
        entry.subtree_objects += subtree;
    }

    let mut buckets: Vec<OrphanBucket> = groups.into_values().collect();
    sort_orphan_buckets(&mut buckets);

    OrphanSummary {
        total_entries,
        live_orphans,
        playing_orphans,
        buckets,
    }
}

pub(crate) fn collect_leak_report(uc: &UpdateContext<'_>, gc_count: usize) -> LeakReport {
    let mc = uc.gc();
    let orphans = collect_orphan_summary(uc);

    // Stage display objects + class breakdown.
    let mut stage_objects = 0usize;
    let mut stage_classes: BTreeMap<String, usize> = BTreeMap::new();
    let mut stack: Vec<DisplayObject<'_>> = vec![uc.stage.into()];
    while let Some(object) = stack.pop() {
        stage_objects += 1;
        *stage_classes
            .entry(display_object_class_name(object))
            .or_insert(0) += 1;
        if let Some(container) = object.as_container() {
            stack.extend(container.iter_render_list());
        }
    }
    let mut stage_class_counts: Vec<(String, usize)> = stage_classes.into_iter().collect();
    stage_class_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Broadcast listener breakdown.
    let mut bcast_groups: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    for (event_name, bucket) in uc.avm2.iter_broadcast_lists() {
        let ev = event_name.to_utf8_lossy().into_owned();
        for weak in bucket {
            let Some(obj) = weak.upgrade(mc) else {
                continue;
            };
            let class_name = qname_to_string(obj.instance_class().name());
            let kind = obj
                .as_display_object()
                .map_or("Object", display_object_kind)
                .to_string();
            *bcast_groups
                .entry((ev.clone(), class_name, kind))
                .or_insert(0) += 1;
        }
    }
    let mut broadcast_buckets: Vec<BroadcastBucket> = bcast_groups
        .into_iter()
        .map(|((event_name, class_name, kind), count)| BroadcastBucket {
            event_name,
            class_name,
            kind,
            count,
        })
        .collect();
    broadcast_buckets.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.event_name.cmp(&b.event_name))
            .then_with(|| a.class_name.cmp(&b.class_name))
    });

    // Live MovieLibrary SWF URLs.
    let mut url_counts: BTreeMap<String, usize> = BTreeMap::new();
    for movie in uc.library.known_movies() {
        *url_counts.entry(movie.url().to_string()).or_insert(0) += 1;
    }
    let mut movie_library_urls: Vec<(String, usize)> = url_counts.into_iter().collect();
    movie_library_urls.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let stage_domain = uc.avm2.stage_domain();
    let stats = PlayerRuntimeStats {
        gc_count,
        movie_libraries: uc.library.movie_library_count(),
        avm2_class_registry: uc.library.avm2_class_registry_count(),
        stage_objects,
        orphans: uc.orphan_manager.len(),
        broadcast_listeners: uc.avm2.broadcast_listener_count(),
        active_loaders: uc.load_manager.len(),
        active_timers: uc.timers.len(),
        stage_domain_defs: stage_domain.defs_count(),
        stage_domain_classes: stage_domain.classes_count(),
    };

    LeakReport {
        stats,
        orphans,
        broadcast_buckets,
        movie_library_urls,
        stage_class_counts,
    }
}

fn slot_name_map(obj: Object<'_>) -> FnvHashMap<usize, String> {
    let mut map = FnvHashMap::default();
    let vtable = obj.vtable();
    for (name, _ns, prop) in vtable.resolved_traits().iter() {
        match *prop {
            Property::Slot { slot_id } | Property::ConstSlot { slot_id } => {
                map.entry(slot_id)
                    .or_insert_with(|| name.to_utf8_lossy().into_owned());
            }
            _ => {}
        }
    }
    map
}

fn describe_object_node(obj: Object<'_>) -> String {
    if let Some(co) = obj.as_class_object() {
        return format!(
            "Class<{}>",
            qname_to_string(co.inner_class_definition().name())
        );
    }
    if let Some(func) = obj.as_function_object() {
        let fname = func
            .executable()
            .debug_full_name()
            .to_utf8_lossy()
            .into_owned();
        return format!("Fn<{fname}>");
    }
    let cls = qname_to_string(obj.instance_class().name());
    if let Some(dobj) = obj.as_display_object() {
        let kind = display_object_kind(dobj);
        let raw_name = dobj.name().map(|n| n.to_utf8_lossy().into_owned());
        let norm = normalize_instance_name(raw_name.as_deref());
        let parent_tag = if dobj.parent().is_none() {
            "orphan"
        } else {
            "attached"
        };
        return format!("{cls}({kind},{norm},{parent_tag})");
    }
    cls
}

struct RetainerBfs<'gc> {
    visited: FnvHashSet<*const ()>,
    visited_domains: FnvHashSet<*const ()>,
    visited_dobjs: FnvHashSet<*const ()>,
    visited_classes: FnvHashSet<*const ()>,
    visited_tus: FnvHashSet<*const ()>,
    nodes: Vec<(Option<usize>, String, String)>,
    queue: VecDeque<(usize, Object<'gc>)>,
}

impl<'gc> RetainerBfs<'gc> {
    fn new() -> Self {
        Self {
            visited: FnvHashSet::default(),
            visited_domains: FnvHashSet::default(),
            visited_dobjs: FnvHashSet::default(),
            visited_classes: FnvHashSet::default(),
            visited_tus: FnvHashSet::default(),
            nodes: Vec::new(),
            queue: VecDeque::new(),
        }
    }

    fn enqueue(&mut self, parent: Option<usize>, edge: String, obj: Object<'gc>) {
        let ptr = obj.as_ptr().cast::<()>();
        if self.visited.insert(ptr) {
            let idx = self.nodes.len();
            let desc = describe_object_node(obj);
            self.nodes.push((parent, edge, desc));
            self.queue.push_back((idx, obj));
        }
    }

    fn enqueue_translation_unit(
        &mut self,
        parent: Option<usize>,
        label: &str,
        tu: TranslationUnit<'gc>,
    ) {
        if !self.visited_tus.insert(tu.debug_as_ptr()) {
            return;
        }
        self.enqueue_domain(parent, &format!("{label}.tu_domain"), tu.domain());
        for cls in tu.debug_loaded_classes() {
            self.enqueue_class(parent, &format!("{label}.tu_class"), cls);
        }
        for script in tu.debug_loaded_scripts() {
            let (_init_method, global_obj, _dom) = script.init();
            self.enqueue(parent, format!("{label}.tu_script"), global_obj);
        }
    }

    fn enqueue_class(&mut self, parent: Option<usize>, label: &str, class: Class<'gc>) {
        if !self.visited_classes.insert(class.as_ptr()) {
            return;
        }
        let cname = qname_to_string(class.name());
        for co in class.class_objects().iter() {
            self.enqueue(parent, format!("{label}[{cname}]"), (*co).into());
        }
        for (param, app_cls) in class.debug_applications_entries() {
            if let Some(p) = param {
                self.enqueue_class(parent, &format!("{label}[{cname}].app_param"), p);
            }
            self.enqueue_class(parent, &format!("{label}[{cname}].app_cls"), app_cls);
        }
        if let Some(tu) = class.translation_unit() {
            self.enqueue_translation_unit(parent, &format!("{label}[{cname}]"), tu);
        }
    }

    fn enqueue_domain(&mut self, parent: Option<usize>, label: &str, domain: Domain<'gc>) {
        let dptr = domain.as_ptr().cast::<()>();
        if !self.visited_domains.insert(dptr) {
            return;
        }
        for (_name, _ns, class) in domain.classes().iter() {
            self.enqueue_class(parent, &format!("{label}.class"), *class);
        }
        for (_name, _ns, script) in domain.defs().iter() {
            let (_init_method, global_obj, _dom) = script.init();
            self.enqueue(parent, format!("{label}.script_global"), global_obj);
            self.enqueue_translation_unit(
                parent,
                &format!("{label}.script"),
                script.translation_unit(),
            );
        }
    }

    fn enqueue_scope_chain(&mut self, parent: Option<usize>, label: &str, scope: ScopeChain<'gc>) {
        let mut si = 0usize;
        while let Some(sc) = scope.get(si) {
            if let Some(sc_obj) = sc.values().as_object() {
                self.enqueue(parent, format!("{label}[{si}]"), sc_obj);
            }
            si += 1;
        }
        self.enqueue_domain(parent, &format!("{label}.domain"), scope.domain());
    }

    /// Recursively walks a `DisplayObject` tree (including nodes without `object2()`,
    /// `depth_list`, masks, `Avm2Button` states, `MovieClip` `frame_scripts` / `drop_target` /
    /// `hit_area`, and `loader_info`), enqueuing every encountered AVM2 `Object`.
    fn enqueue_display_tree(
        &mut self,
        parent: Option<usize>,
        edge_prefix: &str,
        root: DisplayObject<'gc>,
    ) {
        let mut stack = vec![root];
        while let Some(dobj) = stack.pop() {
            let dptr = dobj.as_ptr().cast::<()>();
            if !self.visited_dobjs.insert(dptr) {
                continue;
            }
            if let Some(obj) = dobj.object2() {
                self.enqueue(parent, edge_prefix.to_string(), obj.into());
            }
            if let Some(li) = dobj.loader_info() {
                self.enqueue(parent, format!("{edge_prefix}.loader_info"), li.into());
            }
            if let Some(md) = dobj.meta_data() {
                self.enqueue(parent, format!("{edge_prefix}.meta_data"), md);
            }
            if let Some(p) = dobj.parent() {
                stack.push(p);
            }
            if let Some(m) = dobj.masker() {
                stack.push(m);
            }
            if let Some(m) = dobj.maskee() {
                stack.push(m);
            }
            if let Some(mc) = dobj.as_movie_clip() {
                for (fi, fs) in mc.debug_frame_scripts().into_iter().enumerate() {
                    self.enqueue(parent, format!("{edge_prefix}.frame_script[{fi}]"), fs);
                }
                if let Some(dt) = mc.debug_drop_target() {
                    stack.push(dt);
                }
                if let Some(ha) = mc.debug_hit_area() {
                    stack.push(ha);
                }
            }
            if let Some(container) = dobj.as_container() {
                stack.extend(container.iter_render_list());
                let raw = container.raw_container();
                stack.extend(raw.iter_depth_list());
            }
            if let Some(btn) = dobj.as_avm2_button() {
                for state in [
                    swf::ButtonState::UP,
                    swf::ButtonState::OVER,
                    swf::ButtonState::DOWN,
                    swf::ButtonState::HIT_TEST,
                ] {
                    if let Some(child) = btn.get_state_child(state) {
                        stack.push(child);
                    }
                }
            }
        }
    }
}

pub(crate) fn find_retainer_paths<'gc>(
    uc: &UpdateContext<'gc>,
    target_class_substr: &str,
    max_paths: usize,
) -> Vec<String> {
    if max_paths == 0 || target_class_substr.is_empty() {
        return Vec::new();
    }

    let mc = uc.gc();
    let mut bfs = RetainerBfs::new();

    // 1. LoadManager active loaders
    for (i, loader) in uc.load_manager.iter_loaders().enumerate() {
        bfs.enqueue_display_tree(
            None,
            &format!("root.load_manager[{i}].target_clip"),
            loader.debug_target_clip(),
        );
        if let MovieLoaderVMData::Avm2 {
            loader_info,
            context,
            default_domain,
            ..
        } = loader.debug_vm_data()
        {
            bfs.enqueue(
                None,
                format!("root.load_manager[{i}].loader_info"),
                (*loader_info).into(),
            );
            if let Some(ctx) = context {
                bfs.enqueue(None, format!("root.load_manager[{i}].context"), *ctx);
            }
            bfs.enqueue_domain(
                None,
                &format!("root.load_manager[{i}].domain"),
                *default_domain,
            );
        }
    }

    // 2. Stage display tree + Stage non-child roots (focus_tracker, stage3ds, drag_object, unbound_text_fields)
    bfs.enqueue_display_tree(None, "root.stage", uc.stage.into());
    if let Some(focused) = uc.stage.focus_tracker().get() {
        bfs.enqueue_display_tree(None, "root.stage.focus", focused.as_displayobject());
    }
    for (i, s3d) in uc.stage.stage3ds().iter().enumerate() {
        bfs.enqueue(None, format!("root.stage.stage3d[{i}]"), (*s3d).into());
    }
    if let Some(drag) = uc.drag_object.as_ref() {
        bfs.enqueue_display_tree(None, "root.drag_object", drag.display_object);
    }
    for (i, tf) in uc.unbound_text_fields.iter().enumerate() {
        bfs.enqueue_display_tree(None, &format!("root.unbound_text_field[{i}]"), (*tf).into());
    }
    for (i, cb) in uc.post_frame_callbacks.iter().enumerate() {
        bfs.enqueue_display_tree(None, &format!("root.post_frame_cb[{i}]"), cb.data);
    }

    // 3. AVM1 clip_exec_list (catches AVM1 SWFs loaded into AVM2 Loader that were never avm1_unloaded!)
    let mut avm1_exec_len = 0usize;
    let mut cur_avm1 = uc.avm1.clip_exec_list();
    while let Some(clip) = cur_avm1 {
        avm1_exec_len += 1;
        bfs.enqueue_display_tree(
            None,
            &format!("root.avm1.clip_exec_list[{avm1_exec_len}]"),
            clip.into(),
        );
        cur_avm1 = clip.next_avm1_clip();
    }

    // 4. AVM2 toplevel global, domains (playerglobals, stage, known movies), scope_stack, worker, aliases, class registry
    if let Some(global) = uc.avm2.toplevel_global_object() {
        bfs.enqueue(None, "root.avm2.toplevel_global".to_string(), global);
    }
    bfs.enqueue_domain(
        None,
        "root.playerglobals_domain",
        uc.avm2.playerglobals_domain(),
    );
    bfs.enqueue_domain(None, "root.stage_domain", uc.avm2.stage_domain());
    bfs.enqueue_class(
        None,
        "root.avm2.generic_vector",
        uc.avm2.class_defs().generic_vector,
    );
    bfs.enqueue(
        None,
        "root.avm2.generic_vector_co".to_string(),
        uc.avm2.classes().generic_vector.into(),
    );
    for movie in uc.library.known_movies() {
        if let Some(lib) = uc.library.library_for_movie(movie) {
            if let Some(dom) = lib.try_avm2_domain() {
                bfs.enqueue_domain(None, "root.movie_domain", dom);
            }
            for ch in lib.iter_characters() {
                if let Character::MovieClip(mc_char) = ch {
                    bfs.enqueue_display_tree(None, "root.library.character_mc", (*mc_char).into());
                }
            }
        }
    }
    for cls in uc.library.iter_avm2_class_registry() {
        let cname = qname_to_string(cls.name());
        for co in cls.class_objects().iter() {
            bfs.enqueue(
                None,
                format!("root.library.avm2_class_reg[{cname}]"),
                (*co).into(),
            );
        }
    }
    for (i, sc) in uc.avm2.debug_scope_stack().iter().enumerate() {
        if let Some(obj) = sc.values().as_object() {
            bfs.enqueue(None, format!("root.avm2.scope_stack[{i}]"), obj);
        }
    }
    if let Some(worker) = uc.avm2.debug_current_worker() {
        bfs.enqueue(None, "root.avm2.current_worker".to_string(), worker.into());
    }
    for (i, worker) in uc.avm2.pending_worker_updates.iter().enumerate() {
        bfs.enqueue(
            None,
            format!("root.avm2.pending_worker[{i}]"),
            (*worker).into(),
        );
    }
    for (alias, co) in uc.avm2.debug_alias_to_class_map().iter() {
        bfs.enqueue(
            None,
            format!("root.avm2.alias[{}]", alias.to_utf8_lossy()),
            (*co).into(),
        );
    }

    // 5. ExternalInterface AVM2 callbacks
    for (name, method) in uc.external_interface.iter_avm2_callbacks() {
        bfs.enqueue(
            None,
            format!("root.external_interface[{name}]"),
            method.into(),
        );
    }

    // 6. Timers AVM2 callbacks + bound params
    for (i, obj) in uc.timers.iter_avm2_objects().enumerate() {
        bfs.enqueue(None, format!("root.timers[{i}]"), obj);
    }

    // 7. Broadcast listeners
    for (event_name, bucket) in uc.avm2.iter_broadcast_lists() {
        let ev = event_name.to_utf8_lossy().into_owned();
        for weak in bucket {
            if let Some(obj) = weak.upgrade(mc) {
                bfs.enqueue(None, format!("root.broadcast[{ev}]"), obj);
            }
        }
    }

    // 8. MouseData
    for (label, opt) in [
        ("hovered", uc.mouse_data.hovered),
        ("pressed", uc.mouse_data.pressed),
        ("right_pressed", uc.mouse_data.right_pressed),
        ("middle_pressed", uc.mouse_data.middle_pressed),
    ] {
        if let Some(io) = opt {
            bfs.enqueue_display_tree(
                None,
                &format!("root.mouse_data.{label}"),
                io.as_displayobject(),
            );
        }
    }

    // 9. AVM2 SharedObjects
    for (name, so) in uc.avm2_shared_objects.iter() {
        bfs.enqueue(None, format!("root.shared_object[{name}]"), (*so).into());
    }

    // BFS traversal
    let mut results = Vec::new();
    let mut matched_ptrs: FnvHashSet<*const ()> = FnvHashSet::default();
    while let Some((node_idx, obj)) = bfs.queue.pop_front() {
        // Check if this non-ClassObject instance matches the target class substring.
        if obj.as_class_object().is_none() {
            let cls = qname_to_string(obj.instance_class().name());
            if cls.contains(target_class_substr) {
                matched_ptrs.insert(obj.as_ptr().cast::<()>());
                if results.len() < max_paths {
                    // Reconstruct shortest path from root -> this object.
                    let mut chain = Vec::new();
                    let mut cur = Some(node_idx);
                    while let Some(ci) = cur {
                        let (p, ref edge, ref desc) = bfs.nodes[ci];
                        chain.push(format!("{edge} -> {desc}"));
                        cur = p;
                    }
                    chain.reverse();
                    results.push(chain.join(" | "));
                }
            }
        }

        // Edge 1: Declared slots on ScriptObjectData (with AS3 trait names)
        let base = obj.base();
        let slot_count = base.slot_count();
        if slot_count > 0 {
            let names = slot_name_map(obj);
            for slot_id in 0..slot_count {
                if let Some(child) = base.get_slot(slot_id).as_object() {
                    let label = names
                        .get(&slot_id)
                        .map(|n| format!(".{n}"))
                        .unwrap_or_else(|| format!(".slot[{slot_id}]"));
                    bfs.enqueue(Some(node_idx), label, child);
                }
            }
        }

        // Edge 2: Dynamic properties & Dictionary object keys/values
        {
            let values = base.values();
            for (k, prop) in values.iter() {
                match k {
                    DynamicKey::Object(key_obj) => {
                        let kdesc = describe_object_node(*key_obj);
                        bfs.enqueue(Some(node_idx), format!("[dict_key:{kdesc}]"), *key_obj);
                        if let Some(val_obj) = prop.value.as_object() {
                            bfs.enqueue(Some(node_idx), format!("[dict_val:{kdesc}]"), val_obj);
                        }
                    }
                    DynamicKey::String(s) => {
                        if let Some(val_obj) = prop.value.as_object() {
                            bfs.enqueue(
                                Some(node_idx),
                                format!(".dyn[{}]", s.to_utf8_lossy()),
                                val_obj,
                            );
                        }
                    }
                    DynamicKey::Uint(u) => {
                        if let Some(val_obj) = prop.value.as_object() {
                            bfs.enqueue(Some(node_idx), format!("[{u}]"), val_obj);
                        }
                    }
                }
            }
        }

        // Edge 3: Array elements
        if let Some(arr) = obj.as_array_object() {
            let storage = arr.storage();
            for (i, item) in storage.iter().enumerate() {
                if let Some(val) = item
                    && let Some(child) = val.as_object()
                {
                    bfs.enqueue(Some(node_idx), format!("[{i}]"), child);
                }
            }
        }

        // Edge 4: Vector elements
        if let Some(vec_obj) = obj.as_vector_object() {
            let storage = vec_obj.storage();
            for (i, item) in storage.iter().enumerate() {
                if let Some(child) = item.as_object() {
                    bfs.enqueue(Some(node_idx), format!("vec[{i}]"), child);
                }
            }
        }

        // Edge 5: DispatchObject event listeners
        if let Some(disp) = obj.as_dispatch_object() {
            let list = disp.dispatch();
            for (ev, handler) in list.iter_all_handlers() {
                bfs.enqueue(
                    Some(node_idx),
                    format!(".listener[{}]", ev.to_utf8_lossy()),
                    handler.into(),
                );
            }
        }

        // Edge 6: FunctionObject bound receiver, bound superclass, prototype & ScopeChain (+ domain)
        if let Some(func) = obj.as_function_object() {
            let exec = func.executable();
            if let Some(recv) = exec.debug_bound_receiver().and_then(|v| v.as_object()) {
                bfs.enqueue(Some(node_idx), ".bound_this".to_string(), recv);
            }
            if let Some(sup) = exec.debug_bound_superclass() {
                bfs.enqueue(Some(node_idx), ".bound_superclass".to_string(), sup.into());
            }
            if let Some(proto) = func.prototype() {
                bfs.enqueue(Some(node_idx), ".fn_prototype".to_string(), proto);
            }
            bfs.enqueue_scope_chain(Some(node_idx), ".scope", exec.debug_scope());
        }

        // Edge 7: ClassObject prototype, scopes, superclass, generic applications (keys + values) + TranslationUnit
        if let Some(co) = obj.as_class_object() {
            bfs.enqueue(Some(node_idx), ".class_proto".to_string(), co.prototype());
            if let Some(sup) = co.superclass_object() {
                bfs.enqueue(Some(node_idx), ".superclass".to_string(), sup.into());
            }
            bfs.enqueue_scope_chain(Some(node_idx), ".class_scope", co.class_scope());
            bfs.enqueue_scope_chain(Some(node_idx), ".instance_scope", co.instance_scope());
            bfs.enqueue_class(Some(node_idx), ".class_def", co.inner_class_definition());
            let app_entries: Vec<_> = co
                .debug_applications()
                .iter()
                .map(|(k, v)| (*k, *v))
                .collect();
            for (i, (param, app)) in app_entries.into_iter().enumerate() {
                if let Some(p) = param {
                    bfs.enqueue_class(Some(node_idx), &format!(".app_param[{i}]"), p);
                }
                bfs.enqueue(Some(node_idx), format!(".app[{i}]"), app.into());
            }
        }

        // Edge 8: DomainObject -> ApplicationDomain classes & script globals
        if let Some(dom_obj) = obj.as_application_domain() {
            bfs.enqueue_domain(Some(node_idx), ".app_domain", dom_obj);
        }

        // Edge 9: StageObject -> full DisplayObject tree (children, depth_list, parent, masks, frame_scripts, loader_info)
        if let Some(dobj) = obj.as_display_object() {
            bfs.enqueue_display_tree(Some(node_idx), ".dobj", dobj);
        }

        // Edge 10: LoaderInfoObject -> loader, loaded_stream root_clip, shared_events, uncaught_error_events
        if let Some(li) = obj.as_loader_info_object() {
            if let Some(loader) = li.loader() {
                bfs.enqueue(Some(node_idx), ".loader".to_string(), loader.into());
            }
            bfs.enqueue(
                Some(node_idx),
                ".shared_events".to_string(),
                li.shared_events(),
            );
            bfs.enqueue(
                Some(node_idx),
                ".uncaught_error_events".to_string(),
                li.uncaught_error_events(),
            );
            match li.loader_stream() {
                LoaderStream::Swf(_, root_clip)
                | LoaderStream::NotYetLoaded(_, Some(root_clip), _) => {
                    bfs.enqueue_display_tree(Some(node_idx), ".content", root_clip);
                }
                _ => {}
            }
        }

        // Edge 11: EventObject -> target & current_target
        if let Some(evt_obj) = obj.as_event_object() {
            let evt = evt_obj.event();
            if let Some(target) = evt.target() {
                bfs.enqueue(Some(node_idx), ".event_target".to_string(), target);
            }
            if let Some(cur) = evt.current_target() {
                bfs.enqueue(Some(node_idx), ".event_current_target".to_string(), cur);
            }
        }

        // Edge 12: Prototype chain (custom prototypes) & instance class (ClassObject statics / TU)
        if let Some(proto) = obj.proto() {
            bfs.enqueue(Some(node_idx), ".__proto__".to_string(), proto);
        }
        bfs.enqueue_class(Some(node_idx), ".inst_cls", obj.instance_class());
    }

    // Audit: check if OrphanManager has live matching objects NOT reached by BFS!
    let mut live_matching_orphans = 0usize;
    let mut unreached_sample: Option<String> = None;
    for weak in uc.orphan_manager.raw_orphans() {
        let Some(dobj) = weak.upgrade(mc) else {
            continue;
        };
        if dobj.parent().is_some() {
            continue;
        }
        let cls = display_object_class_name(dobj);
        if cls.contains(target_class_substr) {
            live_matching_orphans += 1;
            let obj_ptr = dobj.object2().map(|o| Gc::as_ptr(o.0).cast::<()>());
            let reached = obj_ptr.is_some_and(|p| matched_ptrs.contains(&p));
            if !reached && unreached_sample.is_none() {
                let mut info = format!(
                    "kind={} cls={cls} url={} obj2={}",
                    display_object_kind(dobj),
                    dobj.movie().url(),
                    dobj.object2().is_some()
                );
                if let Some(so) = dobj.object2() {
                    let o: Object<'gc> = so.into();
                    let slot_count = o.base().slot_count();
                    let names = slot_name_map(o);
                    let mut non_null = Vec::new();
                    for sid in 0..slot_count {
                        if let Some(v) = o.base().get_slot(sid).as_object() {
                            let sname = names
                                .get(&sid)
                                .cloned()
                                .unwrap_or_else(|| format!("slot[{sid}]"));
                            non_null.push(format!("{sname}={}", describe_object_node(v)));
                        }
                    }
                    let _ = write!(info, " slots=[{}]", non_null.join(", "));
                }
                unreached_sample = Some(info);
            }
        }
    }

    if live_matching_orphans > matched_ptrs.len() {
        let mut audit = format!(
            "[audit] bfs_visited={} domains={} dobjs={} matched_in_bfs={} live_matching_orphans={} avm1_exec={} post_frame={} action_queue={} unbound_tf={} scope_stack={} call_stack_empty={} aliases={} focus={} drag={} stage3ds={}",
            bfs.visited.len(),
            bfs.visited_domains.len(),
            bfs.visited_dobjs.len(),
            matched_ptrs.len(),
            live_matching_orphans,
            avm1_exec_len,
            uc.post_frame_callbacks.len(),
            uc.action_queue.len(),
            uc.unbound_text_fields.len(),
            uc.avm2.debug_scope_stack().len(),
            uc.avm2.debug_call_stack_is_empty(),
            uc.avm2.debug_alias_to_class_map().len(),
            uc.stage.focus_tracker().get().is_some(),
            uc.drag_object.is_some(),
            uc.stage.stage3ds().len(),
        );
        if let Some(sample) = unreached_sample {
            let _ = write!(audit, " sample_unreached=({sample})");
        }
        results.push(audit);
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_auto_generated_instance_names() {
        assert_eq!(normalize_instance_name(None), "<unnamed>");
        assert_eq!(normalize_instance_name(Some("")), "<unnamed>");
        assert_eq!(normalize_instance_name(Some("instance1")), "instance*");
        assert_eq!(normalize_instance_name(Some("instance9481")), "instance*");
        assert_eq!(normalize_instance_name(Some("instance")), "instance");
        assert_eq!(
            normalize_instance_name(Some("instance_foo")),
            "instance_foo"
        );
        assert_eq!(normalize_instance_name(Some("head")), "head");
    }

    #[test]
    fn orphan_summary_diff_reports_only_grown_buckets() {
        let base = OrphanSummary {
            total_entries: 3,
            live_orphans: 3,
            playing_orphans: 1,
            buckets: vec![
                OrphanBucket {
                    kind: "MovieClip".into(),
                    class_name: "flash.display::MovieClip".into(),
                    movie_url: "https://cdn/a.swf".into(),
                    name: "instance*".into(),
                    count: 2,
                    playing_count: 1,
                    max_total_frames: 10,
                    sample_current_frame: 1,
                    subtree_objects: 6,
                },
                OrphanBucket {
                    kind: "LoaderDisplay".into(),
                    class_name: "flash.display::Loader".into(),
                    movie_url: "https://cdn/viewer.swf".into(),
                    name: "instance*".into(),
                    count: 1,
                    playing_count: 0,
                    max_total_frames: 0,
                    sample_current_frame: 0,
                    subtree_objects: 1,
                },
            ],
        };

        let after = OrphanSummary {
            total_entries: 9,
            live_orphans: 9,
            playing_orphans: 5,
            buckets: vec![
                OrphanBucket {
                    kind: "MovieClip".into(),
                    class_name: "flash.display::MovieClip".into(),
                    movie_url: "https://cdn/a.swf".into(),
                    name: "instance*".into(),
                    count: 6,
                    playing_count: 5,
                    max_total_frames: 10,
                    sample_current_frame: 3,
                    subtree_objects: 18,
                },
                OrphanBucket {
                    kind: "LoaderDisplay".into(),
                    class_name: "flash.display::Loader".into(),
                    movie_url: "https://cdn/viewer.swf".into(),
                    name: "instance*".into(),
                    count: 1,
                    playing_count: 0,
                    max_total_frames: 0,
                    sample_current_frame: 0,
                    subtree_objects: 1,
                },
                OrphanBucket {
                    kind: "MovieClip".into(),
                    class_name: "EyesClip".into(),
                    movie_url: "https://cdn/eyes.swf".into(),
                    name: "frontEyes".into(),
                    count: 2,
                    playing_count: 0,
                    max_total_frames: 1,
                    sample_current_frame: 1,
                    subtree_objects: 4,
                },
            ],
        };

        let delta = after.diff(&base);
        assert_eq!(delta.len(), 2);
        assert_eq!(delta[0].movie_url, "https://cdn/a.swf");
        assert_eq!(delta[0].count, 4);
        assert_eq!(delta[0].playing_count, 4);
        assert_eq!(delta[0].subtree_objects, 12);
        assert_eq!(delta[1].name, "frontEyes");
        assert_eq!(delta[1].count, 2);
        assert!(after.format_table(5).contains("frontEyes"));
    }

    fn minimal_swf_bytes(is_as3: bool) -> Vec<u8> {
        use swf::{Compression, FileAttributes, Header, Rectangle, Tag, Twips};
        let header = Header {
            compression: Compression::None,
            version: 10,
            stage_size: Rectangle {
                x_min: Twips::ZERO,
                x_max: Twips::from_pixels(100.0),
                y_min: Twips::ZERO,
                y_max: Twips::from_pixels(100.0),
            },
            frame_rate: swf::Fixed8::from_f32(24.0),
            num_frames: 1,
        };
        let flags = if is_as3 {
            FileAttributes::IS_ACTION_SCRIPT_3
        } else {
            FileAttributes::empty()
        };
        let tags = vec![Tag::FileAttributes(flags), Tag::ShowFrame];
        let mut out = Vec::new();
        swf::write_swf(&header, &tags, &mut out).unwrap();
        out
    }

    fn run_loader_unload_test(child_is_as3: bool) -> (OrphanSummary, Vec<String>) {
        use crate::avm2::Activation;
        use crate::avm2::FunctionArgs;
        use crate::avm2::bytearray::ByteArrayStorage;
        use crate::avm2::globals::flash::display::loader::{
            load_bytes, loader_allocator, unload_and_stop,
        };
        use crate::avm2::object::ByteArrayObject;
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::SwfMovieData;
        use ruffle_common::duration::FloatDuration;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let child_bytes = minimal_swf_bytes(child_is_as3);

        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Create a Loader, load child SWF via loadBytes, keep it in a temporary stage slot only during load.
        let loader_handle = player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let loader_class = activation.avm2().classes().loader;
            let loader = loader_allocator(loader_class, &mut activation).unwrap();
            let storage = ByteArrayStorage::from_vec(activation.context, child_bytes);
            let ba = ByteArrayObject::from_storage(activation.context, storage);
            let args = [ba.into(), crate::avm2::Value::Null];
            load_bytes(
                &mut activation,
                loader.into(),
                FunctionArgs::from_slice(&args),
            )
            .unwrap();
            // Stash loader in the dynamic root MovieClip temporarily so it stays alive during load ticks.
            let root_obj = activation
                .context
                .stage
                .root_clip()
                .unwrap()
                .object2()
                .unwrap();
            let key = crate::string::AvmString::new_utf8(activation.gc(), "__tmp_loader");
            root_obj.set_dynamic_property(key, loader.into(), activation.gc());
            key.to_utf8_lossy().into_owned()
        });

        // Tick several frames so loadBytes completes and fires init/complete.
        for _ in 0..5 {
            player.tick(FloatDuration::from_millis(50.0));
        }

        // Call unloadAndStop(false) and delete the temporary reference.
        player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let root_obj = activation
                .context
                .stage
                .root_clip()
                .unwrap()
                .object2()
                .unwrap();
            let key = crate::string::AvmString::new_utf8(activation.gc(), &loader_handle);
            let loader = root_obj.get_dynamic_property(key).unwrap();
            unload_and_stop(&mut activation, loader, FunctionArgs::empty()).unwrap();
            let mn = crate::avm2::Multiname::new(activation.avm2().find_public_namespace(), key);
            let _ = root_obj.delete_property_local(&mut activation, &mn);
        });

        // `unloadAndStop` must immediately evict the unloaded child SWF's `MovieLibrary`
        // without waiting for an explicit `prune_unused_movie_libraries()` full-GC sweep.
        let post_unload_stats = player.runtime_stats();
        assert_eq!(
            post_unload_stats.movie_libraries, 1,
            "unloadAndStop should immediately evict unused child MovieLibrary (stats={post_unload_stats:?})"
        );

        // Tick once more, prune movie libraries, and collect garbage.
        player.tick(FloatDuration::from_millis(50.0));
        player.prune_unused_movie_libraries();
        player.collect_garbage();

        let orphans = player.debug_orphan_summary();
        let retainers = player.debug_find_retainers("Loader", 5);
        (orphans, retainers)
    }

    #[test]
    fn loader_avm2_unload_and_stop_is_collected() {
        let (orphans, retainers) = run_loader_unload_test(true);
        assert_eq!(
            orphans.live_orphans, 0,
            "AVM2 LoaderDisplay leaked! retainers={retainers:#?}"
        );
    }

    #[test]
    fn loader_avm1_unload_and_stop_is_collected() {
        let (orphans, retainers) = run_loader_unload_test(false);
        assert_eq!(
            orphans.live_orphans, 0,
            "AVM1 LoaderDisplay leaked! retainers={retainers:#?}"
        );
    }

    #[test]
    fn bisect_orphan_roots_identifies_dynamic_root() {
        use crate::avm2::Activation;
        use crate::avm2::globals::flash::display::loader::loader_allocator;
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::SwfMovieData;
        use ruffle_common::duration::FloatDuration;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Pin an orphaned Loader ONLY via DynamicRootSet (invisible to AVM2/stage BFS).
        let _pinned = player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let loader_class = activation.avm2().classes().loader;
            let loader = loader_allocator(loader_class, &mut activation).unwrap();
            activation.context.dynamic_root.stash::<gc_arena::Rootable![
                crate::avm2::object::ScriptObjectData<'_>
            ]>(activation.gc(), loader.gc_base())
        });
        player.collect_garbage();

        let log = player.debug_bisect_orphan_roots("Loader");
        assert!(
            log.iter()
                .any(|l| l.starts_with("after dynamic_root:") && l.contains("<--- DROPPED!")),
            "expected dynamic_root to drop orphan, got:\n{}",
            log.join("\n")
        );
    }

    #[test]
    fn bound_method_does_not_leak_loader() {
        use crate::avm2::Activation;
        use crate::avm2::globals::flash::display::loader::loader_allocator;
        use crate::avm2::property::Property;
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::SwfMovieData;
        use ruffle_common::duration::FloatDuration;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Create 32 Loaders, obtain a bound instance method (`unload`) on each (just like
        // `addEventListener(..., this.onComplete)`), verify identity while live, then drop.
        player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let loader_class = activation.avm2().classes().loader;
            let unload_name = crate::avm2::Multiname::new(
                activation.avm2().find_public_namespace(),
                crate::string::AvmString::new_utf8(activation.gc(), "unload"),
            );
            let disp_id = match loader_class.instance_vtable().get_trait(&unload_name) {
                Some(Property::Method { disp_id }) => disp_id,
                other => panic!("expected Method trait for Loader.unload, got {other:?}"),
            };

            for _ in 0..32 {
                let loader = loader_allocator(loader_class, &mut activation).unwrap();
                let vtable = loader.vtable();
                let f1 =
                    vtable.get_or_init_bound_method(activation.context, loader.into(), disp_id);
                let f2 =
                    vtable.get_or_init_bound_method(activation.context, loader.into(), disp_id);
                assert!(
                    Object::ptr_eq(f1, f2),
                    "bound method identity must hold while live"
                );
            }
        });

        player.prune_unused_movie_libraries();
        player.collect_garbage();

        let orphans = player.debug_orphan_summary();
        assert_eq!(
            orphans.live_orphans, 0,
            "bound method cache leaked Loaders: {orphans:#?}"
        );
    }

    #[test]
    fn parametrized_vector_does_not_capture_caller_scope() {
        use crate::avm2::Activation;
        use crate::avm2::globals::flash::display::loader::loader_allocator;
        use crate::avm2::scope::Scope;
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::SwfMovieData;
        use ruffle_common::duration::FloatDuration;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Parametrize `Vector.<Event>` while a transient Loader is on the activation scope stack.
        player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let loader_class = activation.avm2().classes().loader;
            let loader = loader_allocator(loader_class, &mut activation).unwrap();
            activation.push_scope(Scope::new(loader.into()));
            let generic_vector = activation.avm2().classes().generic_vector;
            let event_class = activation.avm2().classes().event.inner_class_definition();
            let _vec_event = generic_vector.parametrize(&mut activation, Some(event_class));
            activation.pop_scope();
        });

        player.prune_unused_movie_libraries();
        player.collect_garbage();

        let orphans = player.debug_orphan_summary();
        assert_eq!(
            orphans.live_orphans, 0,
            "Vector.<Event> parametrize captured caller scope and leaked Loader: {orphans:#?}"
        );
    }

    #[test]
    fn evict_unused_movie_libraries_evicts_reparented_child_without_gc() {
        use crate::avm2::Activation;
        use crate::avm2::FunctionArgs;
        use crate::avm2::bytearray::ByteArrayStorage;
        use crate::avm2::globals::flash::display::loader::{
            load_bytes, loader_allocator, unload_and_stop,
        };
        use crate::avm2::object::ByteArrayObject;
        use crate::display_object::{TDisplayObject, TDisplayObjectContainer};
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::SwfMovieData;
        use ruffle_common::duration::FloatDuration;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let child_bytes = minimal_swf_bytes(true);

        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Load a child SWF, then reparent its content onto stage BEFORE calling unloadAndStop()
        // (matching MSP1ContentViewer's skin/mouth/nose loader lifecycle).
        player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let loader_class = activation.avm2().classes().loader;
            let loader = loader_allocator(loader_class, &mut activation).unwrap();
            let storage = ByteArrayStorage::from_vec(activation.context, child_bytes);
            let ba = ByteArrayObject::from_storage(activation.context, storage);
            let args = [ba.into(), crate::avm2::Value::Null];
            load_bytes(
                &mut activation,
                loader.into(),
                FunctionArgs::from_slice(&args),
            )
            .unwrap();
            let root_obj = activation
                .context
                .stage
                .root_clip()
                .unwrap()
                .object2()
                .unwrap();
            let key = crate::string::AvmString::new_utf8(activation.gc(), "__tmp_reparent_loader");
            root_obj.set_dynamic_property(key, loader.into(), activation.gc());
        });

        for _ in 0..5 {
            player.tick(FloatDuration::from_millis(50.0));
        }

        // Reparent loader content to root_clip, call unloadAndStop while content is on stage,
        // then remove content from root_clip.
        player.mutate_with_update_context(|uc| {
            let domain = uc.avm2.stage_domain();
            let mut activation = Activation::from_domain(uc, domain);
            let root_clip = activation.context.stage.root_clip().unwrap();
            let root_obj = root_clip.object2().unwrap();
            let key = crate::string::AvmString::new_utf8(activation.gc(), "__tmp_reparent_loader");
            let loader_val = root_obj.get_dynamic_property(key).unwrap();
            let loader_dobj = loader_val.as_object().unwrap().as_display_object().unwrap();
            let content = loader_dobj
                .as_container()
                .unwrap()
                .child_by_index(0)
                .unwrap();

            // Move content from loader to root_clip (still on stage).
            loader_dobj
                .as_container()
                .unwrap()
                .remove_child(activation.context, content);
            let mut root_container = root_clip.as_container().unwrap();
            root_container.insert_at_index(activation.context, content, 0);

            // unloadAndStop cannot evict yet because `content` is still on stage.
            unload_and_stop(&mut activation, loader_val, FunctionArgs::empty()).unwrap();
            let mn = crate::avm2::Multiname::new(activation.avm2().find_public_namespace(), key);
            let _ = root_obj.delete_property_local(&mut activation, &mn);

            // Detach content from stage (simulating end-of-job clear()).
            root_container.remove_child(activation.context, content);
        });

        // Before eviction, the reparented child's MovieLibrary is still registered.
        assert_eq!(player.runtime_stats().movie_libraries, 2);

        // Lightweight eviction (no stop-the-world GC) must immediately drop the unused
        // MovieLibrary and remove its detached child from OrphanManager.
        let evicted = player.evict_unused_movie_libraries();
        assert_eq!(evicted, 1);
        assert_eq!(player.runtime_stats().movie_libraries, 1);
    }

    #[test]
    fn graphic_renders_after_movie_library_eviction() {
        use crate::display_object::{Graphic, TDisplayObjectContainer};
        use crate::player::{PlayerBuilder, TickMode};
        use crate::tag_utils::{SwfMovie, SwfMovieData};
        use ruffle_common::duration::FloatDuration;
        use std::sync::Arc;

        let root_bytes = minimal_swf_bytes(true);
        let root_movie = SwfMovieData::from_data(
            &root_bytes,
            "https://example.com/root.swf".into(),
            None,
            None,
        )
        .unwrap();
        let child_bytes = minimal_swf_bytes(true);
        let child_movie_data = SwfMovieData::from_data(
            &child_bytes,
            "https://example.com/texture.dbswf".into(),
            None,
            None,
        )
        .unwrap();

        let player = PlayerBuilder::new()
            .with_movie(root_movie)
            .with_tick_mode(TickMode::ConstantRate)
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        player.tick(FloatDuration::from_millis(50.0));

        // Create a Graphic owned by a child movie whose MovieLibrary has already been evicted
        // (simulating DragonBones extracting vector Graphics before `unloadAndStop(false)`
        // and adding them to stage before the first `render()`).
        player.mutate_with_update_context(|uc| {
            let child_movie = SwfMovie::new(uc.gc(), child_movie_data);
            let _ = uc.library.library_for_movie_mut(child_movie);
            let shape = Arc::new(swf::Shape {
                version: 32,
                id: 7,
                shape_bounds: swf::Rectangle {
                    x_min: swf::Twips::ZERO,
                    x_max: swf::Twips::from_pixels(20.0),
                    y_min: swf::Twips::ZERO,
                    y_max: swf::Twips::from_pixels(20.0),
                },
                edge_bounds: swf::Rectangle {
                    x_min: swf::Twips::ZERO,
                    x_max: swf::Twips::from_pixels(20.0),
                    y_min: swf::Twips::ZERO,
                    y_max: swf::Twips::from_pixels(20.0),
                },
                flags: swf::ShapeFlag::empty(),
                styles: swf::ShapeStyles {
                    fill_styles: vec![swf::FillStyle::Color(swf::Color::RED)],
                    line_styles: Vec::new(),
                },
                shape: Vec::new(),
            });
            let graphic = Graphic::from_swf_tag(uc, shape, child_movie);
            // Evict child_movie's library BEFORE adding `graphic` to stage or rendering.
            uc.library.evict_movie(child_movie);
            assert!(uc.library.library_for_movie(child_movie).is_none());

            let root_clip = uc.stage.root_clip().unwrap();
            let mut root_container = root_clip.as_container().unwrap();
            root_container.insert_at_index(uc, graphic.into(), 0);
        });

        // Rendering must fall back to `NullBitmapSource` instead of panicking.
        player.render();
    }
}
