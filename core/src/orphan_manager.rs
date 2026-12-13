//! Special handling for AVM2 orphan objects

use crate::context::UpdateContext;
use crate::display_object::{DisplayObject, DisplayObjectWeak, TDisplayObject};
use crate::tag_utils::{SwfMovie, SwfMovieData};
use fnv::FnvHashSet;
use gc_arena::{Collect, Mutation};
use std::rc::Rc;

/// The list of 'orphan' objects - these objects have no parent,
/// so we need to manually run their frames in `run_all_phases_avm2` to match
/// Flash's behavior. Clips are added to this list with `add_orphan_movie`.
/// and are removed automatically by `cleanup_dead_orphans`.
///
/// We store `DisplayObjectWeak`, since we don't want to keep these objects
/// alive if they would otherwise be garbage-collected. The movie will
/// stop ticking whenever garbage collection runs if there are no more
/// strong references around (this matches Flash's behavior).
#[derive(Collect)]
#[collect(no_drop)]
pub struct OrphanManager<'gc> {
    orphans: Rc<Vec<DisplayObjectWeak<'gc>>>,
    #[collect(require_static)]
    orphan_ptrs: FnvHashSet<*const ()>,
}

impl<'gc> OrphanManager<'gc> {
    fn orphans_mut(&mut self) -> &mut Vec<DisplayObjectWeak<'gc>> {
        Rc::make_mut(&mut self.orphans)
    }

    /// Adds a `MovieClip` to the orphan list. In AVM2, movies advance their
    /// frames even when they are not on a display list. Unfortunately,
    /// multiple SWFS rely on this behavior, so we need to match Flash's
    /// behavior. This should not be called manually - `movie_clip` will
    /// call it when necessary.
    pub fn add_orphan_obj(&mut self, dobj: DisplayObject<'gc>) {
        // Note: comparing pointers is correct because GcWeak keeps its allocation alive,
        // so the pointers can't overlap by accident.
        let ptr = dobj.as_ptr() as *const ();
        if self.orphan_ptrs.insert(ptr) {
            self.orphans_mut().push(dobj.downgrade());
        }
    }

    /// Removes a specific display object from the orphan list (e.g. after `Loader.unloadAndStop`).
    pub fn remove_orphan_obj(&mut self, dobj: DisplayObject<'gc>) {
        let ptr = dobj.as_ptr() as *const ();
        if self.orphan_ptrs.remove(&ptr) {
            self.orphans_mut()
                .retain(|d| !std::ptr::eq(d.as_ptr() as *const (), ptr));
        }
    }

    /// Removes any detached orphan display objects belonging to `movie` (called when a child SWF
    /// is unloaded via `Loader.unloadAndStop` so dead timelines are not traversed on subsequent
    /// `gotoAndStop` / frame ticks before GC collects them).
    pub fn remove_orphans_for_movie(&mut self, movie: SwfMovie<'gc>, mc: &Mutation<'gc>) {
        let ptrs = &mut self.orphan_ptrs;
        let orphans = Rc::make_mut(&mut self.orphans);
        orphans.retain(|d| {
            let keep = match d.upgrade(mc) {
                Some(dobj) => !SwfMovie::ptr_eq(&dobj.movie(), &movie),
                None => false,
            };
            if !keep {
                ptrs.remove(&(d.as_ptr() as *const ()));
            }
            keep
        });
    }

    pub fn each_orphan_obj(
        context: &mut UpdateContext<'gc>,
        mut f: impl FnMut(DisplayObject<'gc>, &mut UpdateContext<'gc>),
    ) {
        // Clone the Rc before iterating over it. Any modifications must go through
        // `Rc::make_mut` in `orphan_objects_mut`, which will leave this `Rc` unmodified.
        // This ensures that any orphan additions/removals done by `f` will not affect
        // the iteration in this method.
        let orphan_objs: Rc<_> = context.orphan_manager.orphans.clone();

        for orphan in orphan_objs.iter() {
            if let Some(dobj) = valid_orphan(*orphan, context.gc()) {
                f(dobj, context);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.orphans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.orphans.is_empty()
    }

    pub(crate) fn raw_orphans(&self) -> &[DisplayObjectWeak<'gc>] {
        &self.orphans
    }

    /// Removes any detached orphan display objects whose underlying `SwfMovieData` pointer is
    /// not in `keep` (used by `Player::evict_unused_movie_libraries` so evicted child SWFs do
    /// not linger in `OrphanManager` across ticks before GC collects them).
    pub fn retain_movies(&mut self, keep: &FnvHashSet<*const SwfMovieData>, mc: &Mutation<'gc>) {
        if self.orphans.is_empty() {
            return;
        }
        let any_drop = self.orphans.iter().any(|d| {
            d.upgrade(mc)
                .is_none_or(|dobj| !keep.contains(&dobj.movie().as_ptr()))
        });
        if !any_drop {
            return;
        }
        let ptrs = &mut self.orphan_ptrs;
        let orphans = Rc::make_mut(&mut self.orphans);
        orphans.retain(|d| {
            let live = match d.upgrade(mc) {
                Some(dobj) => keep.contains(&dobj.movie().as_ptr()),
                None => false,
            };
            if !live {
                ptrs.remove(&(d.as_ptr() as *const ()));
            }
            live
        });
    }

    /// Called at the end of `run_all_phases_avm2` - removes any movies
    /// that have been garbage collected, or are no longer orphans
    /// (they've since acquired a parent).
    pub fn cleanup_dead_orphans(&mut self, mc: &Mutation<'gc>) {
        if self.orphans.is_empty() {
            return;
        }
        // Check read-only first to avoid cloning the `Rc<Vec>` when all entries remain valid.
        let any_drop = self
            .orphans
            .iter()
            .any(|d| valid_orphan(*d, mc).is_none_or(|dobj| !dobj.placed_by_avm2_script()));
        if !any_drop {
            return;
        }
        let ptrs = &mut self.orphan_ptrs;
        let orphans = Rc::make_mut(&mut self.orphans);
        orphans.retain(|d| {
            let keep = if let Some(dobj) = valid_orphan(*d, mc) {
                dobj.placed_by_avm2_script()
            } else {
                false
            };
            if !keep {
                ptrs.remove(&(d.as_ptr() as *const ()));
            }
            keep
        });
    }
}

impl Default for OrphanManager<'_> {
    fn default() -> Self {
        Self {
            orphans: Rc::new(Vec::new()),
            orphan_ptrs: FnvHashSet::default(),
        }
    }
}

/// If the provided `DisplayObjectWeak` should have frames run, returns
/// Some(clip) with an upgraded `MovieClip`.
/// If this returns `None`, the entry should be removed from the orphan list.
fn valid_orphan<'gc>(
    dobj: DisplayObjectWeak<'gc>,
    mc: &Mutation<'gc>,
) -> Option<DisplayObject<'gc>> {
    dobj.upgrade(mc).filter(|dobj| dobj.parent().is_none())
}
