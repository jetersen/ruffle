#![deny(clippy::unwrap_used)]
#![allow(clippy::arc_with_non_send_sync)]

//! Pure-CPU 2D Ruffle [`RenderBackend`] powered by `tiny-skia`.
//!
//! Designed for headless Kubernetes/server rendering without GPU drivers, Mesa/Lavapipe,
//! Vulkan, LLVM JIT, or polygon tessellation (`lyon`).

mod filters;
mod solid_aa;
mod solid_aa_simd;

use solid_aa::{
    FlatPoly, GradientKind, GradientLut, SolidRasterScratch, fill_path_gradient_aa,
    fill_path_solid_aa,
};

use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, ShapeHandle, ShapeHandleImpl, ViewportDimensions,
};
use ruffle_render::bitmap::{
    Bitmap, BitmapHandle, BitmapHandleImpl, BitmapSource, PixelRegion, PixelSnapping, RgbaBufRead,
    SyncHandle,
};
use ruffle_render::commands::{Command, CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::error::Error;
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{
    DistilledShape, DrawCommand, DrawPath, FillRule as RuffleFillRule,
};
use ruffle_render::transform::Transform;
use std::any::Any;
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(feature = "profile")]
use std::time::Instant;
use swf::{
    BlendMode, Color, ColorTransform, FillStyle, Gradient, GradientSpread, LineCapStyle,
    LineJoinStyle,
};
use tiny_skia::{
    BlendMode as SkiaBlend, Color as SkiaColor, FillRule as SkiaFillRule, FilterQuality,
    GradientStop, LineCap, LineJoin, LinearGradient, Mask, Paint, Path, PathBuilder, Pattern,
    Pixmap, PixmapMut, PixmapPaint, PixmapRef, Point, RadialGradient, Rect, Shader, SpreadMode,
    Stroke, Transform as SkiaTransform,
};

#[derive(Debug)]
struct CpuBitmap {
    width: u32,
    height: u32,
    pixmap: Mutex<Pixmap>,
}

impl BitmapHandleImpl for CpuBitmap {}

#[derive(Debug)]
struct CpuSyncHandle {
    /// Premultiplied RGBA bytes covering the requested `bounds`, tightly packed
    /// with `width * 4` bytes per row (matching `BitmapRawData` & `wgpu`).
    rgba: Vec<u8>,
    width: u32,
}

impl SyncHandle for CpuSyncHandle {}

fn snapshot_pixmap_region(pixmap: &Pixmap, bounds: PixelRegion) -> CpuSyncHandle {
    let w = pixmap.width();
    let h = pixmap.height();
    let x0 = bounds.x_min.min(w);
    let y0 = bounds.y_min.min(h);
    let x1 = bounds.x_max.min(w);
    let y1 = bounds.y_max.min(h);
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw == 0 || bh == 0 {
        return CpuSyncHandle {
            rgba: Vec::new(),
            width: 0,
        };
    }
    if x0 == 0 && y0 == 0 && bw == w && bh == h {
        return CpuSyncHandle {
            rgba: pixmap.data().to_vec(),
            width: bw,
        };
    }
    let src = pixmap.data();
    let src_stride = (w as usize) * 4;
    let dst_stride = (bw as usize) * 4;
    let mut rgba = vec![0u8; dst_stride * (bh as usize)];
    for row in 0..(bh as usize) {
        let s_off = (y0 as usize + row) * src_stride + (x0 as usize) * 4;
        let d_off = row * dst_stride;
        rgba[d_off..d_off + dst_stride].copy_from_slice(&src[s_off..s_off + dst_stride]);
    }
    CpuSyncHandle { rgba, width: bw }
}

fn downcast_bitmap(handle: &BitmapHandle) -> &CpuBitmap {
    <dyn Any>::downcast_ref::<CpuBitmap>(&*handle.0).expect("Cpu2d bitmap handle")
}

/// 16.16 fixed-point reciprocal LUT for fast division-free unpremultiplication.
/// For `1 <= a <= 254`, `((c * UNPREMUL_LUT[a] + 0x8000) >> 16).min(255)` avoids hardware `div`.
const UNPREMUL_LUT: [u32; 256] = {
    let mut lut = [0u32; 256];
    let mut a = 1usize;
    while a < 256 {
        lut[a] = ((255u32 << 16) + (a as u32 / 2)) / (a as u32);
        a += 1;
    }
    lut
};

#[derive(Debug, Clone)]
enum GradientPaint {
    Uniform(Color),
    Lut(Arc<GradientLut>),
}

#[derive(Debug, Clone)]
enum CpuFill {
    Solid(Color),
    LinearGradient {
        gradient: Gradient,
        matrix: SkiaTransform,
        spread: SpreadMode,
        identity_paint: GradientPaint,
        identity_shader: Option<Shader<'static>>,
    },
    RadialGradient {
        gradient: Gradient,
        matrix: SkiaTransform,
        spread: SpreadMode,
        focal: f32,
        identity_paint: GradientPaint,
        identity_shader: Option<Shader<'static>>,
    },
    Bitmap {
        handle: BitmapHandle,
        matrix: SkiaTransform,
        smoothed: bool,
        repeating: bool,
    },
}

#[derive(Debug, Clone)]
enum CpuDrawCmd {
    Fill {
        path: Path,
        fill: CpuFill,
        rule: SkiaFillRule,
        flat: Option<FlatPoly>,
    },
    Stroke {
        path: Path,
        fill: CpuFill,
        width: f32,
        cap: LineCap,
        join: LineJoin,
        miter_limit: f32,
    },
}

static NEXT_SHAPE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct CpuShape {
    id: u64,
    cmds: Vec<CpuDrawCmd>,
    /// Union of all command local bounds `(left, top, right, bottom)` in pixels.
    bounds: Option<(f32, f32, f32, f32)>,
    has_hairline: bool,
    /// True when the shape has >= 2 fill commands (used to detect multi-fill shapes
    /// rendered under a translucent `ColorTransform`).
    has_multi_fills: bool,
    /// True when the shape has >= 2 fill commands with partial alpha (`0 < a < 255`),
    /// such as Adobe Flash "Soften Fill Edges" concentric touching rings.
    has_multi_translucent_fills: bool,
}

fn fill_has_partial_alpha(fill: &CpuFill) -> bool {
    match fill {
        CpuFill::Solid(c) => c.a > 0 && c.a < 255,
        CpuFill::LinearGradient { gradient, .. } | CpuFill::RadialGradient { gradient, .. } => {
            gradient
                .records
                .iter()
                .any(|r| r.color.a > 0 && r.color.a < 255)
        }
        CpuFill::Bitmap { .. } => false,
    }
}

/// Box-averages a `2*w x 2*h` premultiplied RGBA buffer into a `w x h` premultiplied RGBA buffer.
fn downsample_2x2_premul(hi: &[u8], lo: &mut [u8], w: usize, h: usize) {
    let hi_stride = w * 2 * 4;
    let lo_stride = w * 4;
    for y in 0..h {
        let r0 = &hi[(y * 2) * hi_stride..(y * 2 + 1) * hi_stride];
        let r1 = &hi[(y * 2 + 1) * hi_stride..(y * 2 + 2) * hi_stride];
        let dst = &mut lo[y * lo_stride..(y + 1) * lo_stride];
        for x in 0..w {
            let i0 = x * 8;
            let i1 = i0 + 4;
            let d = x * 4;
            dst[d] = ((u16::from(r0[i0])
                + u16::from(r0[i1])
                + u16::from(r1[i0])
                + u16::from(r1[i1])
                + 2)
                >> 2) as u8;
            dst[d + 1] = ((u16::from(r0[i0 + 1])
                + u16::from(r0[i1 + 1])
                + u16::from(r1[i0 + 1])
                + u16::from(r1[i1 + 1])
                + 2)
                >> 2) as u8;
            dst[d + 2] = ((u16::from(r0[i0 + 2])
                + u16::from(r0[i1 + 2])
                + u16::from(r1[i0 + 2])
                + u16::from(r1[i1 + 2])
                + 2)
                >> 2) as u8;
            dst[d + 3] = ((u16::from(r0[i0 + 3])
                + u16::from(r0[i1 + 3])
                + u16::from(r1[i0 + 3])
                + u16::from(r1[i1 + 3])
                + 2)
                >> 2) as u8;
        }
    }
}

impl ShapeHandleImpl for CpuShape {}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct CxKey([i16; 8]);

#[inline]
fn cx_key(cx: &ColorTransform) -> CxKey {
    CxKey([
        cx.r_multiply.get(),
        cx.g_multiply.get(),
        cx.b_multiply.get(),
        cx.a_multiply.get(),
        cx.r_add,
        cx.g_add,
        cx.b_add,
        cx.a_add,
    ])
}

#[derive(Clone)]
struct CachedTintedGradient {
    paint: GradientPaint,
    shader: Option<Option<Shader<'static>>>,
}

/// Bounded two-generation cache of tinted gradient LUTs & fallback shaders keyed by
/// `(CpuShape::id, cmd_index, ColorTransform)`.
struct TintedGradientCache {
    half_capacity: usize,
    hot: HashMap<(u64, u32, CxKey), CachedTintedGradient>,
    warm: HashMap<(u64, u32, CxKey), CachedTintedGradient>,
}

impl TintedGradientCache {
    fn new(max_entries: usize) -> Self {
        let half_capacity = (max_entries / 2).max(1);
        Self {
            half_capacity,
            hot: HashMap::new(),
            warm: HashMap::new(),
        }
    }

    fn get(&mut self, key: (u64, u32, CxKey)) -> Option<CachedTintedGradient> {
        if let Some(entry) = self.hot.get(&key) {
            return Some(entry.clone());
        }
        if let Some(entry) = self.warm.remove(&key) {
            if self.hot.len() >= self.half_capacity {
                self.warm = std::mem::take(&mut self.hot);
            }
            self.hot.insert(key, entry.clone());
            return Some(entry);
        }
        None
    }

    fn insert(&mut self, key: (u64, u32, CxKey), entry: CachedTintedGradient) {
        if self.hot.len() >= self.half_capacity {
            self.warm = std::mem::take(&mut self.hot);
        }
        self.hot.insert(key, entry);
    }

    fn clear(&mut self) {
        self.hot.clear();
        self.warm.clear();
    }
}

/// Opt-in dev-only per-frame profiling breakdown recorded by [`Cpu2dRenderBackend::submit_frame`].
///
/// Only compiled when the `profile` Cargo feature is enabled (OFF by default in production builds).
#[cfg(feature = "profile")]
#[derive(Debug, Clone, Default)]
pub struct Cpu2dFrameProfile {
    pub total_ns: u64,
    pub clear_ns: u64,
    pub cache_entries_count: u32,
    pub cache_entries_ns: u64,
    pub shapes_drawn: u32,
    pub shapes_culled: u32,
    pub cmds_culled: u32,
    pub solid_fills: u32,
    pub solid_fill_ns: u64,
    pub linear_grad_identity_fills: u32,
    pub linear_grad_tinted_fills: u32,
    pub linear_grad_shader_build_ns: u64,
    pub linear_grad_fill_ns: u64,
    pub radial_grad_identity_fills: u32,
    pub radial_grad_tinted_fills: u32,
    pub radial_grad_shader_build_ns: u64,
    pub radial_grad_fill_ns: u64,
    pub tinted_grad_cache_hits: u32,
    pub tinted_grad_cache_misses: u32,
    pub bitmap_fills: u32,
    pub bitmap_fill_ns: u64,
    pub strokes: u32,
    pub stroke_ns: u64,
    pub render_bitmaps_identity: u32,
    pub render_bitmaps_tinted: u32,
    pub render_bitmap_ns: u64,
    pub masks_pushed: u32,
    pub masks_full_canvas: u32,
    pub masks_recorded_cmds: u32,
    pub mask_record_ns: u64,
    pub mask_activate_ns: u64,
    pub masked_draws: u32,
    pub blends: u32,
    pub blends_culled: u32,
    pub blend_pixels: u64,
    pub blend_ns: u64,
    pub alpha_masks: u32,
    pub alpha_masks_culled: u32,
    pub alpha_mask_pixels: u64,
    pub alpha_mask_ns: u64,
}

#[cfg(feature = "profile")]
impl Cpu2dFrameProfile {
    /// Formats a compact human-readable single-line/multi-line summary of the last frame.
    pub fn format_summary(&self) -> String {
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        format!(
            "total={:.2}ms clear={:.2}ms cache_entries={}({:.2}ms) \
             shapes={}(culled={},cmds_culled={}) \
             solid={}({:.2}ms) \
             lin_grad=id:{}+tint:{}(build={:.2}ms,fill={:.2}ms) \
             rad_grad=id:{}+tint:{}(build={:.2}ms,fill={:.2}ms) \
             grad_cache=hit:{}/miss:{} \
             bmp_fill={}({:.2}ms) stroke={}({:.2}ms) \
             bmp=id:{}+tint:{}({:.2}ms) \
             masks={}({}full,rec_cmds={},rec={:.2}ms,act={:.2}ms,masked_draws={}) \
             blends={}(culled={},px={},t={:.2}ms) \
             alpha_masks={}(culled={},px={},t={:.2}ms)",
            ms(self.total_ns),
            ms(self.clear_ns),
            self.cache_entries_count,
            ms(self.cache_entries_ns),
            self.shapes_drawn,
            self.shapes_culled,
            self.cmds_culled,
            self.solid_fills,
            ms(self.solid_fill_ns),
            self.linear_grad_identity_fills,
            self.linear_grad_tinted_fills,
            ms(self.linear_grad_shader_build_ns),
            ms(self.linear_grad_fill_ns),
            self.radial_grad_identity_fills,
            self.radial_grad_tinted_fills,
            ms(self.radial_grad_shader_build_ns),
            ms(self.radial_grad_fill_ns),
            self.tinted_grad_cache_hits,
            self.tinted_grad_cache_misses,
            self.bitmap_fills,
            ms(self.bitmap_fill_ns),
            self.strokes,
            ms(self.stroke_ns),
            self.render_bitmaps_identity,
            self.render_bitmaps_tinted,
            ms(self.render_bitmap_ns),
            self.masks_pushed,
            self.masks_full_canvas,
            self.masks_recorded_cmds,
            ms(self.mask_record_ns),
            ms(self.mask_activate_ns),
            self.masked_draws,
            self.blends,
            self.blends_culled,
            self.blend_pixels,
            ms(self.blend_ns),
            self.alpha_masks,
            self.alpha_masks_culled,
            self.alpha_mask_pixels,
            ms(self.alpha_mask_ns),
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ShapeCacheKey(u64, u64);

struct DualHasher {
    h1: u64,
    h2: u64,
}

impl DualHasher {
    fn new() -> Self {
        Self {
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn finish_key(&self) -> ShapeCacheKey {
        ShapeCacheKey(self.h1, self.h2)
    }
}

impl Hasher for DualHasher {
    fn finish(&self) -> u64 {
        self.h1
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h1 ^= u64::from(b);
            self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01b3);
            self.h2 = (self.h2.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
}

fn hash_draw_commands(commands: &[DrawCommand], hasher: &mut DualHasher) {
    commands.len().hash(hasher);
    for cmd in commands {
        match *cmd {
            DrawCommand::MoveTo(p) => {
                0u8.hash(hasher);
                p.x.get().hash(hasher);
                p.y.get().hash(hasher);
            }
            DrawCommand::LineTo(p) => {
                1u8.hash(hasher);
                p.x.get().hash(hasher);
                p.y.get().hash(hasher);
            }
            DrawCommand::QuadraticCurveTo { control, anchor } => {
                2u8.hash(hasher);
                control.x.get().hash(hasher);
                control.y.get().hash(hasher);
                anchor.x.get().hash(hasher);
                anchor.y.get().hash(hasher);
            }
            DrawCommand::CubicCurveTo {
                control_a,
                control_b,
                anchor,
            } => {
                3u8.hash(hasher);
                control_a.x.get().hash(hasher);
                control_a.y.get().hash(hasher);
                control_b.x.get().hash(hasher);
                control_b.y.get().hash(hasher);
                anchor.x.get().hash(hasher);
                anchor.y.get().hash(hasher);
            }
        }
    }
}

fn hash_fill_style(style: &FillStyle, hasher: &mut DualHasher) -> bool {
    match style {
        FillStyle::Color(c) => {
            0u8.hash(hasher);
            [c.r, c.g, c.b, c.a].hash(hasher);
            true
        }
        FillStyle::LinearGradient(g) => {
            1u8.hash(hasher);
            g.hash(hasher);
            true
        }
        FillStyle::RadialGradient(g) => {
            2u8.hash(hasher);
            g.hash(hasher);
            true
        }
        FillStyle::FocalGradient {
            gradient,
            focal_point,
        } => {
            3u8.hash(hasher);
            gradient.hash(hasher);
            focal_point.get().hash(hasher);
            true
        }
        FillStyle::Bitmap { .. } => false,
    }
}

/// Computes a 128-bit content fingerprint of a pure-vector `DistilledShape`.
/// Returns `None` if any path references a per-instance `FillStyle::Bitmap`.
fn hash_distilled_shape(shape: &DistilledShape<'_>) -> Option<ShapeCacheKey> {
    let mut hasher = DualHasher::new();
    shape.paths.len().hash(&mut hasher);
    for path in &shape.paths {
        match path {
            DrawPath::Fill {
                style,
                commands,
                winding_rule,
            } => {
                0u8.hash(&mut hasher);
                if !hash_fill_style(style, &mut hasher) {
                    return None;
                }
                let rule_tag: u8 = match winding_rule {
                    RuffleFillRule::EvenOdd => 0,
                    RuffleFillRule::NonZero => 1,
                };
                rule_tag.hash(&mut hasher);
                hash_draw_commands(commands, &mut hasher);
            }
            DrawPath::Stroke {
                style,
                is_closed,
                commands,
            } => {
                1u8.hash(&mut hasher);
                if !hash_fill_style(style.fill_style(), &mut hasher) {
                    return None;
                }
                is_closed.hash(&mut hasher);
                style.width().get().hash(&mut hasher);
                let cap_tag: u8 = match style.start_cap() {
                    LineCapStyle::None => 0,
                    LineCapStyle::Round => 1,
                    LineCapStyle::Square => 2,
                };
                cap_tag.hash(&mut hasher);
                match style.join_style() {
                    LineJoinStyle::Round => 0u8.hash(&mut hasher),
                    LineJoinStyle::Bevel => 1u8.hash(&mut hasher),
                    LineJoinStyle::Miter(m) => {
                        2u8.hash(&mut hasher);
                        m.get().hash(&mut hasher);
                    }
                }
                hash_draw_commands(commands, &mut hasher);
            }
        }
    }
    Some(hasher.finish_key())
}

struct ShapeCacheInner {
    half_capacity: usize,
    fast_half_capacity: usize,
    hot: HashMap<ShapeCacheKey, Arc<CpuShape>>,
    warm: HashMap<ShapeCacheKey, Arc<CpuShape>>,
    fast_hot: HashMap<(u64, u16), Arc<CpuShape>>,
    fast_warm: HashMap<(u64, u16), Arc<CpuShape>>,
    hits: u64,
    fast_hits: u64,
    misses: u64,
}

impl ShapeCacheInner {
    fn new(max_entries: usize) -> Self {
        let half_capacity = if max_entries == 0 {
            0
        } else {
            (max_entries / 2).max(1)
        };
        // Multiple `(movie_uid, character_id)` entries can deduplicate onto the same content-hashed
        // `CpuShape`, so give the lightweight fast-lookup map 4x the entry budget to avoid premature
        // generation rotation while adding zero extra `CpuShape` memory.
        let fast_half_capacity = half_capacity.saturating_mul(4);
        Self {
            half_capacity,
            fast_half_capacity,
            hot: HashMap::new(),
            warm: HashMap::new(),
            fast_hot: HashMap::new(),
            fast_warm: HashMap::new(),
            hits: 0,
            fast_hits: 0,
            misses: 0,
        }
    }

    fn get(&mut self, key: ShapeCacheKey) -> Option<Arc<CpuShape>> {
        if self.half_capacity == 0 {
            return None;
        }
        if let Some(shape) = self.hot.get(&key) {
            self.hits += 1;
            return Some(Arc::clone(shape));
        }
        if let Some(shape) = self.warm.remove(&key) {
            self.hits += 1;
            if self.hot.len() >= self.half_capacity {
                self.warm = std::mem::take(&mut self.hot);
            }
            self.hot.insert(key, Arc::clone(&shape));
            return Some(shape);
        }
        self.misses += 1;
        None
    }

    fn insert(&mut self, key: ShapeCacheKey, shape: Arc<CpuShape>) {
        if self.half_capacity == 0 {
            return;
        }
        if self.hot.len() >= self.half_capacity {
            self.warm = std::mem::take(&mut self.hot);
        }
        self.hot.insert(key, shape);
    }

    fn get_fast(&mut self, key: (u64, u16)) -> Option<Arc<CpuShape>> {
        if self.half_capacity == 0 {
            return None;
        }
        if let Some(shape) = self.fast_hot.get(&key) {
            self.hits += 1;
            self.fast_hits += 1;
            return Some(Arc::clone(shape));
        }
        if let Some(shape) = self.fast_warm.remove(&key) {
            self.hits += 1;
            self.fast_hits += 1;
            if self.fast_hot.len() >= self.fast_half_capacity {
                self.fast_warm = std::mem::take(&mut self.fast_hot);
            }
            self.fast_hot.insert(key, Arc::clone(&shape));
            return Some(shape);
        }
        None
    }

    fn insert_fast(&mut self, key: (u64, u16), shape: Arc<CpuShape>) {
        if self.fast_half_capacity == 0 {
            return;
        }
        if self.fast_hot.len() >= self.fast_half_capacity {
            self.fast_warm = std::mem::take(&mut self.fast_hot);
        }
        self.fast_hot.insert(key, shape);
    }
}

/// Thread-safe, bounded two-generation cache of compiled pure-vector `CpuShape`s.
///
/// Clone and pass into [`Cpu2dRenderBackend::new_with_shape_cache`] to reuse compiled
/// `tiny-skia` paths across repeated child SWF loads and concurrent worker threads.
#[derive(Clone)]
pub struct CpuShapeCache {
    inner: Arc<Mutex<ShapeCacheInner>>,
}

impl CpuShapeCache {
    /// Creates a bounded cache holding up to `max_entries` compiled shapes (`0` disables caching).
    pub fn new(max_entries: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ShapeCacheInner::new(max_entries))),
        }
    }

    pub fn len(&self) -> usize {
        let guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.hot.len() + guard.warm.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.hot.clear();
        guard.warm.clear();
        guard.fast_hot.clear();
        guard.fast_warm.clear();
    }

    /// Returns `(hits, misses)` counters since creation (where `hits` includes fast `(uid, id)` hits).
    pub fn stats(&self) -> (u64, u64) {
        let guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        (guard.hits, guard.misses)
    }

    /// Returns fast `(movie_uid, character_id)` lookup hits (bypassed distillation and hashing).
    pub fn fast_hits(&self) -> u64 {
        let guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.fast_hits
    }

    fn get(&self, key: ShapeCacheKey) -> Option<Arc<CpuShape>> {
        let mut guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.get(key)
    }

    fn insert(&self, key: ShapeCacheKey, shape: Arc<CpuShape>) {
        let mut guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.insert(key, shape);
    }

    fn get_fast(&self, key: (u64, u16)) -> Option<Arc<CpuShape>> {
        let mut guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.get_fast(key)
    }

    fn insert_fast(&self, key: (u64, u16), shape: Arc<CpuShape>) {
        let mut guard = self.inner.lock().expect("CpuShapeCache lock poisoned");
        guard.insert_fast(key, shape);
    }
}

fn downcast_shape(handle: &ShapeHandle) -> &CpuShape {
    <dyn Any>::downcast_ref::<CpuShape>(&*handle.0).expect("Cpu2d shape handle")
}

fn mat_to_skia(m: Matrix) -> SkiaTransform {
    SkiaTransform::from_row(
        m.a,
        m.b,
        m.c,
        m.d,
        m.tx.to_pixels() as f32,
        m.ty.to_pixels() as f32,
    )
}

fn swf_mat_to_skia(m: swf::Matrix) -> SkiaTransform {
    SkiaTransform::from_row(
        m.a.to_f32(),
        m.b.to_f32(),
        m.c.to_f32(),
        m.d.to_f32(),
        m.tx.to_pixels() as f32,
        m.ty.to_pixels() as f32,
    )
}

fn build_path(commands: &[DrawCommand], close: bool) -> Option<Path> {
    let mut pb = PathBuilder::new();
    for cmd in commands {
        match *cmd {
            DrawCommand::MoveTo(p) => pb.move_to(p.x.to_pixels() as f32, p.y.to_pixels() as f32),
            DrawCommand::LineTo(p) => pb.line_to(p.x.to_pixels() as f32, p.y.to_pixels() as f32),
            DrawCommand::QuadraticCurveTo { control, anchor } => pb.quad_to(
                control.x.to_pixels() as f32,
                control.y.to_pixels() as f32,
                anchor.x.to_pixels() as f32,
                anchor.y.to_pixels() as f32,
            ),
            DrawCommand::CubicCurveTo {
                control_a,
                control_b,
                anchor,
            } => pb.cubic_to(
                control_a.x.to_pixels() as f32,
                control_a.y.to_pixels() as f32,
                control_b.x.to_pixels() as f32,
                control_b.y.to_pixels() as f32,
                anchor.x.to_pixels() as f32,
                anchor.y.to_pixels() as f32,
            ),
        }
    }
    if close {
        pb.close();
    }
    pb.finish()
}

fn uniform_gradient_swf_color(g: &Gradient, cx: &ColorTransform) -> Option<Color> {
    let first = match g.records.first() {
        Some(r) => cx * r.color,
        None => return Some(Color::from_rgba(0)),
    };
    if g.records[1..].iter().all(|r| cx * r.color == first) {
        Some(first)
    } else {
        None
    }
}

fn uniform_gradient_color(g: &Gradient, cx: &ColorTransform) -> Option<SkiaColor> {
    uniform_gradient_swf_color(g, cx).map(|c| SkiaColor::from_rgba8(c.r, c.g, c.b, c.a))
}

fn build_gradient_paint(g: &Gradient, cx: &ColorTransform) -> GradientPaint {
    if let Some(c) = uniform_gradient_swf_color(g, cx) {
        return GradientPaint::Uniform(c);
    }
    // Flash SWF gradients have at most 15 stops; avoid heap allocation on the stack.
    if g.records.len() <= 16 {
        let mut stops = [(0.0f32, [0u8; 4]); 16];
        for (dst, r) in stops.iter_mut().zip(g.records.iter()) {
            let c = cx * r.color;
            *dst = (
                (r.ratio as f32 / 255.0).clamp(0.0, 1.0),
                [c.r, c.g, c.b, c.a],
            );
        }
        return GradientPaint::Lut(Arc::new(GradientLut::from_stops(&stops[..g.records.len()])));
    }
    let stops: Vec<(f32, [u8; 4])> = g
        .records
        .iter()
        .map(|r| {
            let c = cx * r.color;
            (
                (r.ratio as f32 / 255.0).clamp(0.0, 1.0),
                [c.r, c.g, c.b, c.a],
            )
        })
        .collect();
    GradientPaint::Lut(Arc::new(GradientLut::from_stops(&stops)))
}

fn build_linear_gradient_shader(
    gradient: &Gradient,
    matrix: SkiaTransform,
    spread: SpreadMode,
    cx: &ColorTransform,
) -> Option<Shader<'static>> {
    if let Some(c) = uniform_gradient_color(gradient, cx) {
        return Some(Shader::SolidColor(c));
    }
    let stops = gradient_stops(gradient, cx);
    LinearGradient::new(
        Point::from_xy(-819.2, 0.0),
        Point::from_xy(819.2, 0.0),
        stops,
        spread,
        matrix,
    )
}

fn build_radial_gradient_shader(
    gradient: &Gradient,
    matrix: SkiaTransform,
    spread: SpreadMode,
    focal: f32,
    cx: &ColorTransform,
) -> Option<Shader<'static>> {
    if let Some(c) = uniform_gradient_color(gradient, cx) {
        return Some(Shader::SolidColor(c));
    }
    let stops = gradient_stops(gradient, cx);
    RadialGradient::new(
        Point::from_xy(focal * 819.2, 0.0),
        Point::from_xy(0.0, 0.0),
        819.2,
        stops,
        spread,
        matrix,
    )
}

fn convert_fill(
    style: &FillStyle,
    bitmap_source: &dyn BitmapSource,
    backend: &mut Cpu2dRenderBackend,
) -> Option<CpuFill> {
    match style {
        FillStyle::Color(c) => Some(CpuFill::Solid(*c)),
        FillStyle::LinearGradient(g) => {
            let matrix = swf_mat_to_skia(g.matrix);
            let spread = map_spread(g.spread);
            let identity_paint = build_gradient_paint(g, &ColorTransform::IDENTITY);
            let identity_shader =
                build_linear_gradient_shader(g, matrix, spread, &ColorTransform::IDENTITY);
            Some(CpuFill::LinearGradient {
                gradient: g.clone(),
                matrix,
                spread,
                identity_paint,
                identity_shader,
            })
        }
        FillStyle::RadialGradient(g) => {
            let matrix = swf_mat_to_skia(g.matrix);
            let spread = map_spread(g.spread);
            let identity_paint = build_gradient_paint(g, &ColorTransform::IDENTITY);
            let identity_shader =
                build_radial_gradient_shader(g, matrix, spread, 0.0, &ColorTransform::IDENTITY);
            Some(CpuFill::RadialGradient {
                gradient: g.clone(),
                matrix,
                spread,
                focal: 0.0,
                identity_paint,
                identity_shader,
            })
        }
        FillStyle::FocalGradient {
            gradient,
            focal_point,
        } => {
            let matrix = swf_mat_to_skia(gradient.matrix);
            let spread = map_spread(gradient.spread);
            let focal = focal_point.to_f32().clamp(-0.98, 0.98);
            let identity_paint = build_gradient_paint(gradient, &ColorTransform::IDENTITY);
            let identity_shader = build_radial_gradient_shader(
                gradient,
                matrix,
                spread,
                focal,
                &ColorTransform::IDENTITY,
            );
            Some(CpuFill::RadialGradient {
                gradient: gradient.clone(),
                matrix,
                spread,
                focal,
                identity_paint,
                identity_shader,
            })
        }
        FillStyle::Bitmap {
            id,
            matrix,
            is_smoothed,
            is_repeating,
        } => {
            let handle = bitmap_source.bitmap_handle(*id, backend)?;
            // SWF bitmap fill matrix operates in twips (1/20 px per texel).
            let m = swf_mat_to_skia(*matrix).pre_scale(1.0 / 20.0, 1.0 / 20.0);
            Some(CpuFill::Bitmap {
                handle,
                matrix: m,
                smoothed: *is_smoothed,
                repeating: *is_repeating,
            })
        }
    }
}

fn apply_cxform_color(c: Color, cx: &ColorTransform) -> SkiaColor {
    let out = cx * c;
    SkiaColor::from_rgba8(out.r, out.g, out.b, out.a)
}

fn map_spread(s: GradientSpread) -> SpreadMode {
    match s {
        GradientSpread::Pad => SpreadMode::Pad,
        GradientSpread::Reflect => SpreadMode::Reflect,
        GradientSpread::Repeat => SpreadMode::Repeat,
    }
}

fn map_blend(mode: &RenderBlendMode) -> SkiaBlend {
    match mode {
        RenderBlendMode::Builtin(b) => match b {
            BlendMode::Normal | BlendMode::Layer => SkiaBlend::SourceOver,
            BlendMode::Multiply => SkiaBlend::Multiply,
            BlendMode::Screen => SkiaBlend::Screen,
            BlendMode::Lighten => SkiaBlend::Lighten,
            BlendMode::Darken => SkiaBlend::Darken,
            BlendMode::Add => SkiaBlend::Plus,
            BlendMode::Difference => SkiaBlend::Difference,
            BlendMode::Overlay => SkiaBlend::Overlay,
            BlendMode::HardLight => SkiaBlend::HardLight,
            BlendMode::Erase => SkiaBlend::DestinationOut,
            BlendMode::Alpha => SkiaBlend::DestinationIn,
            _ => SkiaBlend::SourceOver,
        },
        RenderBlendMode::Shader(_) => SkiaBlend::SourceOver,
    }
}

fn is_alpha_only_cxform(cx: &ColorTransform) -> Option<f32> {
    if cx.r_multiply == swf::Fixed8::ONE
        && cx.g_multiply == swf::Fixed8::ONE
        && cx.b_multiply == swf::Fixed8::ONE
        && cx.r_add == 0
        && cx.g_add == 0
        && cx.b_add == 0
        && cx.a_add == 0
    {
        Some(cx.a_multiply.to_f32().clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Fast integer fixed-point ColorTransform tint into a caller-supplied scratch RGBA buffer
/// (zero heap allocations and zero float divisions).
fn tint_pixmap_into(src: &Pixmap, cx: &ColorTransform, dst: &mut [u8]) {
    tint_rgba_slice_into(src.data(), cx, dst);
}

fn tint_rgba_slice_into(src: &[u8], cx: &ColorTransform, dst: &mut [u8]) {
    if *cx == ColorTransform::IDENTITY {
        dst.copy_from_slice(src);
        return;
    }
    let rm = i32::from(cx.r_multiply.get());
    let gm = i32::from(cx.g_multiply.get());
    let bm = i32::from(cx.b_multiply.get());
    let am = i32::from(cx.a_multiply.get());
    let ra = i32::from(cx.r_add);
    let ga = i32::from(cx.g_add);
    let ba = i32::from(cx.b_add);
    let aa = i32::from(cx.a_add);

    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        let a_in = s[3];
        if a_in == 0 && aa <= 0 {
            *d = [0, 0, 0, 0];
            continue;
        }
        let (r, g, b) = if a_in == 255 {
            (i32::from(s[0]), i32::from(s[1]), i32::from(s[2]))
        } else if a_in > 0 {
            let inv = UNPREMUL_LUT[a_in as usize];
            (
                (((u32::from(s[0]) * inv + 0x8000) >> 16).min(255)) as i32,
                (((u32::from(s[1]) * inv + 0x8000) >> 16).min(255)) as i32,
                (((u32::from(s[2]) * inv + 0x8000) >> 16).min(255)) as i32,
            )
        } else {
            (0, 0, 0)
        };
        let a_out = (((i32::from(a_in) * am + 128) >> 8) + aa).clamp(0, 255);
        if a_out == 0 {
            *d = [0, 0, 0, 0];
            continue;
        }
        let r_out = (((r * rm + 128) >> 8) + ra).clamp(0, 255);
        let g_out = (((g * gm + 128) >> 8) + ga).clamp(0, 255);
        let b_out = (((b * bm + 128) >> 8) + ba).clamp(0, 255);
        if a_out == 255 {
            *d = [r_out as u8, g_out as u8, b_out as u8, 255];
        } else {
            let ao = a_out as u32;
            *d = [
                (((r_out as u32 * ao + 128) * 257) >> 16) as u8,
                (((g_out as u32 * ao + 128) * 257) >> 16) as u8,
                (((b_out as u32 * ao + 128) * 257) >> 16) as u8,
                a_out as u8,
            ];
        }
    }
}

fn gradient_stops(g: &Gradient, cx: &ColorTransform) -> Vec<GradientStop> {
    let mut stops: Vec<GradientStop> = g
        .records
        .iter()
        .map(|r| {
            GradientStop::new(
                (r.ratio as f32 / 255.0).clamp(0.0, 1.0),
                apply_cxform_color(r.color, cx),
            )
        })
        .collect();
    if stops.is_empty() {
        stops.push(GradientStop::new(0.0, SkiaColor::TRANSPARENT));
        stops.push(GradientStop::new(1.0, SkiaColor::TRANSPARENT));
    } else if stops.len() == 1 {
        let c = apply_cxform_color(g.records[0].color, cx);
        stops = vec![GradientStop::new(0.0, c), GradientStop::new(1.0, c)];
    }
    stops
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskPhase {
    Recording,
    Active,
    Clearing,
}

struct MaskEntry {
    phase: MaskPhase,
    mask: Mask,
    is_full_canvas: bool,
    is_empty: bool,
    dirty_bounds: Option<(f32, f32, f32, f32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveMaskMode {
    None,
    Single(usize),
    Combined,
}

fn effective_mask<'b>(
    mode: ActiveMaskMode,
    masks: &'b [MaskEntry],
    combined: &'b Option<Mask>,
) -> Option<&'b Mask> {
    match mode {
        ActiveMaskMode::None => None,
        ActiveMaskMode::Single(idx) => Some(&masks[idx].mask),
        ActiveMaskMode::Combined => combined.as_ref(),
    }
}

fn is_all_opaque_mask(mask: &Mask) -> bool {
    let data = mask.data();
    let (chunks, rem) = data.as_chunks::<8>();
    chunks.iter().all(|c| u64::from_ne_bytes(*c) == u64::MAX) && rem.iter().all(|&b| b == 255)
}

#[inline]
fn shift_origin(ts: SkiaTransform, origin: (f32, f32)) -> SkiaTransform {
    SkiaTransform {
        tx: ts.tx - origin.0,
        ty: ts.ty - origin.1,
        ..ts
    }
}

#[inline]
fn rect_to_ltrb(rect: Rect) -> (f32, f32, f32, f32) {
    (rect.left(), rect.top(), rect.right(), rect.bottom())
}

#[inline]
fn transformed_aabb(ltrb: (f32, f32, f32, f32), ts: SkiaTransform) -> (f32, f32, f32, f32) {
    let (l, t, r, b) = ltrb;
    let x_l = ts.sx * l;
    let x_r = ts.sx * r;
    let x_t = ts.kx * t;
    let x_b = ts.kx * b;
    let y_l = ts.ky * l;
    let y_r = ts.ky * r;
    let y_t = ts.sy * t;
    let y_b = ts.sy * b;
    let min_x = x_l.min(x_r) + x_t.min(x_b) + ts.tx;
    let max_x = x_l.max(x_r) + x_t.max(x_b) + ts.tx;
    let min_y = y_l.min(y_r) + y_t.min(y_b) + ts.ty;
    let max_y = y_l.max(y_r) + y_t.max(y_b) + ts.ty;
    (min_x, min_y, max_x, max_y)
}

#[inline]
fn aabb_is_finite(a: (f32, f32, f32, f32)) -> bool {
    a.0.is_finite() && a.1.is_finite() && a.2.is_finite() && a.3.is_finite()
}

#[inline]
fn union_aabb(acc: &mut Option<(f32, f32, f32, f32)>, b: (f32, f32, f32, f32)) {
    match acc {
        Some(a) => {
            a.0 = a.0.min(b.0);
            a.1 = a.1.min(b.1);
            a.2 = a.2.max(b.2);
            a.3 = a.3.max(b.3);
        }
        None => *acc = Some(b),
    }
}

#[inline]
fn intersect_aabb(
    a: (f32, f32, f32, f32),
    b: (f32, f32, f32, f32),
) -> Option<(f32, f32, f32, f32)> {
    let x0 = a.0.max(b.0);
    let y0 = a.1.max(b.1);
    let x1 = a.2.min(b.2);
    let y1 = a.3.min(b.3);
    if x0 < x1 && y0 < y1 {
        Some((x0, y0, x1, y1))
    } else {
        None
    }
}

#[inline]
fn aabb_intersects_clip(a: (f32, f32, f32, f32), clip: (f32, f32, f32, f32)) -> bool {
    if !aabb_is_finite(a) {
        return true;
    }
    a.2 >= clip.0 && a.0 <= clip.2 && a.3 >= clip.1 && a.1 <= clip.3
}

/// Estimates the tight screen-space bounding box of `commands` relative to `origin`.
/// Returns `Ok(Some(aabb))` for bounded non-empty commands, `Ok(None)` if no drawable commands,
/// or `Err(())` if any transform produces non-finite coordinates (caller falls back to full target).
fn accumulate_commands_bounds(
    commands: &[Command],
    origin: (f32, f32),
    bounds: &mut Option<(f32, f32, f32, f32)>,
) -> Result<(), ()> {
    let mut non_color_mask_depth: u32 = 0;
    for cmd in commands {
        match cmd {
            Command::PushMask | Command::DeactivateMask => {
                non_color_mask_depth = non_color_mask_depth.saturating_add(1);
            }
            Command::ActivateMask | Command::PopMask => {
                non_color_mask_depth = non_color_mask_depth.saturating_sub(1);
            }
            _ if non_color_mask_depth > 0 => {}
            Command::RenderShape { shape, transform } => {
                let data = downcast_shape(shape);
                if let Some(ltrb) = data.bounds {
                    let ts = shift_origin(mat_to_skia(transform.matrix), origin);
                    let aabb = transformed_aabb(ltrb, ts);
                    if !aabb_is_finite(aabb) {
                        return Err(());
                    }
                    let pad = if data.has_hairline { 4.0 } else { 2.0 };
                    union_aabb(
                        bounds,
                        (aabb.0 - pad, aabb.1 - pad, aabb.2 + pad, aabb.3 + pad),
                    );
                }
            }
            Command::RenderBitmap {
                bitmap, transform, ..
            }
            | Command::RenderStage3D { bitmap, transform } => {
                let bmp = downcast_bitmap(bitmap);
                let ts = shift_origin(mat_to_skia(transform.matrix), origin);
                let aabb = transformed_aabb((0.0, 0.0, bmp.width as f32, bmp.height as f32), ts);
                if !aabb_is_finite(aabb) {
                    return Err(());
                }
                union_aabb(
                    bounds,
                    (aabb.0 - 2.0, aabb.1 - 2.0, aabb.2 + 2.0, aabb.3 + 2.0),
                );
            }
            Command::DrawRect { matrix, .. } | Command::DrawLineRect { matrix, .. } => {
                let ts = shift_origin(mat_to_skia(*matrix), origin);
                let aabb = transformed_aabb((0.0, 0.0, 1.0, 1.0), ts);
                if !aabb_is_finite(aabb) {
                    return Err(());
                }
                union_aabb(
                    bounds,
                    (aabb.0 - 2.0, aabb.1 - 2.0, aabb.2 + 2.0, aabb.3 + 2.0),
                );
            }
            Command::DrawLine { matrix, .. } => {
                let ts = shift_origin(mat_to_skia(*matrix), origin);
                let aabb = transformed_aabb((0.0, 0.0, 1.0, 0.0), ts);
                if !aabb_is_finite(aabb) {
                    return Err(());
                }
                union_aabb(
                    bounds,
                    (aabb.0 - 2.0, aabb.1 - 2.0, aabb.2 + 2.0, aabb.3 + 2.0),
                );
            }
            Command::Blend(inner, _) => {
                accumulate_commands_bounds(&inner.commands, origin, bounds)?;
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                let mut m_bounds = None;
                accumulate_commands_bounds(&mask_commands.commands, origin, &mut m_bounds)?;
                let mut e_bounds = None;
                accumulate_commands_bounds(&maskee_commands.commands, origin, &mut e_bounds)?;
                if let (Some(a), Some(b)) = (m_bounds, e_bounds)
                    && let Some(inter) = intersect_aabb(a, b)
                {
                    union_aabb(bounds, inter);
                }
            }
        }
    }
    Ok(())
}

/// Returns `true` if any pixel in a premultiplied RGBA8 row has non-zero alpha.
#[inline]
fn row_has_non_zero_alpha(row: &[u8]) -> bool {
    // In premultiplied RGBA8, alpha == 0 iff the entire pixel is [0, 0, 0, 0],
    // so checking 8 bytes (2 pixels) at a time skips transparent rows rapidly.
    let (chunks, rem) = row.as_chunks::<8>();
    if chunks.iter().any(|c| u64::from_ne_bytes(*c) != 0) {
        return true;
    }
    rem.as_chunks::<4>().0.iter().any(|px| px[3] != 0)
}

/// Finds the tight inclusive `[y0, y1]` range of rows containing non-zero alpha.
fn non_empty_row_range_bytes(data: &[u8], w: usize, h: usize) -> Option<(usize, usize)> {
    let row_bytes = w * 4;
    let mut y0 = 0usize;
    while y0 < h && !row_has_non_zero_alpha(&data[y0 * row_bytes..(y0 + 1) * row_bytes]) {
        y0 += 1;
    }
    if y0 == h {
        return None;
    }
    let mut y1 = h - 1;
    while y1 > y0 && !row_has_non_zero_alpha(&data[y1 * row_bytes..(y1 + 1) * row_bytes]) {
        y1 -= 1;
    }
    Some((y0, y1))
}

fn non_empty_row_range(pixmap: &Pixmap) -> Option<(usize, usize)> {
    non_empty_row_range_bytes(
        pixmap.data(),
        pixmap.width() as usize,
        pixmap.height() as usize,
    )
}

struct CpuDrawer<'a> {
    target: PixmapMut<'a>,
    origin: (f32, f32),
    anti_alias: bool,
    blend: SkiaBlend,
    masks: Vec<MaskEntry>,
    active_mask_mode: ActiveMaskMode,
    active_clip_bounds: Option<(f32, f32, f32, f32)>,
    combined_mask: Option<Mask>,
    scratch_buf_pool: &'a mut Vec<Vec<u8>>,
    mask_pool: &'a mut Vec<Mask>,
    tinted_gradients: &'a mut TintedGradientCache,
    solid_scratch: &'a mut SolidRasterScratch,
    #[cfg(feature = "profile")]
    profile: Option<&'a mut Cpu2dFrameProfile>,
}

impl Drop for CpuDrawer<'_> {
    fn drop(&mut self) {
        for entry in self.masks.drain(..) {
            if self.mask_pool.len() < 8 {
                self.mask_pool.push(entry.mask);
            }
        }
        if let Some(m) = self.combined_mask.take()
            && self.mask_pool.len() < 8
        {
            self.mask_pool.push(m);
        }
    }
}

impl<'a> CpuDrawer<'a> {
    #[cfg_attr(feature = "profile", expect(clippy::too_many_arguments))]
    fn new(
        target: PixmapMut<'a>,
        origin: (f32, f32),
        anti_alias: bool,
        scratch_buf_pool: &'a mut Vec<Vec<u8>>,
        mask_pool: &'a mut Vec<Mask>,
        tinted_gradients: &'a mut TintedGradientCache,
        solid_scratch: &'a mut SolidRasterScratch,
        #[cfg(feature = "profile")] profile: Option<&'a mut Cpu2dFrameProfile>,
    ) -> Self {
        let (w, h) = (target.width() as f32, target.height() as f32);
        Self {
            target,
            origin,
            anti_alias,
            blend: SkiaBlend::SourceOver,
            masks: Vec::new(),
            active_mask_mode: ActiveMaskMode::None,
            active_clip_bounds: Some((0.0, 0.0, w, h)),
            combined_mask: None,
            scratch_buf_pool,
            mask_pool,
            tinted_gradients,
            solid_scratch,
            #[cfg(feature = "profile")]
            profile,
        }
    }

    #[inline]
    fn target_bounds(&self) -> (f32, f32, f32, f32) {
        (
            0.0,
            0.0,
            self.target.width() as f32,
            self.target.height() as f32,
        )
    }

    #[inline]
    fn apply_origin(&self, ts: SkiaTransform) -> SkiaTransform {
        shift_origin(ts, self.origin)
    }

    fn take_scratch_buf_raw(&mut self, byte_len: usize) -> Vec<u8> {
        // Reuse the smallest pooled buffer that already has capacity >= byte_len,
        // or the largest pooled buffer to minimize reallocations.
        if let Some(idx) = self
            .scratch_buf_pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= byte_len)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
        {
            let mut buf = self.scratch_buf_pool.swap_remove(idx);
            buf.resize(byte_len, 0);
            return buf;
        }
        if let Some(mut buf) = self.scratch_buf_pool.pop() {
            buf.resize(byte_len, 0);
            return buf;
        }
        vec![0u8; byte_len]
    }

    fn take_scratch_buf(&mut self, byte_len: usize) -> Vec<u8> {
        let mut buf = self.take_scratch_buf_raw(byte_len);
        buf.fill(0);
        buf
    }

    fn return_scratch_buf(&mut self, buf: Vec<u8>) {
        if self.scratch_buf_pool.len() < 8 {
            self.scratch_buf_pool.push(buf);
        }
    }

    fn take_mask(&mut self, w: u32, h: u32) -> Option<Mask> {
        if let Some(idx) = self
            .mask_pool
            .iter()
            .position(|m| m.width() == w && m.height() == h)
        {
            let mut m = self.mask_pool.swap_remove(idx);
            m.clear();
            return Some(m);
        }
        Mask::new(w, h)
    }

    fn return_mask(&mut self, mask: Mask) {
        if self.mask_pool.len() < 8 {
            self.mask_pool.push(mask);
        }
    }

    fn is_recording_mask(&self) -> bool {
        !self.is_clearing_mask()
            && self
                .masks
                .last()
                .is_some_and(|m| m.phase == MaskPhase::Recording)
    }

    fn is_clearing_mask(&self) -> bool {
        self.masks.iter().any(|m| m.phase == MaskPhase::Clearing)
    }

    fn rebuild_active_mask(&mut self) {
        let (w, h) = (self.target.width(), self.target.height());
        let mut clip = Some((0.0, 0.0, w as f32, h as f32));
        let mut first_idx: Option<usize> = None;
        let mut active_count = 0usize;
        for (i, entry) in self.masks.iter().enumerate() {
            if entry.phase != MaskPhase::Active {
                continue;
            }
            if entry.is_empty {
                clip = None;
                break;
            }
            if !entry.is_full_canvas {
                if let (Some(c), Some(db)) = (clip, entry.dirty_bounds) {
                    clip = intersect_aabb(c, db);
                } else {
                    clip = None;
                    break;
                }
                if first_idx.is_none() {
                    first_idx = Some(i);
                }
                active_count += 1;
            }
        }
        self.active_clip_bounds = clip;

        if clip.is_none() || active_count == 0 {
            self.active_mask_mode = ActiveMaskMode::None;
            return;
        }
        if active_count == 1
            && let Some(idx) = first_idx
        {
            self.active_mask_mode = ActiveMaskMode::Single(idx);
            return;
        }

        let mut dst = self
            .combined_mask
            .take()
            .filter(|m| m.width() == w && m.height() == h)
            .or_else(|| self.take_mask(w, h));
        let Some(mut combined) = dst.take() else {
            self.active_mask_mode = ActiveMaskMode::None;
            return;
        };

        // Only combine rows inside the intersected active mask clip band.
        let (row_start, row_end) = if let Some((_, y0, _, y1)) = clip {
            let sy = (y0.floor().max(0.0) as usize).min(h as usize);
            let ey = (y1.ceil().max(0.0) as usize).min(h as usize);
            (sy * (w as usize), ey * (w as usize))
        } else {
            (0, (w as usize) * (h as usize))
        };

        let mut initialized = false;
        for entry in &self.masks {
            if entry.phase != MaskPhase::Active || entry.is_full_canvas {
                continue;
            }
            let src_slice = &entry.mask.data()[row_start..row_end];
            let dst_slice = &mut combined.data_mut()[row_start..row_end];
            if !initialized {
                dst_slice.copy_from_slice(src_slice);
                initialized = true;
            } else {
                for (a, &b) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    let av = *a;
                    if av == 0 || b == 255 {
                        continue;
                    }
                    if b == 0 {
                        *a = 0;
                    } else {
                        *a = (((u32::from(av) * u32::from(b) + 128) * 257) >> 16) as u8;
                    }
                }
            }
        }
        self.combined_mask = Some(combined);
        self.active_mask_mode = ActiveMaskMode::Combined;
    }

    fn resolve_gradient_paint(
        &mut self,
        shape_cmd: Option<(u64, u32)>,
        gradient: &Gradient,
        identity_paint: &GradientPaint,
        cx: &ColorTransform,
    ) -> GradientPaint {
        if *cx == ColorTransform::IDENTITY {
            return identity_paint.clone();
        }
        if let Some((shape_id, cmd_idx)) = shape_cmd {
            let key = (shape_id, cmd_idx, cx_key(cx));
            if let Some(hit) = self.tinted_gradients.get(key) {
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.tinted_grad_cache_hits += 1;
                }
                return hit.paint;
            }
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.tinted_grad_cache_misses += 1;
            }
            let paint = build_gradient_paint(gradient, cx);
            self.tinted_gradients.insert(
                key,
                CachedTintedGradient {
                    paint: paint.clone(),
                    shader: None,
                },
            );
            return paint;
        }
        build_gradient_paint(gradient, cx)
    }

    fn resolve_linear_gradient(
        &mut self,
        shape_cmd: Option<(u64, u32)>,
        gradient: &Gradient,
        matrix: SkiaTransform,
        spread: SpreadMode,
        identity_shader: &Option<Shader<'static>>,
        cx: &ColorTransform,
    ) -> Option<Shader<'static>> {
        if *cx == ColorTransform::IDENTITY {
            return identity_shader.clone();
        }
        if let Some((shape_id, cmd_idx)) = shape_cmd {
            let key = (shape_id, cmd_idx, cx_key(cx));
            if let Some(mut hit) = self.tinted_gradients.get(key) {
                if let Some(shader) = hit.shader {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.tinted_grad_cache_hits += 1;
                    }
                    return shader;
                }
                let built = build_linear_gradient_shader(gradient, matrix, spread, cx);
                hit.shader = Some(built.clone());
                self.tinted_gradients.insert(key, hit);
                return built;
            }
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.tinted_grad_cache_misses += 1;
            }
            let built = build_linear_gradient_shader(gradient, matrix, spread, cx);
            let paint = build_gradient_paint(gradient, cx);
            self.tinted_gradients.insert(
                key,
                CachedTintedGradient {
                    paint,
                    shader: Some(built.clone()),
                },
            );
            return built;
        }
        build_linear_gradient_shader(gradient, matrix, spread, cx)
    }

    #[expect(clippy::too_many_arguments)]
    fn resolve_radial_gradient(
        &mut self,
        shape_cmd: Option<(u64, u32)>,
        gradient: &Gradient,
        matrix: SkiaTransform,
        spread: SpreadMode,
        focal: f32,
        identity_shader: &Option<Shader<'static>>,
        cx: &ColorTransform,
    ) -> Option<Shader<'static>> {
        if *cx == ColorTransform::IDENTITY {
            return identity_shader.clone();
        }
        if let Some((shape_id, cmd_idx)) = shape_cmd {
            let key = (shape_id, cmd_idx, cx_key(cx));
            if let Some(mut hit) = self.tinted_gradients.get(key) {
                if let Some(shader) = hit.shader {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.tinted_grad_cache_hits += 1;
                    }
                    return shader;
                }
                let built = build_radial_gradient_shader(gradient, matrix, spread, focal, cx);
                hit.shader = Some(built.clone());
                self.tinted_gradients.insert(key, hit);
                return built;
            }
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.tinted_grad_cache_misses += 1;
            }
            let built = build_radial_gradient_shader(gradient, matrix, spread, focal, cx);
            let paint = build_gradient_paint(gradient, cx);
            self.tinted_gradients.insert(
                key,
                CachedTintedGradient {
                    paint,
                    shader: Some(built.clone()),
                },
            );
            return built;
        }
        build_radial_gradient_shader(gradient, matrix, spread, focal, cx)
    }

    #[expect(clippy::too_many_arguments)]
    fn draw_fill(
        &mut self,
        shape_cmd: Option<(u64, u32)>,
        path: &Path,
        flat: Option<&FlatPoly>,
        fill: &CpuFill,
        rule: SkiaFillRule,
        ts: SkiaTransform,
        cx: &ColorTransform,
    ) {
        if self.is_clearing_mask() {
            return;
        }
        let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), ts);
        if aabb_is_finite(aabb) && ((aabb.2 - aabb.0) < 1e-4 || (aabb.3 - aabb.1) < 1e-4) {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.cmds_culled += 1;
            }
            return;
        }
        if self.is_recording_mask() {
            let tb = self.target_bounds();
            if !aabb_intersects_clip(aabb, tb) {
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.cmds_culled += 1;
                }
                return;
            }
            #[cfg(feature = "profile")]
            let t0 = Instant::now();
            if let Some(top) = self.masks.last_mut() {
                top.mask.fill_path(path, rule, self.anti_alias, ts);
                if aabb_is_finite(aabb) {
                    union_aabb(
                        &mut top.dirty_bounds,
                        (aabb.0 - 2.0, aabb.1 - 2.0, aabb.2 + 2.0, aabb.3 + 2.0),
                    );
                } else {
                    top.dirty_bounds = Some(tb);
                }
            }
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.masks_recorded_cmds += 1;
                p.mask_record_ns += t0.elapsed().as_nanos() as u64;
            }
            return;
        }
        let Some(clip) = self.active_clip_bounds else {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.cmds_culled += 1;
            }
            return;
        };
        if !aabb_intersects_clip(
            (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
            clip,
        ) {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.cmds_culled += 1;
            }
            return;
        }

        let mut paint = Paint {
            anti_alias: self.anti_alias,
            blend_mode: self.blend,
            ..Paint::default()
        };

        match fill {
            CpuFill::Solid(c) => {
                let out = cx * *c;
                if out.a == 0 && self.blend == SkiaBlend::SourceOver {
                    return;
                }
                #[cfg(feature = "profile")]
                let t0 = Instant::now();
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                #[cfg(feature = "profile")]
                let has_mask = mask.is_some();
                if self.anti_alias && self.blend == SkiaBlend::SourceOver && aabb_is_finite(aabb) {
                    if let Some(clipped) = intersect_aabb(
                        (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                        clip,
                    ) {
                        fill_path_solid_aa(
                            path,
                            flat,
                            [out.r, out.g, out.b, out.a],
                            rule,
                            ts,
                            clipped,
                            mask,
                            &mut self.target,
                            self.solid_scratch,
                        );
                    }
                } else {
                    paint.set_color(SkiaColor::from_rgba8(out.r, out.g, out.b, out.a));
                    self.target.fill_path(path, &paint, rule, ts, mask);
                }
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.solid_fills += 1;
                    p.solid_fill_ns += t0.elapsed().as_nanos() as u64;
                    if has_mask {
                        p.masked_draws += 1;
                    }
                }
            }
            CpuFill::LinearGradient {
                gradient,
                matrix,
                spread,
                identity_paint,
                identity_shader,
            } => {
                #[cfg(feature = "profile")]
                let is_identity = *cx == ColorTransform::IDENTITY;
                #[cfg(feature = "profile")]
                let t_build = Instant::now();
                if self.anti_alias && self.blend == SkiaBlend::SourceOver && aabb_is_finite(aabb) {
                    let grad_paint =
                        self.resolve_gradient_paint(shape_cmd, gradient, identity_paint, cx);
                    #[cfg(feature = "profile")]
                    let build_ns = t_build.elapsed().as_nanos() as u64;
                    if let GradientPaint::Uniform(out) = grad_paint {
                        if out.a == 0 {
                            return;
                        }
                        #[cfg(feature = "profile")]
                        let t_fill = Instant::now();
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        let has_mask = mask.is_some();
                        if let Some(clipped) = intersect_aabb(
                            (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                            clip,
                        ) {
                            fill_path_solid_aa(
                                path,
                                flat,
                                [out.r, out.g, out.b, out.a],
                                rule,
                                ts,
                                clipped,
                                mask,
                                &mut self.target,
                                self.solid_scratch,
                            );
                        }
                        #[cfg(feature = "profile")]
                        if let Some(p) = self.profile.as_deref_mut() {
                            if is_identity {
                                p.linear_grad_identity_fills += 1;
                            } else {
                                p.linear_grad_tinted_fills += 1;
                            }
                            p.linear_grad_shader_build_ns += build_ns;
                            p.linear_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                            if has_mask {
                                p.masked_draws += 1;
                            }
                        }
                        return;
                    }
                    if let GradientPaint::Lut(lut) = grad_paint
                        && let Some(inv) = ts.pre_concat(*matrix).invert()
                    {
                        #[cfg(feature = "profile")]
                        let t_fill = Instant::now();
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        let has_mask = mask.is_some();
                        if let Some(clipped) = intersect_aabb(
                            (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                            clip,
                        ) {
                            fill_path_gradient_aa(
                                path,
                                flat,
                                &lut,
                                GradientKind::linear_from_inv(inv, *spread),
                                rule,
                                ts,
                                clipped,
                                mask,
                                &mut self.target,
                                self.solid_scratch,
                            );
                        }
                        #[cfg(feature = "profile")]
                        if let Some(p) = self.profile.as_deref_mut() {
                            if is_identity {
                                p.linear_grad_identity_fills += 1;
                            } else {
                                p.linear_grad_tinted_fills += 1;
                            }
                            p.linear_grad_shader_build_ns += build_ns;
                            p.linear_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                            if has_mask {
                                p.masked_draws += 1;
                            }
                        }
                        return;
                    }
                }
                let shader = self.resolve_linear_gradient(
                    shape_cmd,
                    gradient,
                    *matrix,
                    *spread,
                    identity_shader,
                    cx,
                );
                #[cfg(feature = "profile")]
                let build_ns = t_build.elapsed().as_nanos() as u64;
                if let Some(shader) = shader {
                    if let Shader::SolidColor(sc) = shader
                        && sc.alpha() == 0.0
                        && self.blend == SkiaBlend::SourceOver
                    {
                        return;
                    }
                    #[cfg(feature = "profile")]
                    let t_fill = Instant::now();
                    paint.shader = shader;
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    let has_mask = mask.is_some();
                    self.target.fill_path(path, &paint, rule, ts, mask);
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        if is_identity {
                            p.linear_grad_identity_fills += 1;
                        } else {
                            p.linear_grad_tinted_fills += 1;
                        }
                        p.linear_grad_shader_build_ns += build_ns;
                        p.linear_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                        if has_mask {
                            p.masked_draws += 1;
                        }
                    }
                }
            }
            CpuFill::RadialGradient {
                gradient,
                matrix,
                spread,
                focal,
                identity_paint,
                identity_shader,
            } => {
                #[cfg(feature = "profile")]
                let is_identity = *cx == ColorTransform::IDENTITY;
                #[cfg(feature = "profile")]
                let t_build = Instant::now();
                if self.anti_alias
                    && self.blend == SkiaBlend::SourceOver
                    && *focal == 0.0
                    && aabb_is_finite(aabb)
                {
                    let grad_paint =
                        self.resolve_gradient_paint(shape_cmd, gradient, identity_paint, cx);
                    #[cfg(feature = "profile")]
                    let build_ns = t_build.elapsed().as_nanos() as u64;
                    if let GradientPaint::Uniform(out) = grad_paint {
                        if out.a == 0 {
                            return;
                        }
                        #[cfg(feature = "profile")]
                        let t_fill = Instant::now();
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        let has_mask = mask.is_some();
                        if let Some(clipped) = intersect_aabb(
                            (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                            clip,
                        ) {
                            fill_path_solid_aa(
                                path,
                                flat,
                                [out.r, out.g, out.b, out.a],
                                rule,
                                ts,
                                clipped,
                                mask,
                                &mut self.target,
                                self.solid_scratch,
                            );
                        }
                        #[cfg(feature = "profile")]
                        if let Some(p) = self.profile.as_deref_mut() {
                            if is_identity {
                                p.radial_grad_identity_fills += 1;
                            } else {
                                p.radial_grad_tinted_fills += 1;
                            }
                            p.radial_grad_shader_build_ns += build_ns;
                            p.radial_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                            if has_mask {
                                p.masked_draws += 1;
                            }
                        }
                        return;
                    }
                    if let GradientPaint::Lut(lut) = grad_paint
                        && let Some(inv) = ts.pre_concat(*matrix).invert()
                    {
                        #[cfg(feature = "profile")]
                        let t_fill = Instant::now();
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        let has_mask = mask.is_some();
                        if let Some(clipped) = intersect_aabb(
                            (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                            clip,
                        ) {
                            fill_path_gradient_aa(
                                path,
                                flat,
                                &lut,
                                GradientKind::radial_from_inv(inv, *spread),
                                rule,
                                ts,
                                clipped,
                                mask,
                                &mut self.target,
                                self.solid_scratch,
                            );
                        }
                        #[cfg(feature = "profile")]
                        if let Some(p) = self.profile.as_deref_mut() {
                            if is_identity {
                                p.radial_grad_identity_fills += 1;
                            } else {
                                p.radial_grad_tinted_fills += 1;
                            }
                            p.radial_grad_shader_build_ns += build_ns;
                            p.radial_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                            if has_mask {
                                p.masked_draws += 1;
                            }
                        }
                        return;
                    }
                }
                let shader = self.resolve_radial_gradient(
                    shape_cmd,
                    gradient,
                    *matrix,
                    *spread,
                    *focal,
                    identity_shader,
                    cx,
                );
                #[cfg(feature = "profile")]
                let build_ns = t_build.elapsed().as_nanos() as u64;
                if let Some(shader) = shader {
                    if let Shader::SolidColor(sc) = shader
                        && sc.alpha() == 0.0
                        && self.blend == SkiaBlend::SourceOver
                    {
                        return;
                    }
                    #[cfg(feature = "profile")]
                    let t_fill = Instant::now();
                    paint.shader = shader;
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    let has_mask = mask.is_some();
                    self.target.fill_path(path, &paint, rule, ts, mask);
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        if is_identity {
                            p.radial_grad_identity_fills += 1;
                        } else {
                            p.radial_grad_tinted_fills += 1;
                        }
                        p.radial_grad_shader_build_ns += build_ns;
                        p.radial_grad_fill_ns += t_fill.elapsed().as_nanos() as u64;
                        if has_mask {
                            p.masked_draws += 1;
                        }
                    }
                }
            }
            CpuFill::Bitmap {
                handle,
                matrix,
                smoothed,
                repeating,
            } => {
                #[cfg(feature = "profile")]
                let t0 = Instant::now();
                let bmp = downcast_bitmap(handle);
                let guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
                let spread = if *repeating {
                    SpreadMode::Repeat
                } else {
                    SpreadMode::Pad
                };
                let quality = if *smoothed {
                    FilterQuality::Bilinear
                } else {
                    FilterQuality::Nearest
                };
                #[cfg(feature = "profile")]
                let mut has_mask = false;
                if let Some(alpha) = is_alpha_only_cxform(cx) {
                    if alpha <= 0.0 && self.blend == SkiaBlend::SourceOver {
                        return;
                    }
                    paint.shader = Pattern::new(guard.as_ref(), spread, quality, alpha, *matrix);
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    {
                        has_mask = mask.is_some();
                    }
                    self.target.fill_path(path, &paint, rule, ts, mask);
                } else {
                    let (bw, bh) = (guard.width(), guard.height());
                    let mut scratch = self.take_scratch_buf_raw(guard.data().len());
                    tint_pixmap_into(&guard, cx, &mut scratch);
                    drop(guard);
                    if let Some(pix_ref) = PixmapRef::from_bytes(&scratch, bw, bh) {
                        paint.shader = Pattern::new(pix_ref, spread, quality, 1.0, *matrix);
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        {
                            has_mask = mask.is_some();
                        }
                        self.target.fill_path(path, &paint, rule, ts, mask);
                    }
                    self.return_scratch_buf(scratch);
                }
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.bitmap_fills += 1;
                    p.bitmap_fill_ns += t0.elapsed().as_nanos() as u64;
                    if has_mask {
                        p.masked_draws += 1;
                    }
                }
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn draw_stroke(
        &mut self,
        shape_cmd: Option<(u64, u32)>,
        path: &Path,
        fill: &CpuFill,
        width: f32,
        cap: LineCap,
        join: LineJoin,
        miter_limit: f32,
        ts: SkiaTransform,
        cx: &ColorTransform,
    ) {
        if self.is_clearing_mask() {
            return;
        }
        // Hairline SWF strokes (width == 0) render at ~1 device pixel.
        let eff_width = if width <= 0.0 {
            let sx = (ts.sx * ts.sx + ts.ky * ts.ky).sqrt().max(0.01);
            1.0 / sx
        } else {
            width
        };
        let scale_est = (ts.sx.abs() + ts.kx.abs()).max(ts.ky.abs() + ts.sy.abs());
        let stroke_pad = (eff_width * scale_est * miter_limit.max(1.0) * 0.5 + 2.0).max(3.0);
        let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), ts);
        let padded_aabb = (
            aabb.0 - stroke_pad,
            aabb.1 - stroke_pad,
            aabb.2 + stroke_pad,
            aabb.3 + stroke_pad,
        );

        let stroke = Stroke {
            width: eff_width,
            line_cap: cap,
            line_join: join,
            miter_limit: miter_limit.max(1.0),
            ..Stroke::default()
        };

        if self.is_recording_mask() {
            let tb = self.target_bounds();
            if !aabb_intersects_clip(padded_aabb, tb) {
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.cmds_culled += 1;
                }
                return;
            }
            #[cfg(feature = "profile")]
            let t0 = Instant::now();
            if let Some(stroked) = path.stroke(&stroke, 1.0)
                && let Some(top) = self.masks.last_mut()
            {
                top.mask
                    .fill_path(&stroked, SkiaFillRule::Winding, self.anti_alias, ts);
                if aabb_is_finite(padded_aabb) {
                    union_aabb(&mut top.dirty_bounds, padded_aabb);
                } else {
                    top.dirty_bounds = Some(tb);
                }
            }
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.masks_recorded_cmds += 1;
                p.mask_record_ns += t0.elapsed().as_nanos() as u64;
            }
            return;
        }
        let Some(clip) = self.active_clip_bounds else {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.cmds_culled += 1;
            }
            return;
        };
        if !aabb_intersects_clip(padded_aabb, clip) {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.cmds_culled += 1;
            }
            return;
        }

        let mut paint = Paint {
            anti_alias: self.anti_alias,
            blend_mode: self.blend,
            ..Paint::default()
        };

        #[cfg(feature = "profile")]
        let t0 = Instant::now();
        #[cfg(feature = "profile")]
        let mut drew = false;
        #[cfg(feature = "profile")]
        let mut has_mask = false;

        match fill {
            CpuFill::Solid(c) => {
                let out = cx * *c;
                if out.a == 0 && self.blend == SkiaBlend::SourceOver {
                    return;
                }
                paint.set_color(SkiaColor::from_rgba8(out.r, out.g, out.b, out.a));
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                #[cfg(feature = "profile")]
                {
                    has_mask = mask.is_some();
                    drew = true;
                }
                self.target.stroke_path(path, &paint, &stroke, ts, mask);
            }
            CpuFill::LinearGradient {
                gradient,
                matrix,
                spread,
                identity_shader,
                ..
            } => {
                if let Some(shader) = self.resolve_linear_gradient(
                    shape_cmd,
                    gradient,
                    *matrix,
                    *spread,
                    identity_shader,
                    cx,
                ) {
                    paint.shader = shader;
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    {
                        has_mask = mask.is_some();
                        drew = true;
                    }
                    self.target.stroke_path(path, &paint, &stroke, ts, mask);
                }
            }
            CpuFill::RadialGradient {
                gradient,
                matrix,
                spread,
                focal,
                identity_shader,
                ..
            } => {
                if let Some(shader) = self.resolve_radial_gradient(
                    shape_cmd,
                    gradient,
                    *matrix,
                    *spread,
                    *focal,
                    identity_shader,
                    cx,
                ) {
                    paint.shader = shader;
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    {
                        has_mask = mask.is_some();
                        drew = true;
                    }
                    self.target.stroke_path(path, &paint, &stroke, ts, mask);
                }
            }
            CpuFill::Bitmap {
                handle,
                matrix,
                smoothed,
                repeating,
            } => {
                let bmp = downcast_bitmap(handle);
                let guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
                let spread = if *repeating {
                    SpreadMode::Repeat
                } else {
                    SpreadMode::Pad
                };
                let quality = if *smoothed {
                    FilterQuality::Bilinear
                } else {
                    FilterQuality::Nearest
                };
                if let Some(alpha) = is_alpha_only_cxform(cx) {
                    if alpha <= 0.0 && self.blend == SkiaBlend::SourceOver {
                        return;
                    }
                    paint.shader = Pattern::new(guard.as_ref(), spread, quality, alpha, *matrix);
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    {
                        has_mask = mask.is_some();
                        drew = true;
                    }
                    self.target.stroke_path(path, &paint, &stroke, ts, mask);
                } else {
                    let (bw, bh) = (guard.width(), guard.height());
                    let mut scratch = self.take_scratch_buf_raw(guard.data().len());
                    tint_pixmap_into(&guard, cx, &mut scratch);
                    drop(guard);
                    if let Some(pix_ref) = PixmapRef::from_bytes(&scratch, bw, bh) {
                        paint.shader = Pattern::new(pix_ref, spread, quality, 1.0, *matrix);
                        let mask =
                            effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                        #[cfg(feature = "profile")]
                        {
                            has_mask = mask.is_some();
                            drew = true;
                        }
                        self.target.stroke_path(path, &paint, &stroke, ts, mask);
                    }
                    self.return_scratch_buf(scratch);
                }
            }
        }
        #[cfg(feature = "profile")]
        if drew && let Some(p) = self.profile.as_deref_mut() {
            p.strokes += 1;
            p.stroke_ns += t0.elapsed().as_nanos() as u64;
            if has_mask {
                p.masked_draws += 1;
            }
        }
    }
}

impl CommandHandler for CpuDrawer<'_> {
    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        if self.is_clearing_mask() {
            return;
        }
        let bmp = downcast_bitmap(&bitmap);
        let x0 = region.x_min.min(bmp.width);
        let y0 = region.y_min.min(bmp.height);
        let x1 = region.x_max.min(bmp.width);
        let y1 = region.y_max.min(bmp.height);
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        if rw == 0 || rh == 0 {
            return;
        }
        let mut matrix = transform.matrix;
        pixel_snapping.apply(&mut matrix);
        let ts = self.apply_origin(mat_to_skia(matrix));
        let aabb = transformed_aabb((0.0, 0.0, rw as f32, rh as f32), ts);
        let padded_aabb = (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0);
        if self.is_recording_mask() {
            let tb = self.target_bounds();
            if !aabb_intersects_clip(padded_aabb, tb) {
                return;
            }
            if let Some(rect) = Rect::from_xywh(0.0, 0.0, rw as f32, rh as f32) {
                let path = PathBuilder::from_rect(rect);
                if let Some(top) = self.masks.last_mut() {
                    top.mask.fill_path(&path, SkiaFillRule::Winding, false, ts);
                    if aabb_is_finite(padded_aabb) {
                        union_aabb(&mut top.dirty_bounds, padded_aabb);
                    } else {
                        top.dirty_bounds = Some(tb);
                    }
                }
            }
            return;
        }
        let Some(clip) = self.active_clip_bounds else {
            return;
        };
        if !aabb_intersects_clip(padded_aabb, clip) {
            return;
        }

        #[cfg(feature = "profile")]
        let t0 = Instant::now();
        let guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
        let quality = if smoothing {
            FilterQuality::Bilinear
        } else {
            FilterQuality::Nearest
        };
        let is_full_region = x0 == 0 && y0 == 0 && rw == guard.width() && rh == guard.height();
        if let Some(alpha) = is_alpha_only_cxform(&transform.color_transform) {
            if alpha <= 0.0 && self.blend == SkiaBlend::SourceOver {
                return;
            }
            let paint = PixmapPaint {
                opacity: alpha,
                blend_mode: self.blend,
                quality,
            };
            if is_full_region {
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                #[cfg(feature = "profile")]
                let has_mask = mask.is_some();
                self.target
                    .draw_pixmap(0, 0, guard.as_ref(), &paint, ts, mask);
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.render_bitmaps_identity += 1;
                    p.render_bitmap_ns += t0.elapsed().as_nanos() as u64;
                    if has_mask {
                        p.masked_draws += 1;
                    }
                }
            } else {
                let row_bytes = (rw as usize) * 4;
                let src_stride = (guard.width() as usize) * 4;
                let mut scratch = self.take_scratch_buf_raw(row_bytes * (rh as usize));
                let src_data = guard.data();
                for row in 0..(rh as usize) {
                    let s_off = (y0 as usize + row) * src_stride + (x0 as usize) * 4;
                    let d_off = row * row_bytes;
                    scratch[d_off..d_off + row_bytes]
                        .copy_from_slice(&src_data[s_off..s_off + row_bytes]);
                }
                drop(guard);
                if let Some(pix_ref) = PixmapRef::from_bytes(&scratch, rw, rh) {
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    #[cfg(feature = "profile")]
                    let has_mask = mask.is_some();
                    self.target.draw_pixmap(0, 0, pix_ref, &paint, ts, mask);
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.render_bitmaps_identity += 1;
                        p.render_bitmap_ns += t0.elapsed().as_nanos() as u64;
                        if has_mask {
                            p.masked_draws += 1;
                        }
                    }
                }
                self.return_scratch_buf(scratch);
            }
        } else {
            let row_bytes = (rw as usize) * 4;
            let mut scratch = self.take_scratch_buf_raw(row_bytes * (rh as usize));
            if is_full_region {
                tint_pixmap_into(&guard, &transform.color_transform, &mut scratch);
            } else {
                let src_stride = (guard.width() as usize) * 4;
                let src_data = guard.data();
                for row in 0..(rh as usize) {
                    let s_off = (y0 as usize + row) * src_stride + (x0 as usize) * 4;
                    let d_off = row * row_bytes;
                    tint_rgba_slice_into(
                        &src_data[s_off..s_off + row_bytes],
                        &transform.color_transform,
                        &mut scratch[d_off..d_off + row_bytes],
                    );
                }
            }
            drop(guard);
            if let Some(pix_ref) = PixmapRef::from_bytes(&scratch, rw, rh) {
                let paint = PixmapPaint {
                    opacity: 1.0,
                    blend_mode: self.blend,
                    quality,
                };
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                #[cfg(feature = "profile")]
                let has_mask = mask.is_some();
                self.target.draw_pixmap(0, 0, pix_ref, &paint, ts, mask);
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.render_bitmaps_tinted += 1;
                    p.render_bitmap_ns += t0.elapsed().as_nanos() as u64;
                    if has_mask {
                        p.masked_draws += 1;
                    }
                }
            }
            self.return_scratch_buf(scratch);
        }
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, transform: Transform) {
        let (w, h) = {
            let bmp = downcast_bitmap(&bitmap);
            (bmp.width, bmp.height)
        };
        self.render_bitmap(
            bitmap,
            transform,
            true,
            PixelSnapping::Never,
            PixelRegion::for_whole_size(w, h),
        );
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        if self.is_clearing_mask() {
            return;
        }
        let data = downcast_shape(&shape);
        let Some(shape_ltrb) = data.bounds else {
            return;
        };
        let ts = self.apply_origin(mat_to_skia(transform.matrix));
        let recording = self.is_recording_mask();
        let clip = if recording {
            Some(self.target_bounds())
        } else {
            self.active_clip_bounds
        };
        let Some(clip) = clip else {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.shapes_culled += 1;
            }
            return;
        };
        let aabb = transformed_aabb(shape_ltrb, ts);
        let pad = if data.has_hairline { 4.0 } else { 1.0 };
        if !aabb_intersects_clip(
            (aabb.0 - pad, aabb.1 - pad, aabb.2 + pad, aabb.3 + pad),
            clip,
        ) {
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.shapes_culled += 1;
            }
            return;
        }
        #[cfg(feature = "profile")]
        if !recording && let Some(p) = self.profile.as_deref_mut() {
            p.shapes_drawn += 1;
        }

        let shape_id = data.id;
        // Touching translucent fills inside a single DefineShape (e.g. Flash "Soften Fill Edges"
        // concentric rings) suffer analytic AA conflation seams when composited sequentially with
        // SourceOver. Render such shapes at 2x2 non-AA into a tight scratch buffer and box-resolve
        // (equivalent to 4x MSAA) so shared edges cover disjoint subpixels with zero seam dips.
        let needs_supersample = !recording
            && self.anti_alias
            && self.blend != SkiaBlend::DestinationIn
            && (data.has_multi_translucent_fills
                || (data.has_multi_fills && transform.color_transform.a_multiply.to_f32() < 1.0));
        if needs_supersample
            && aabb_is_finite(aabb)
            && let Some(inter) = intersect_aabb(
                (aabb.0 - pad, aabb.1 - pad, aabb.2 + pad, aabb.3 + pad),
                clip,
            )
        {
            let tw = self.target.width();
            let th = self.target.height();
            let x0 = (inter.0.floor().max(0.0) as u32).min(tw);
            let y0 = (inter.1.floor().max(0.0) as u32).min(th);
            let x1 = (inter.2.ceil().max(0.0) as u32).min(tw);
            let y1 = (inter.3.ceil().max(0.0) as u32).min(th);
            let rw = x1.saturating_sub(x0);
            let rh = y1.saturating_sub(y0);
            if rw > 0 && rh > 0 && u64::from(rw) * u64::from(rh) <= 512 * 512 {
                let (hi_w, hi_h) = (rw * 2, rh * 2);
                let hi_bytes = (hi_w as usize) * (hi_h as usize) * 4;
                let lo_bytes = (rw as usize) * (rh as usize) * 4;
                let mut hi_buf = self.take_scratch_buf(hi_bytes);
                let ts_2x = SkiaTransform {
                    sx: ts.sx * 2.0,
                    ky: ts.ky * 2.0,
                    kx: ts.kx * 2.0,
                    sy: ts.sy * 2.0,
                    tx: (ts.tx - x0 as f32) * 2.0,
                    ty: (ts.ty - y0 as f32) * 2.0,
                };
                let hairline_local = if data.has_hairline {
                    let sx = (ts.sx * ts.sx + ts.ky * ts.ky).sqrt().max(0.01);
                    1.0 / sx
                } else {
                    0.0
                };
                if let Some(hi_pix) = PixmapMut::from_bytes(&mut hi_buf, hi_w, hi_h) {
                    let mut sub = CpuDrawer::new(
                        hi_pix,
                        (0.0, 0.0),
                        false,
                        self.scratch_buf_pool,
                        self.mask_pool,
                        self.tinted_gradients,
                        self.solid_scratch,
                        #[cfg(feature = "profile")]
                        self.profile.as_deref_mut(),
                    );
                    for (idx, cmd) in data.cmds.iter().enumerate() {
                        let key = Some((shape_id, idx as u32));
                        match cmd {
                            CpuDrawCmd::Fill {
                                path,
                                fill,
                                rule,
                                flat,
                            } => {
                                sub.draw_fill(
                                    key,
                                    path,
                                    flat.as_ref(),
                                    fill,
                                    *rule,
                                    ts_2x,
                                    &transform.color_transform,
                                );
                            }
                            CpuDrawCmd::Stroke {
                                path,
                                fill,
                                width,
                                cap,
                                join,
                                miter_limit,
                            } => {
                                let eff_w = if *width <= 0.0 {
                                    hairline_local
                                } else {
                                    *width
                                };
                                sub.draw_stroke(
                                    key,
                                    path,
                                    fill,
                                    eff_w,
                                    *cap,
                                    *join,
                                    *miter_limit,
                                    ts_2x,
                                    &transform.color_transform,
                                );
                            }
                        }
                    }
                }
                let mut lo_buf = self.take_scratch_buf_raw(lo_bytes);
                downsample_2x2_premul(&hi_buf, &mut lo_buf, rw as usize, rh as usize);
                if let Some(lo_pix) = PixmapRef::from_bytes(&lo_buf, rw, rh) {
                    let paint = PixmapPaint {
                        opacity: 1.0,
                        blend_mode: self.blend,
                        quality: FilterQuality::Nearest,
                    };
                    let mask =
                        effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                    self.target.draw_pixmap(
                        x0 as i32,
                        y0 as i32,
                        lo_pix,
                        &paint,
                        SkiaTransform::identity(),
                        mask,
                    );
                }
                self.return_scratch_buf(lo_buf);
                self.return_scratch_buf(hi_buf);
                return;
            }
        }

        for (idx, cmd) in data.cmds.iter().enumerate() {
            let key = Some((shape_id, idx as u32));
            match cmd {
                CpuDrawCmd::Fill {
                    path,
                    fill,
                    rule,
                    flat,
                } => {
                    self.draw_fill(
                        key,
                        path,
                        flat.as_ref(),
                        fill,
                        *rule,
                        ts,
                        &transform.color_transform,
                    );
                }
                CpuDrawCmd::Stroke {
                    path,
                    fill,
                    width,
                    cap,
                    join,
                    miter_limit,
                } => {
                    self.draw_stroke(
                        key,
                        path,
                        fill,
                        *width,
                        *cap,
                        *join,
                        *miter_limit,
                        ts,
                        &transform.color_transform,
                    );
                }
            }
        }
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        if self.is_clearing_mask() {
            return;
        }
        #[cfg(feature = "profile")]
        let t0 = Instant::now();
        let (w, h) = (self.target.width(), self.target.height());

        // Compute tight screen-space bounding box of (maskee ∩ mask ∩ active_clip).
        let (bx, by, bw, bh) = if self.blend == SkiaBlend::DestinationIn {
            (0u32, 0u32, w, h)
        } else {
            let Some(clip) = self.active_clip_bounds else {
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.alpha_masks_culled += 1;
                }
                return;
            };
            let mut m_bounds = None;
            let mut e_bounds = None;
            let est_ok =
                accumulate_commands_bounds(&mask_commands.commands, self.origin, &mut m_bounds)
                    .is_ok()
                    && accumulate_commands_bounds(
                        &maskee_commands.commands,
                        self.origin,
                        &mut e_bounds,
                    )
                    .is_ok();
            if est_ok {
                let Some(inter) = m_bounds
                    .and_then(|mb| e_bounds.and_then(|eb| intersect_aabb(mb, eb)))
                    .and_then(|b| intersect_aabb(b, clip))
                else {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.alpha_masks_culled += 1;
                    }
                    return;
                };
                let x0 = (inter.0.floor().max(0.0) as u32).min(w);
                let y0 = (inter.1.floor().max(0.0) as u32).min(h);
                let x1 = (inter.2.ceil().max(0.0) as u32).min(w);
                let y1 = (inter.3.ceil().max(0.0) as u32).min(h);
                let rw = x1.saturating_sub(x0);
                let rh = y1.saturating_sub(y0);
                if rw == 0 || rh == 0 {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.alpha_masks_culled += 1;
                    }
                    return;
                }
                (x0, y0, rw, rh)
            } else {
                (0u32, 0u32, w, h)
            }
        };

        let byte_len = (bw as usize) * (bh as usize) * 4;
        let mut maskee_buf = self.take_scratch_buf(byte_len);
        let mut mask_buf = self.take_scratch_buf(byte_len);
        let sub_origin = (self.origin.0 + bx as f32, self.origin.1 + by as f32);

        if let Some(sub_pix) = PixmapMut::from_bytes(&mut maskee_buf, bw, bh) {
            let mut d = CpuDrawer::new(
                sub_pix,
                sub_origin,
                self.anti_alias,
                self.scratch_buf_pool,
                self.mask_pool,
                self.tinted_gradients,
                self.solid_scratch,
                #[cfg(feature = "profile")]
                self.profile.as_deref_mut(),
            );
            maskee_commands.execute(&mut d);
        }
        if let Some(sub_pix) = PixmapMut::from_bytes(&mut mask_buf, bw, bh) {
            let mut d = CpuDrawer::new(
                sub_pix,
                sub_origin,
                self.anti_alias,
                self.scratch_buf_pool,
                self.mask_pool,
                self.tinted_gradients,
                self.solid_scratch,
                #[cfg(feature = "profile")]
                self.profile.as_deref_mut(),
            );
            mask_commands.execute(&mut d);
        }

        // Only modulate and composite rows where the mask has non-zero alpha.
        if let Some((y0, y1)) = non_empty_row_range_bytes(&mask_buf, bw as usize, bh as usize) {
            let row_bytes = (bw as usize) * 4;
            let start = y0 * row_bytes;
            let end = (y1 + 1) * row_bytes;
            for (dst, m) in maskee_buf[start..end]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(mask_buf[start..end].as_chunks::<4>().0.iter())
            {
                let ma = m[3];
                if ma == 0 {
                    *dst = [0, 0, 0, 0];
                } else if ma != 255 && dst[3] != 0 {
                    let ma32 = u32::from(ma);
                    dst[0] = (((u32::from(dst[0]) * ma32 + 128) * 257) >> 16) as u8;
                    dst[1] = (((u32::from(dst[1]) * ma32 + 128) * 257) >> 16) as u8;
                    dst[2] = (((u32::from(dst[2]) * ma32 + 128) * 257) >> 16) as u8;
                    dst[3] = (((u32::from(dst[3]) * ma32 + 128) * 257) >> 16) as u8;
                }
            }
            if let Some(band) =
                PixmapRef::from_bytes(&maskee_buf[start..end], bw, (y1 - y0 + 1) as u32)
            {
                let paint = PixmapPaint {
                    opacity: 1.0,
                    blend_mode: self.blend,
                    quality: FilterQuality::Nearest,
                };
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                self.target.draw_pixmap(
                    bx as i32,
                    (by as usize + y0) as i32,
                    band,
                    &paint,
                    SkiaTransform::identity(),
                    mask,
                );
            }
        }
        self.return_scratch_buf(maskee_buf);
        self.return_scratch_buf(mask_buf);
        #[cfg(feature = "profile")]
        if let Some(p) = self.profile.as_deref_mut() {
            p.alpha_masks += 1;
            p.alpha_mask_pixels += u64::from(bw) * u64::from(bh);
            p.alpha_mask_ns += t0.elapsed().as_nanos() as u64;
        }
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        if self.is_clearing_mask() {
            return;
        }
        let Some(rect) = Rect::from_xywh(0.0, 0.0, 1.0, 1.0) else {
            return;
        };
        let path = PathBuilder::from_rect(rect);
        let ts = self.apply_origin(mat_to_skia(matrix));
        self.draw_fill(
            None,
            &path,
            None,
            &CpuFill::Solid(color),
            SkiaFillRule::Winding,
            ts,
            &ColorTransform::IDENTITY,
        );
    }

    fn draw_line(&mut self, color: Color, matrix: Matrix) {
        if self.is_clearing_mask() {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(0.0, 0.0);
        pb.line_to(1.0, 0.0);
        let Some(path) = pb.finish() else {
            return;
        };
        let ts = self.apply_origin(mat_to_skia(matrix));
        self.draw_stroke(
            None,
            &path,
            &CpuFill::Solid(color),
            0.0,
            LineCap::Butt,
            LineJoin::Miter,
            3.0,
            ts,
            &ColorTransform::IDENTITY,
        );
    }

    fn draw_line_rect(&mut self, color: Color, matrix: Matrix) {
        if self.is_clearing_mask() {
            return;
        }
        let Some(rect) = Rect::from_xywh(0.0, 0.0, 1.0, 1.0) else {
            return;
        };
        let path = PathBuilder::from_rect(rect);
        let ts = self.apply_origin(mat_to_skia(matrix));
        self.draw_stroke(
            None,
            &path,
            &CpuFill::Solid(color),
            0.0,
            LineCap::Butt,
            LineJoin::Miter,
            3.0,
            ts,
            &ColorTransform::IDENTITY,
        );
    }

    fn push_mask(&mut self) {
        let (w, h) = (self.target.width(), self.target.height());
        if let Some(mask) = self.take_mask(w, h) {
            self.masks.push(MaskEntry {
                phase: MaskPhase::Recording,
                mask,
                is_full_canvas: false,
                is_empty: false,
                dirty_bounds: None,
            });
            #[cfg(feature = "profile")]
            if let Some(p) = self.profile.as_deref_mut() {
                p.masks_pushed += 1;
            }
        }
    }

    fn activate_mask(&mut self) {
        #[cfg(feature = "profile")]
        let t0 = Instant::now();
        let tb = self.target_bounds();
        #[cfg(feature = "profile")]
        let mut became_full = false;
        if let Some(top) = self.masks.last_mut() {
            top.phase = MaskPhase::Active;
            top.dirty_bounds = top.dirty_bounds.and_then(|db| intersect_aabb(db, tb));
            if let Some(db) = top.dirty_bounds {
                top.is_empty = false;
                // Only scan the full mask buffer if its recorded dirty bounds cover the whole target.
                let covers_target = db.0 <= 0.0 && db.1 <= 0.0 && db.2 >= tb.2 && db.3 >= tb.3;
                top.is_full_canvas = covers_target && is_all_opaque_mask(&top.mask);
                #[cfg(feature = "profile")]
                {
                    became_full = top.is_full_canvas;
                }
            } else {
                top.is_empty = true;
                top.is_full_canvas = false;
            }
        }
        self.rebuild_active_mask();
        #[cfg(feature = "profile")]
        if let Some(p) = self.profile.as_deref_mut() {
            if became_full {
                p.masks_full_canvas += 1;
            }
            p.mask_activate_ns += t0.elapsed().as_nanos() as u64;
        }
    }

    fn deactivate_mask(&mut self) {
        if let Some(top) = self.masks.last_mut() {
            top.phase = MaskPhase::Clearing;
            top.is_full_canvas = false;
        }
        self.rebuild_active_mask();
    }

    fn pop_mask(&mut self) {
        if let Some(entry) = self.masks.pop() {
            self.return_mask(entry.mask);
        }
        self.rebuild_active_mask();
    }

    fn blend(&mut self, commands: CommandList, blend_mode: RenderBlendMode) {
        if self.is_clearing_mask() {
            return;
        }
        #[cfg(feature = "profile")]
        let t0 = Instant::now();
        let (w, h) = (self.target.width(), self.target.height());
        let skia_blend = map_blend(&blend_mode);

        // `DestinationIn` (`BlendMode::Alpha`) zeroes destination pixels outside the drawn layer,
        // so it must keep full target bounds. All other blend modes leave destination untouched
        // where layer alpha == 0, so we render into a tight screen-space bounding box.
        let (bx, by, bw, bh) = if skia_blend == SkiaBlend::DestinationIn {
            (0u32, 0u32, w, h)
        } else {
            let Some(clip) = self.active_clip_bounds else {
                #[cfg(feature = "profile")]
                if let Some(p) = self.profile.as_deref_mut() {
                    p.blends_culled += 1;
                }
                return;
            };
            let mut layer_bounds = None;
            if accumulate_commands_bounds(&commands.commands, self.origin, &mut layer_bounds)
                .is_ok()
            {
                let Some(inter) = layer_bounds.and_then(|lb| intersect_aabb(lb, clip)) else {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.blends_culled += 1;
                    }
                    return;
                };
                let x0 = (inter.0.floor().max(0.0) as u32).min(w);
                let y0 = (inter.1.floor().max(0.0) as u32).min(h);
                let x1 = (inter.2.ceil().max(0.0) as u32).min(w);
                let y1 = (inter.3.ceil().max(0.0) as u32).min(h);
                let rw = x1.saturating_sub(x0);
                let rh = y1.saturating_sub(y0);
                if rw == 0 || rh == 0 {
                    #[cfg(feature = "profile")]
                    if let Some(p) = self.profile.as_deref_mut() {
                        p.blends_culled += 1;
                    }
                    return;
                }
                (x0, y0, rw, rh)
            } else {
                (0u32, 0u32, w, h)
            }
        };

        let byte_len = (bw as usize) * (bh as usize) * 4;
        let mut layer_buf = self.take_scratch_buf(byte_len);
        let sub_origin = (self.origin.0 + bx as f32, self.origin.1 + by as f32);
        if let Some(sub_pix) = PixmapMut::from_bytes(&mut layer_buf, bw, bh) {
            let mut d = CpuDrawer::new(
                sub_pix,
                sub_origin,
                self.anti_alias,
                self.scratch_buf_pool,
                self.mask_pool,
                self.tinted_gradients,
                self.solid_scratch,
                #[cfg(feature = "profile")]
                self.profile.as_deref_mut(),
            );
            commands.execute(&mut d);
        }

        if skia_blend == SkiaBlend::DestinationIn {
            if let Some(band) = PixmapRef::from_bytes(&layer_buf, bw, bh) {
                let paint = PixmapPaint {
                    opacity: 1.0,
                    blend_mode: skia_blend,
                    quality: FilterQuality::Nearest,
                };
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                self.target.draw_pixmap(
                    bx as i32,
                    by as i32,
                    band,
                    &paint,
                    SkiaTransform::identity(),
                    mask,
                );
            }
        } else if let Some((y0, y1)) =
            non_empty_row_range_bytes(&layer_buf, bw as usize, bh as usize)
        {
            let row_bytes = (bw as usize) * 4;
            let start = y0 * row_bytes;
            let end = (y1 + 1) * row_bytes;
            if let Some(band) =
                PixmapRef::from_bytes(&layer_buf[start..end], bw, (y1 - y0 + 1) as u32)
            {
                let paint = PixmapPaint {
                    opacity: 1.0,
                    blend_mode: skia_blend,
                    quality: FilterQuality::Nearest,
                };
                let mask = effective_mask(self.active_mask_mode, &self.masks, &self.combined_mask);
                self.target.draw_pixmap(
                    bx as i32,
                    (by as usize + y0) as i32,
                    band,
                    &paint,
                    SkiaTransform::identity(),
                    mask,
                );
            }
        }
        self.return_scratch_buf(layer_buf);
        #[cfg(feature = "profile")]
        if let Some(p) = self.profile.as_deref_mut() {
            p.blends += 1;
            p.blend_pixels += u64::from(bw) * u64::from(bh);
            p.blend_ns += t0.elapsed().as_nanos() as u64;
        }
    }
}

/// Pure-CPU 2D Ruffle [`RenderBackend`] powered by `tiny-skia`.
pub struct Cpu2dRenderBackend {
    viewport: ViewportDimensions,
    pixmap: Pixmap,
    scratch_buf_pool: Vec<Vec<u8>>,
    mask_pool: Vec<Mask>,
    tinted_gradients: TintedGradientCache,
    solid_scratch: SolidRasterScratch,
    quality: StageQuality,
    shape_cache: Option<CpuShapeCache>,
    #[cfg(feature = "profile")]
    last_profile: Cpu2dFrameProfile,
}

impl Cpu2dRenderBackend {
    pub fn new(width: u32, height: u32, scale_factor: f64) -> Self {
        Self::new_inner(width, height, scale_factor, None)
    }

    /// Creates a backend sharing a bounded [`CpuShapeCache`] across players/threads.
    pub fn new_with_shape_cache(
        width: u32,
        height: u32,
        scale_factor: f64,
        shape_cache: CpuShapeCache,
    ) -> Self {
        Self::new_inner(width, height, scale_factor, Some(shape_cache))
    }

    fn new_inner(
        width: u32,
        height: u32,
        scale_factor: f64,
        shape_cache: Option<CpuShapeCache>,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            viewport: ViewportDimensions {
                width: w,
                height: h,
                scale_factor,
            },
            pixmap: Pixmap::new(w, h).expect("create tiny-skia Pixmap"),
            scratch_buf_pool: Vec::new(),
            mask_pool: Vec::new(),
            tinted_gradients: TintedGradientCache::new(512),
            solid_scratch: SolidRasterScratch::default(),
            quality: StageQuality::High,
            shape_cache,
            #[cfg(feature = "profile")]
            last_profile: Cpu2dFrameProfile::default(),
        }
    }

    /// Returns the dev-only per-frame profile captured during the last `submit_frame()`.
    #[cfg(feature = "profile")]
    pub fn last_frame_profile(&self) -> &Cpu2dFrameProfile {
        &self.last_profile
    }

    /// Attaches or detaches a shared [`CpuShapeCache`] on an existing backend.
    pub fn set_shape_cache(&mut self, shape_cache: Option<CpuShapeCache>) {
        self.shape_cache = shape_cache;
    }

    /// Drops cached scratch mask/blend buffers and tinted gradient shaders to free RAM between jobs.
    pub fn trim_pools(&mut self) {
        self.scratch_buf_pool.clear();
        self.mask_pool.clear();
        self.tinted_gradients.clear();
        self.solid_scratch.clear();
    }

    /// Returns a zero-copy slice of the premultiplied top-down RGBA8 framebuffer.
    pub fn premultiplied_rgba(&self) -> &[u8] {
        self.pixmap.data()
    }

    /// Writes straight (unpremultiplied) top-down RGBA8 bytes directly into a caller-provided
    /// slice (e.g. reusable buffer or shared memory), performing zero allocations.
    /// Returns `None` if `dst.len() < width * height * 4`.
    pub fn capture_rgba_into_slice(&self, dst: &mut [u8]) -> Option<(u32, u32)> {
        let src = self.pixmap.data();
        if dst.len() < src.len() {
            return None;
        }
        unpremultiply_rgba_into(src, &mut dst[..src.len()]);
        Some((self.pixmap.width(), self.pixmap.height()))
    }

    /// Writes straight (unpremultiplied) **bottom-up** RGBA8 bytes directly into a caller-provided
    /// slice (e.g. SHM/mmap buffer) in a single pass with zero heap allocations.
    /// Returns `None` if `dst.len() < width * height * 4`.
    pub fn capture_rgba_bottom_up_into(&self, dst: &mut [u8]) -> Option<(u32, u32)> {
        let w = self.pixmap.width();
        let h = self.pixmap.height();
        let row_bytes = (w as usize) * 4;
        let total = row_bytes * (h as usize);
        if dst.len() < total {
            return None;
        }
        let src = self.pixmap.data();
        let rows = h as usize;
        for y in 0..rows {
            let src_start = y * row_bytes;
            let dst_start = (rows - 1 - y) * row_bytes;
            unpremultiply_rgba_into(
                &src[src_start..src_start + row_bytes],
                &mut dst[dst_start..dst_start + row_bytes],
            );
        }
        Some((w, h))
    }

    /// Scans the premultiplied framebuffer in-place for the tight non-empty alpha bounding box,
    /// then unpremultiplies **only** that tight crop directly bottom-up into `dst` with zero
    /// heap allocations. If the entire frame is transparent, writes the full `(w, h)` frame.
    /// Returns `None` if `dst.len() < trim_w * trim_h * 4`.
    pub fn capture_rgba_trimmed_bottom_up_into(&self, dst: &mut [u8]) -> Option<(u32, u32)> {
        let w = self.pixmap.width() as usize;
        let h = self.pixmap.height() as usize;
        let row_bytes = w * 4;
        let src = self.pixmap.data();

        let Some((min_y, max_y)) = non_empty_row_range(&self.pixmap) else {
            // Fully transparent frame -> fall back to full (w, h) zero-filled frame.
            let total = row_bytes * h;
            if dst.len() < total {
                return None;
            }
            dst[..total].fill(0);
            return Some((w as u32, h as u32));
        };

        let mut min_x = w;
        let mut max_x = 0usize;
        for y in min_y..=max_y {
            let row = &src[y * row_bytes..(y + 1) * row_bytes];
            let pixels = row.as_chunks::<4>().0;
            let mut x = 0usize;
            while x < min_x {
                if pixels[x][3] != 0 {
                    min_x = x;
                    break;
                }
                x += 1;
            }
            let mut rx = w;
            while rx > max_x + 1 {
                rx -= 1;
                if pixels[rx][3] != 0 {
                    max_x = rx;
                    break;
                }
            }
            if min_x == 0 && max_x == w - 1 {
                break;
            }
        }

        let trim_w = max_x - min_x + 1;
        let trim_h = max_y - min_y + 1;
        let trim_row_bytes = trim_w * 4;
        let total = trim_row_bytes * trim_h;
        if dst.len() < total {
            return None;
        }

        let x_byte_off = min_x * 4;
        for i in 0..trim_h {
            let src_y = min_y + i;
            let dst_y = trim_h - 1 - i;
            let s_off = src_y * row_bytes + x_byte_off;
            let d_off = dst_y * trim_row_bytes;
            unpremultiply_rgba_into(
                &src[s_off..s_off + trim_row_bytes],
                &mut dst[d_off..d_off + trim_row_bytes],
            );
        }
        Some((trim_w as u32, trim_h as u32))
    }

    /// Writes straight (unpremultiplied) top-down RGBA8 bytes into `dst`,
    /// reusing its allocation across frames.
    pub fn capture_rgba_into(&self, dst: &mut Vec<u8>) -> (u32, u32) {
        let src = self.pixmap.data();
        dst.resize(src.len(), 0);
        unpremultiply_rgba_into(src, dst);
        (self.pixmap.width(), self.pixmap.height())
    }

    /// Returns straight (unpremultiplied) top-down RGBA8 bytes matching `WgpuRenderBackend::capture_frame()`.
    pub fn capture_rgba(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.capture_rgba_into(&mut out);
        out
    }

    fn register_shape_inner(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        movie_key: Option<(u64, u16)>,
    ) -> ShapeHandle {
        let content_key = self
            .shape_cache
            .as_ref()
            .and_then(|_| hash_distilled_shape(&shape));
        if let (Some(cache), Some(key)) = (&self.shape_cache, content_key)
            && let Some(hit) = cache.get(key)
        {
            if let Some(mk) = movie_key {
                cache.insert_fast(mk, Arc::clone(&hit));
            }
            return ShapeHandle(hit);
        }

        let mut cmds = Vec::with_capacity(shape.paths.len());
        let mut bounds: Option<(f32, f32, f32, f32)> = None;
        let mut has_hairline = false;
        for path in shape.paths {
            match path {
                DrawPath::Fill {
                    style,
                    commands,
                    winding_rule,
                } => {
                    if let (Some(sk_path), Some(fill)) = (
                        build_path(&commands, true),
                        convert_fill(&style, bitmap_source, self),
                    ) {
                        union_aabb(&mut bounds, rect_to_ltrb(sk_path.bounds()));
                        let rule = match winding_rule {
                            RuffleFillRule::EvenOdd => SkiaFillRule::EvenOdd,
                            RuffleFillRule::NonZero => SkiaFillRule::Winding,
                        };
                        let flat = matches!(
                            fill,
                            CpuFill::Solid(_)
                                | CpuFill::LinearGradient { .. }
                                | CpuFill::RadialGradient { focal: 0.0, .. }
                        )
                        .then(|| FlatPoly::from_path(&sk_path))
                        .flatten();
                        cmds.push(CpuDrawCmd::Fill {
                            path: sk_path,
                            fill,
                            rule,
                            flat,
                        });
                    }
                }
                DrawPath::Stroke {
                    style,
                    is_closed,
                    commands,
                } => {
                    if let (Some(sk_path), Some(fill)) = (
                        build_path(&commands, is_closed),
                        convert_fill(style.fill_style(), bitmap_source, self),
                    ) {
                        let width = style.width().to_pixels() as f32;
                        let cap = match style.start_cap() {
                            LineCapStyle::Round => LineCap::Round,
                            LineCapStyle::Square => LineCap::Square,
                            LineCapStyle::None => LineCap::Butt,
                        };
                        let (join, miter_limit) = match style.join_style() {
                            LineJoinStyle::Round => (LineJoin::Round, 3.0),
                            LineJoinStyle::Bevel => (LineJoin::Bevel, 3.0),
                            LineJoinStyle::Miter(m) => (LineJoin::Miter, m.to_f32()),
                        };
                        // Pre-expand non-hairline strokes once at shape registration time so
                        // CpuShapeCache caches the stroked polygon and frame rendering skips
                        // CPU PathStroker expansion entirely. Keep hairline (width <= 0) dynamic.
                        if width > 0.0 {
                            let stroke = Stroke {
                                width,
                                line_cap: cap,
                                line_join: join,
                                miter_limit: miter_limit.max(1.0),
                                ..Stroke::default()
                            };
                            if let Some(stroked) = sk_path.stroke(&stroke, 2.0) {
                                union_aabb(&mut bounds, rect_to_ltrb(stroked.bounds()));
                                let flat = matches!(
                                    fill,
                                    CpuFill::Solid(_)
                                        | CpuFill::LinearGradient { .. }
                                        | CpuFill::RadialGradient { focal: 0.0, .. }
                                )
                                .then(|| FlatPoly::from_path(&stroked))
                                .flatten();
                                cmds.push(CpuDrawCmd::Fill {
                                    path: stroked,
                                    fill,
                                    rule: SkiaFillRule::Winding,
                                    flat,
                                });
                            } else {
                                let pb = rect_to_ltrb(sk_path.bounds());
                                let pad = width * miter_limit.max(1.0) * 0.5 + 1.0;
                                union_aabb(
                                    &mut bounds,
                                    (pb.0 - pad, pb.1 - pad, pb.2 + pad, pb.3 + pad),
                                );
                                cmds.push(CpuDrawCmd::Stroke {
                                    path: sk_path,
                                    fill,
                                    width,
                                    cap,
                                    join,
                                    miter_limit,
                                });
                            }
                        } else {
                            has_hairline = true;
                            union_aabb(&mut bounds, rect_to_ltrb(sk_path.bounds()));
                            cmds.push(CpuDrawCmd::Stroke {
                                path: sk_path,
                                fill,
                                width,
                                cap,
                                join,
                                miter_limit,
                            });
                        }
                    }
                }
            }
        }
        let mut fill_count = 0usize;
        let mut translucent_fill_count = 0usize;
        for cmd in &cmds {
            if let CpuDrawCmd::Fill { fill, .. } = cmd {
                fill_count += 1;
                if fill_has_partial_alpha(fill) {
                    translucent_fill_count += 1;
                }
            }
        }
        let compiled = Arc::new(CpuShape {
            id: NEXT_SHAPE_ID.fetch_add(1, Ordering::Relaxed),
            cmds,
            bounds,
            has_hairline,
            has_multi_fills: fill_count >= 2,
            has_multi_translucent_fills: translucent_fill_count >= 2,
        });
        if let (Some(cache), Some(key)) = (&self.shape_cache, content_key) {
            cache.insert(key, Arc::clone(&compiled));
            if let Some(mk) = movie_key {
                cache.insert_fast(mk, Arc::clone(&compiled));
            }
        }
        ShapeHandle(compiled)
    }
}

impl RenderBackend for Cpu2dRenderBackend {
    fn viewport_dimensions(&self) -> ViewportDimensions {
        self.viewport
    }

    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        let w = dimensions.width.max(1);
        let h = dimensions.height.max(1);
        if w != self.pixmap.width() || h != self.pixmap.height() {
            self.pixmap = Pixmap::new(w, h).expect("resize tiny-skia Pixmap");
            self.scratch_buf_pool.clear();
            self.mask_pool.clear();
        }
        self.viewport = ViewportDimensions {
            width: w,
            height: h,
            scale_factor: dimensions.scale_factor,
        };
    }

    fn lookup_cached_shape(&mut self, cache_key: (u64, u16), _scale: f32) -> Option<ShapeHandle> {
        self.shape_cache
            .as_ref()
            .and_then(|cache| cache.get_fast(cache_key))
            .map(|shape| ShapeHandle(shape))
    }

    fn register_shape_cached(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        _scale: f32,
        movie_key: (u64, u16),
    ) -> ShapeHandle {
        self.register_shape_inner(shape, bitmap_source, Some(movie_key))
    }

    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        self.register_shape_inner(shape, bitmap_source, None)
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        let bmp = downcast_bitmap(&handle);
        let mut guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
        let aa = !matches!(quality, StageQuality::Low);
        let mut drawer = CpuDrawer::new(
            guard.as_mut(),
            (0.0, 0.0),
            aa,
            &mut self.scratch_buf_pool,
            &mut self.mask_pool,
            &mut self.tinted_gradients,
            &mut self.solid_scratch,
            #[cfg(feature = "profile")]
            None,
        );
        commands.execute(&mut drawer);
        drop(drawer);
        let sync = snapshot_pixmap_region(&guard, bounds);
        drop(guard);
        Some(Box::new(sync))
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn is_filter_supported(&self, filter: &Filter) -> bool {
        filters::is_filter_supported(filter)
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        source_point: (u32, u32),
        source_size: (u32, u32),
        destination: BitmapHandle,
        dest_point: (i32, i32),
        filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        if source_size.0 == 0 || source_size.1 == 0 {
            return None;
        }
        // Snapshot the source pixels before locking `destination` so in-place filtering
        // (`source == destination`) never deadlocks on the same `CpuBitmap` mutex.
        let (src_data, src_w, src_h) = {
            let src_bmp = downcast_bitmap(&source);
            let guard = src_bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
            (guard.data().to_vec(), guard.width(), guard.height())
        };
        let filtered = filters::apply_filter_region(
            &src_data,
            src_w,
            src_h,
            source_point,
            source_size,
            &filter,
        )
        .unwrap_or_else(|| {
            filters::copy_source_region(&src_data, src_w, src_h, source_point, source_size)
        });
        let (out_w, out_h) = source_size;

        let dst_bmp = downcast_bitmap(&destination);
        let mut dst_guard = dst_bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
        let dst_w = dst_guard.width();
        let dst_h = dst_guard.height();

        let (dest_x, dest_y) = dest_point;
        let src_offset_x = dest_x.min(0).unsigned_abs();
        let src_offset_y = dest_y.min(0).unsigned_abs();
        let final_dest_x = dest_x.max(0) as u32;
        let final_dest_y = dest_y.max(0) as u32;

        let available_width = out_w.saturating_sub(src_offset_x);
        let available_height = out_h.saturating_sub(src_offset_y);
        let dest_available_width = dst_w.saturating_sub(final_dest_x);
        let dest_available_height = dst_h.saturating_sub(final_dest_y);

        let copy_width = available_width.min(dest_available_width);
        let copy_height = available_height.min(dest_available_height);
        if copy_width == 0 || copy_height == 0 {
            return None;
        }

        let copy_bytes = (copy_width as usize) * 4;
        let src_stride = (out_w as usize) * 4;
        let dst_stride = (dst_w as usize) * 4;
        let dst_data = dst_guard.data_mut();
        for row in 0..(copy_height as usize) {
            let s_off = (src_offset_y as usize + row) * src_stride + (src_offset_x as usize) * 4;
            let d_off = (final_dest_y as usize + row) * dst_stride + (final_dest_x as usize) * 4;
            dst_data[d_off..d_off + copy_bytes]
                .copy_from_slice(&filtered[s_off..s_off + copy_bytes]);
        }

        let sync = snapshot_pixmap_region(&dst_guard, PixelRegion::for_whole_size(dst_w, dst_h));
        Some(Box::new(sync))
    }

    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        #[cfg(feature = "profile")]
        let t_total = Instant::now();
        #[cfg(feature = "profile")]
        let mut profile = Cpu2dFrameProfile::default();

        let aa = !matches!(self.quality, StageQuality::Low);
        #[cfg(feature = "profile")]
        let t_cache = Instant::now();
        #[cfg(feature = "profile")]
        {
            profile.cache_entries_count = cache_entries.len() as u32;
        }
        for entry in cache_entries {
            let bmp = downcast_bitmap(&entry.handle);
            let mut guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
            guard.fill(SkiaColor::from_rgba8(
                entry.clear.r,
                entry.clear.g,
                entry.clear.b,
                entry.clear.a,
            ));
            let mut drawer = CpuDrawer::new(
                guard.as_mut(),
                (0.0, 0.0),
                aa,
                &mut self.scratch_buf_pool,
                &mut self.mask_pool,
                &mut self.tinted_gradients,
                &mut self.solid_scratch,
                #[cfg(feature = "profile")]
                Some(&mut profile),
            );
            entry.commands.execute(&mut drawer);
            drop(drawer);
            if !entry.filters.is_empty() {
                filters::apply_filters_in_place(&mut guard, &entry.filters);
            }
        }
        #[cfg(feature = "profile")]
        {
            profile.cache_entries_ns = t_cache.elapsed().as_nanos() as u64;
        }

        #[cfg(feature = "profile")]
        let t_clear = Instant::now();
        self.pixmap
            .fill(SkiaColor::from_rgba8(clear.r, clear.g, clear.b, clear.a));
        #[cfg(feature = "profile")]
        {
            profile.clear_ns = t_clear.elapsed().as_nanos() as u64;
        }

        // Ruffle already bakes stage.view_matrix() into every CommandList Transform.matrix.
        let mut drawer = CpuDrawer::new(
            self.pixmap.as_mut(),
            (0.0, 0.0),
            aa,
            &mut self.scratch_buf_pool,
            &mut self.mask_pool,
            &mut self.tinted_gradients,
            &mut self.solid_scratch,
            #[cfg(feature = "profile")]
            Some(&mut profile),
        );
        commands.execute(&mut drawer);
        drop(drawer);
        #[cfg(feature = "profile")]
        {
            profile.total_ns = t_total.elapsed().as_nanos() as u64;
            self.last_profile = profile;
        }
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        let w = width.get();
        let h = height.get();
        let pixmap =
            Pixmap::new(w, h).ok_or_else(|| Error::Unimplemented("invalid texture size".into()))?;
        Ok(BitmapHandle(Arc::new(CpuBitmap {
            width: w,
            height: h,
            pixmap: Mutex::new(pixmap),
        })))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        let rgba = bitmap.to_rgba();
        let w = rgba.width().max(1);
        let h = rgba.height().max(1);
        let mut pixmap =
            Pixmap::new(w, h).ok_or_else(|| Error::Unimplemented("invalid bitmap size".into()))?;
        let src = rgba.data();
        if src.len() == pixmap.data().len() {
            copy_premultiplied_rgba_clamped(src, pixmap.data_mut());
        }
        Ok(BitmapHandle(Arc::new(CpuBitmap {
            width: w,
            height: h,
            pixmap: Mutex::new(pixmap),
        })))
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        region: PixelRegion,
    ) -> Result<(), Error> {
        let rgba = bitmap.to_rgba();
        let bmp = downcast_bitmap(handle);
        let mut guard = bmp.pixmap.lock().expect("CpuBitmap lock poisoned");
        let dst_w = guard.width() as usize;
        let dst_h = guard.height() as usize;
        let src_w = rgba.width() as usize;
        let src_h = rgba.height() as usize;
        let src = rgba.data();
        let dst = guard.data_mut();

        let x0 = (region.x_min as usize).min(dst_w).min(src_w);
        let y0 = (region.y_min as usize).min(dst_h).min(src_h);
        let x1 = (region.x_max as usize).min(dst_w).min(src_w);
        let y1 = (region.y_max as usize).min(dst_h).min(src_h);
        let copy_w = x1.saturating_sub(x0);
        let copy_bytes = copy_w * 4;
        if copy_bytes == 0 {
            return Ok(());
        }
        for row in 0..y1.saturating_sub(y0) {
            let s_off = ((y0 + row) * src_w + x0) * 4;
            let d_off = ((y0 + row) * dst_w + x0) * 4;
            if s_off + copy_bytes <= src.len() && d_off + copy_bytes <= dst.len() {
                copy_premultiplied_rgba_clamped(
                    &src[s_off..s_off + copy_bytes],
                    &mut dst[d_off..d_off + copy_bytes],
                );
            }
        }
        Ok(())
    }

    fn create_context3d(
        &mut self,
        _profile: Context3DProfile,
    ) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("Context3D".into()))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        Cow::Borrowed("tiny-skia pure-CPU 2D (no Vulkan/LLVM)")
    }

    fn name(&self) -> &'static str {
        "cpu2d-tiny-skia"
    }

    fn set_quality(&mut self, quality: StageQuality) {
        self.quality = quality;
    }

    fn compile_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Err(Error::Unimplemented("PixelBender".into()))
    }

    fn run_pixelbender_shader(
        &mut self,
        _handle: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument],
        _target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        Err(Error::Unimplemented("PixelBender".into()))
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        if let Some(sync) = (handle as Box<dyn Any>).downcast_ref::<CpuSyncHandle>() {
            with_rgba(&sync.rgba, sync.width * 4);
            Ok(())
        } else {
            Err(Error::Unimplemented("unknown SyncHandle".into()))
        }
    }
}

/// Copies premultiplied RGBA bytes from `src` to `dst`, clamping RGB channels to
/// alpha so `tiny-skia::Pixmap` never observes invalid `r/g/b > a` pixels.
fn copy_premultiplied_rgba_clamped(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        let a = s[3];
        if a == 255 {
            d.copy_from_slice(s);
        } else if a == 0 {
            d.copy_from_slice(&[0, 0, 0, 0]);
        } else {
            d[0] = s[0].min(a);
            d[1] = s[1].min(a);
            d[2] = s[2].min(a);
            d[3] = a;
        }
    }
}

fn unpremultiply_rgba_into(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        let a = s[3];
        if a == 255 {
            d.copy_from_slice(s);
        } else if a == 0 {
            *d = [0, 0, 0, 0];
        } else {
            let inv = UNPREMUL_LUT[a as usize];
            d[0] = ((u32::from(s[0]) * inv + 0x8000) >> 16).min(255) as u8;
            d[1] = ((u32::from(s[1]) * inv + 0x8000) >> 16).min(255) as u8;
            d[2] = ((u32::from(s[2]) * inv + 0x8000) >> 16).min(255) as u8;
            d[3] = a;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::commands::CommandHandler;
    use swf::Twips;

    #[test]
    fn renders_rect_and_captures_rgba_into_reusable_buffer() {
        let mut backend = Cpu2dRenderBackend::new(8, 8, 1.0);
        let mut list = CommandList::new();
        list.draw_rect(
            Color::from_rgba(0x80FF0000),
            Matrix {
                a: 4.0,
                d: 4.0,
                tx: Twips::from_pixels(2.0),
                ty: Twips::from_pixels(2.0),
                ..Matrix::IDENTITY
            },
        );
        backend.submit_frame(Color::from_rgba(0x00000000), list, Vec::new());

        let mut buf = Vec::new();
        let (w, h) = backend.capture_rgba_into(&mut buf);
        assert_eq!((w, h), (8, 8));
        assert_eq!(buf.len(), 8 * 8 * 4);

        // Corner (0, 0) stays transparent.
        assert_eq!(&buf[0..4], &[0, 0, 0, 0]);
        // Center pixel (4, 4) has straight red with alpha ~0x80.
        let idx = (4 * 8 + 4) * 4;
        assert_eq!(buf[idx + 3], 0x80);
        assert!(buf[idx] >= 254);
        assert_eq!(buf[idx + 1], 0);
        assert_eq!(buf[idx + 2], 0);
    }

    #[test]
    fn respects_push_activate_pop_mask() {
        let mut backend = Cpu2dRenderBackend::new(8, 8, 1.0);
        let mut list = CommandList::new();
        list.push_mask();
        list.draw_rect(
            Color::WHITE,
            Matrix {
                a: 4.0,
                d: 8.0,
                ..Matrix::IDENTITY
            },
        );
        list.activate_mask();
        list.draw_rect(
            Color::from_rgb(0x00FF00, 255),
            Matrix {
                a: 8.0,
                d: 8.0,
                ..Matrix::IDENTITY
            },
        );
        list.deactivate_mask();
        // Ruffle replays the mask geometry between `deactivate_mask` and `pop_mask`
        // to decrement stencil buffers on GPU backends; cpu2d must ignore these draws.
        list.draw_rect(
            Color::BLACK,
            Matrix {
                a: 4.0,
                d: 8.0,
                ..Matrix::IDENTITY
            },
        );
        list.pop_mask();

        backend.submit_frame(Color::from_rgba(0), list, Vec::new());
        let rgba = backend.capture_rgba();

        // Inside left-half mask (2, 4) -> green.
        let left = (4 * 8 + 2) * 4;
        assert_eq!(&rgba[left..left + 4], &[0, 255, 0, 255]);
        // Outside mask (6, 4) -> transparent.
        let right = (4 * 8 + 6) * 4;
        assert_eq!(&rgba[right..right + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn captures_rgba_bottom_up_into_slice_zero_copy() {
        let mut backend = Cpu2dRenderBackend::new(4, 4, 1.0);
        let mut list = CommandList::new();
        // Top half (y = 0..2): semi-transparent red.
        list.draw_rect(
            Color::from_rgba(0x80FF0000),
            Matrix {
                a: 4.0,
                d: 2.0,
                ..Matrix::IDENTITY
            },
        );
        // Bottom half (y = 2..4): opaque blue.
        list.draw_rect(
            Color::from_rgb(0x0000FF, 255),
            Matrix {
                a: 4.0,
                d: 2.0,
                ty: Twips::from_pixels(2.0),
                ..Matrix::IDENTITY
            },
        );
        backend.submit_frame(Color::from_rgba(0), list, Vec::new());

        // Undersized slice is rejected cleanly.
        let mut small = [0u8; 4 * 4 * 4 - 1];
        assert!(backend.capture_rgba_bottom_up_into(&mut small).is_none());

        let mut buf = [0u8; 4 * 4 * 4];
        assert_eq!(backend.capture_rgba_bottom_up_into(&mut buf), Some((4, 4)));

        // Bottom-up row 0 corresponds to top-down row 3 (opaque blue).
        assert_eq!(&buf[0..4], &[0, 0, 255, 255]);
        // Bottom-up row 3 corresponds to top-down row 0 (unpremultiplied red, alpha ~0x80).
        let top_in_bottom_up = (3 * 4) * 4;
        assert!(buf[top_in_bottom_up] >= 254);
        assert_eq!(buf[top_in_bottom_up + 1], 0);
        assert_eq!(buf[top_in_bottom_up + 2], 0);
        assert_eq!(buf[top_in_bottom_up + 3], 0x80);
    }

    #[test]
    fn shares_compiled_shapes_via_cpu_shape_cache() {
        use ruffle_render::bitmap::BitmapSize;
        use swf::{CharacterId, Point as SwfPoint, Rectangle};

        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: CharacterId) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: CharacterId,
                _backend: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }

        let cache = CpuShapeCache::new(64);
        let mut backend_a = Cpu2dRenderBackend::new_with_shape_cache(8, 8, 1.0, cache.clone());
        let mut backend_b = Cpu2dRenderBackend::new_with_shape_cache(8, 8, 1.0, cache.clone());

        let fill = FillStyle::Color(Color::from_rgb(0x112233, 255));
        let make_shape = || DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&fill),
                winding_rule: RuffleFillRule::NonZero,
                commands: vec![
                    DrawCommand::MoveTo(SwfPoint::from_pixels(0.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(4.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(4.0, 4.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(0.0, 4.0)),
                ],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 1,
        };

        let h1 = backend_a.register_shape(make_shape(), &EmptyBitmapSource);
        let h2 = backend_b.register_shape(make_shape(), &EmptyBitmapSource);

        assert_eq!(cache.stats(), (1, 1));
        assert_eq!(cache.len(), 1);
        assert!(Arc::ptr_eq(&h1.0, &h2.0));

        // Bitmap fills must bypass the shared cache (handles are per-backend).
        let bmp_fill = FillStyle::Bitmap {
            id: 7,
            matrix: swf::Matrix::IDENTITY,
            is_smoothed: true,
            is_repeating: false,
        };
        let bmp_shape = DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&bmp_fill),
                winding_rule: RuffleFillRule::NonZero,
                commands: vec![DrawCommand::MoveTo(SwfPoint::from_pixels(0.0, 0.0))],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 2,
        };
        let _ = backend_a.register_shape(bmp_shape, &EmptyBitmapSource);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.stats(), (1, 1));
    }

    #[test]
    fn captures_rgba_trimmed_bottom_up_into_zero_copy() {
        let mut backend = Cpu2dRenderBackend::new(8, 8, 1.0);
        // All-transparent frame returns full (8, 8).
        backend.submit_frame(Color::from_rgba(0), CommandList::new(), Vec::new());
        let mut full = [0xFFu8; 8 * 8 * 4];
        assert_eq!(
            backend.capture_rgba_trimmed_bottom_up_into(&mut full),
            Some((8, 8))
        );
        assert!(full.iter().all(|&b| b == 0));

        // Draw a 3x2 box at x=2..5, y=3..5: top row red, bottom row green.
        let mut list = CommandList::new();
        list.draw_rect(
            Color::from_rgb(0xFF0000, 255),
            Matrix {
                a: 3.0,
                d: 1.0,
                tx: Twips::from_pixels(2.0),
                ty: Twips::from_pixels(3.0),
                ..Matrix::IDENTITY
            },
        );
        list.draw_rect(
            Color::from_rgb(0x00FF00, 255),
            Matrix {
                a: 3.0,
                d: 1.0,
                tx: Twips::from_pixels(2.0),
                ty: Twips::from_pixels(4.0),
                ..Matrix::IDENTITY
            },
        );
        backend.submit_frame(Color::from_rgba(0), list, Vec::new());

        // Undersized buffer rejected cleanly.
        let mut too_small = [0u8; 3 * 2 * 4 - 1];
        assert!(
            backend
                .capture_rgba_trimmed_bottom_up_into(&mut too_small)
                .is_none()
        );

        let mut trimmed = [0u8; 3 * 2 * 4];
        assert_eq!(
            backend.capture_rgba_trimmed_bottom_up_into(&mut trimmed),
            Some((3, 2))
        );
        // Bottom-up row 0 -> y=4 (green); bottom-up row 1 -> y=3 (red).
        assert_eq!(&trimmed[0..4], &[0, 255, 0, 255]);
        assert_eq!(&trimmed[3 * 4..3 * 4 + 4], &[255, 0, 0, 255]);
    }

    #[test]
    fn unpremul_lut_matches_exact_division() {
        for a in 1u8..=254 {
            let inv = UNPREMUL_LUT[a as usize];
            for c in 0u8..=a {
                let exact = ((u32::from(c) * 255 + (u32::from(a) >> 1)) / u32::from(a)).min(255);
                let fast = ((u32::from(c) * inv + 0x8000) >> 16).min(255);
                assert!(
                    exact.abs_diff(fast) <= 1,
                    "a={a} c={c} exact={exact} fast={fast}"
                );
            }
        }
    }

    #[test]
    fn prestrokes_non_hairline_strokes_and_caches_them() {
        use ruffle_render::bitmap::BitmapSize;
        use swf::{CharacterId, LineStyle, Point as SwfPoint, Rectangle};

        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: CharacterId) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: CharacterId,
                _backend: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }

        let cache = CpuShapeCache::new(16);
        let mut backend = Cpu2dRenderBackend::new_with_shape_cache(16, 16, 1.0, cache);
        let line_style = LineStyle::new()
            .with_width(Twips::from_pixels(2.0))
            .with_color(Color::from_rgb(0xFF00FF, 255));
        let shape = DistilledShape {
            paths: vec![DrawPath::Stroke {
                style: std::borrow::Cow::Borrowed(&line_style),
                is_closed: false,
                commands: vec![
                    DrawCommand::MoveTo(SwfPoint::from_pixels(2.0, 8.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(14.0, 8.0)),
                ],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 10,
        };
        let handle = backend.register_shape(shape, &EmptyBitmapSource);
        let compiled = downcast_shape(&handle);
        assert!(
            matches!(compiled.cmds.first(), Some(CpuDrawCmd::Fill { .. })),
            "non-hairline stroke should be pre-expanded into a Fill command"
        );

        let mut list = CommandList::new();
        list.render_shape(handle, Transform::default());
        backend.submit_frame(Color::from_rgba(0), list, Vec::new());
        let rgba = backend.capture_rgba();
        let center = (8 * 16 + 8) * 4;
        assert_eq!(&rgba[center..center + 4], &[255, 0, 255, 255]);
    }

    #[test]
    fn fast_movie_uid_shape_cache_hits_and_skips_bitmap_fills() {
        use ruffle_render::bitmap::BitmapSize;
        use swf::{CharacterId, Point as SwfPoint, Rectangle};

        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: CharacterId) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: CharacterId,
                _backend: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }

        let cache = CpuShapeCache::new(32);
        let mut backend = Cpu2dRenderBackend::new_with_shape_cache(16, 16, 1.0, cache.clone());
        let fill = FillStyle::Color(Color::from_rgb(0x445566, 255));
        let shape = DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&fill),
                winding_rule: RuffleFillRule::NonZero,
                commands: vec![
                    DrawCommand::MoveTo(SwfPoint::from_pixels(0.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(8.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(8.0, 8.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(0.0, 8.0)),
                ],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 42,
        };

        assert!(backend.lookup_cached_shape((100, 42), 1.0).is_none());
        let h1 = backend.register_shape_cached(shape, &EmptyBitmapSource, 1.0, (100, 42));
        let h2 = backend
            .lookup_cached_shape((100, 42), 1.0)
            .expect("fast (movie_uid, char_id) lookup should hit");
        assert!(Arc::ptr_eq(&h1.0, &h2.0));
        assert_eq!(cache.fast_hits(), 1);

        // Bitmap-filled shapes must never populate the fast cache.
        let bmp_fill = FillStyle::Bitmap {
            id: 9,
            matrix: swf::Matrix::IDENTITY,
            is_smoothed: true,
            is_repeating: false,
        };
        let bmp_shape = DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&bmp_fill),
                winding_rule: RuffleFillRule::NonZero,
                commands: vec![DrawCommand::MoveTo(SwfPoint::from_pixels(0.0, 0.0))],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 43,
        };
        let _ = backend.register_shape_cached(bmp_shape, &EmptyBitmapSource, 1.0, (100, 43));
        assert!(backend.lookup_cached_shape((100, 43), 1.0).is_none());
    }

    #[test]
    fn tight_bbox_blend_and_alpha_mask_match_expected_pixels() {
        let mut backend = Cpu2dRenderBackend::new(16, 16, 1.0);
        let mut list = CommandList::new();
        // Background white square covering (0..16, 0..16).
        list.draw_rect(
            Color::WHITE,
            Matrix {
                a: 16.0,
                d: 16.0,
                ..Matrix::IDENTITY
            },
        );
        // Tight-bbox Multiply blend covering only (4..10, 5..11) in pure red.
        let mut blend_cmds = CommandList::new();
        blend_cmds.draw_rect(
            Color::from_rgb(0xFF0000, 255),
            Matrix {
                a: 6.0,
                d: 6.0,
                tx: Twips::from_pixels(4.0),
                ty: Twips::from_pixels(5.0),
                ..Matrix::IDENTITY
            },
        );
        list.blend(blend_cmds, RenderBlendMode::Builtin(BlendMode::Multiply));

        // Tight-bbox alpha mask: blue rect at (8..14, 8..14) masked by (10..14, 10..14).
        let mut maskee = CommandList::new();
        maskee.draw_rect(
            Color::from_rgb(0x0000FF, 255),
            Matrix {
                a: 6.0,
                d: 6.0,
                tx: Twips::from_pixels(8.0),
                ty: Twips::from_pixels(8.0),
                ..Matrix::IDENTITY
            },
        );
        let mut mask = CommandList::new();
        mask.draw_rect(
            Color::WHITE,
            Matrix {
                a: 4.0,
                d: 4.0,
                tx: Twips::from_pixels(10.0),
                ty: Twips::from_pixels(10.0),
                ..Matrix::IDENTITY
            },
        );
        list.render_alpha_mask(maskee, mask);

        backend.submit_frame(Color::from_rgba(0), list, Vec::new());
        let rgba = backend.capture_rgba();

        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 16 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        // Outside both regions -> white.
        assert_eq!(px(1, 1), [255, 255, 255, 255]);
        // Inside Multiply red -> red.
        assert_eq!(px(6, 7), [255, 0, 0, 255]);
        // Inside maskee (9, 9) but outside mask (10..14) -> still red (from Multiply overlap at 9,9).
        assert_eq!(px(9, 9), [255, 0, 0, 255]);
        // Inside both maskee and mask (12, 12) -> blue.
        assert_eq!(px(12, 12), [0, 0, 255, 255]);

        #[cfg(feature = "profile")]
        {
            let prof = backend.last_frame_profile();
            assert_eq!(prof.blends, 1);
            assert_eq!(prof.alpha_masks, 1);
            assert!(prof.blend_pixels < 16 * 16);
            assert!(prof.alpha_mask_pixels < 16 * 16);
            assert!(!prof.format_summary().is_empty());
        }
    }

    #[test]
    fn tinted_gradient_cache_and_uniform_collapse_render_correctly() {
        use ruffle_render::bitmap::BitmapSize;
        use swf::{
            CharacterId, Fixed8, GradientInterpolation, GradientRecord, Point as SwfPoint,
            Rectangle,
        };

        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: CharacterId) -> Option<BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: CharacterId,
                _backend: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }

        let mut backend = Cpu2dRenderBackend::new(16, 16, 1.0);
        let grad = FillStyle::LinearGradient(Gradient {
            matrix: swf::Matrix::IDENTITY,
            spread: GradientSpread::Pad,
            interpolation: GradientInterpolation::Rgb,
            records: vec![
                GradientRecord {
                    ratio: 0,
                    color: Color::WHITE,
                },
                GradientRecord {
                    ratio: 255,
                    color: Color::from_rgb(0x808080, 255),
                },
            ],
        });
        let shape = DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&grad),
                winding_rule: RuffleFillRule::NonZero,
                commands: vec![
                    DrawCommand::MoveTo(SwfPoint::from_pixels(0.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(16.0, 0.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(16.0, 16.0)),
                    DrawCommand::LineTo(SwfPoint::from_pixels(0.0, 16.0)),
                ],
            }],
            shape_bounds: Rectangle::ZERO,
            edge_bounds: Rectangle::ZERO,
            id: 50,
        };
        let handle = backend.register_shape(shape, &EmptyBitmapSource);

        // Solid-color ColorTransform override (0*rgb + constant) collapses gradient stops uniformly.
        let tint_cx = ColorTransform {
            r_multiply: Fixed8::ZERO,
            g_multiply: Fixed8::ZERO,
            b_multiply: Fixed8::ZERO,
            a_multiply: Fixed8::ONE,
            r_add: 12,
            g_add: 34,
            b_add: 56,
            a_add: 0,
        };
        let mut list = CommandList::new();
        list.render_shape(
            handle.clone(),
            Transform {
                color_transform: tint_cx,
                ..Transform::default()
            },
        );
        list.render_shape(
            handle,
            Transform {
                color_transform: tint_cx,
                ..Transform::default()
            },
        );
        backend.submit_frame(Color::from_rgba(0), list, Vec::new());
        let rgba = backend.capture_rgba();
        let px = (8 * 16 + 8) * 4;
        assert_eq!(&rgba[px..px + 4], &[12, 34, 56, 255]);

        #[cfg(feature = "profile")]
        {
            let prof = backend.last_frame_profile();
            assert_eq!(prof.tinted_grad_cache_misses, 1);
            assert_eq!(prof.tinted_grad_cache_hits, 1);
        }
    }

    #[test]
    fn solid_aa_matches_tiny_skia_with_low_mae_across_rules_masks_and_strips() {
        // Compare analytic-AA solid rasterizer vs tiny-skia across:
        // 1. Curved quadratic shape (EvenOdd with inner hole), rotated + scaled + clipped at edge
        // 2. Semi-transparent Winding shape composited over opaque shape
        // 3. Large strip-mode curved shape (> SINGLE_PASS_MAX_ELEMS)
        // 4. Masked draw
        let (w, h) = (360u32, 640u32);
        let mut ref_pix = Pixmap::new(w, h).expect("ref pixmap");
        let mut fast_pix = Pixmap::new(w, h).expect("fast pixmap");
        let mut scratch = SolidRasterScratch::default();

        // Build a curved donut (outer + inner circle via quadratics) + a large curved dress shape.
        let mut pb_donut = PathBuilder::new();
        pb_donut.move_to(50.0, 10.0);
        pb_donut.quad_to(90.0, 10.0, 90.0, 50.0);
        pb_donut.quad_to(90.0, 90.0, 50.0, 90.0);
        pb_donut.quad_to(10.0, 90.0, 10.0, 50.0);
        pb_donut.quad_to(10.0, 10.0, 50.0, 10.0);
        pb_donut.close();
        pb_donut.move_to(50.0, 30.0);
        pb_donut.quad_to(70.0, 30.0, 70.0, 50.0);
        pb_donut.quad_to(70.0, 70.0, 50.0, 70.0);
        pb_donut.quad_to(30.0, 70.0, 30.0, 50.0);
        pb_donut.quad_to(30.0, 30.0, 50.0, 30.0);
        pb_donut.close();
        let donut = pb_donut.finish().expect("donut path");

        let mut pb_large = PathBuilder::new();
        pb_large.move_to(30.0, 40.0);
        pb_large.quad_to(340.0, 100.0, 320.0, 580.0);
        pb_large.quad_to(180.0, 620.0, 20.0, 560.0);
        pb_large.quad_to(-20.0, 300.0, 30.0, 40.0);
        pb_large.close();
        let large = pb_large.finish().expect("large path");

        // Circular mask on right half.
        let mut mask = Mask::new(w, h).expect("mask");
        mask.fill_path(
            &donut,
            SkiaFillRule::Winding,
            true,
            SkiaTransform::from_scale(2.5, 2.5).post_translate(60.0, 140.0),
        );

        let cases: &[(&Path, [u8; 4], SkiaFillRule, SkiaTransform, bool)] = &[
            (
                &large,
                [0x40, 0x80, 0xE0, 0xFF],
                SkiaFillRule::Winding,
                SkiaTransform::identity(),
                false,
            ),
            (
                &donut,
                [0xF0, 0x30, 0x60, 0xFF],
                SkiaFillRule::EvenOdd,
                SkiaTransform::from_rotate(22.0).post_translate(80.0, 60.0),
                false,
            ),
            (
                &donut,
                [0x20, 0xD0, 0x50, 0x90],
                SkiaFillRule::Winding,
                SkiaTransform::from_scale(1.3, 0.9).post_translate(-15.0, 120.0),
                false,
            ),
            (
                &donut,
                [0xFF, 0xC0, 0x10, 0xC0],
                SkiaFillRule::EvenOdd,
                SkiaTransform::from_scale(2.0, 2.0).post_translate(90.0, 170.0),
                true,
            ),
        ];

        for &(path, rgba, rule, ts, use_mask) in cases {
            let m = if use_mask { Some(&mask) } else { None };
            let mut paint = Paint {
                anti_alias: true,
                blend_mode: SkiaBlend::SourceOver,
                ..Paint::default()
            };
            paint.set_color(SkiaColor::from_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]));
            ref_pix.fill_path(path, &paint, rule, ts, m);

            let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), ts);
            let clipped = intersect_aabb(
                (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                (0.0, 0.0, w as f32, h as f32),
            )
            .expect("clipped");
            let mut fast_mut = fast_pix.as_mut();
            let flat = FlatPoly::from_path(path);
            fill_path_solid_aa(
                path,
                flat.as_ref(),
                rgba,
                rule,
                ts,
                clipped,
                m,
                &mut fast_mut,
                &mut scratch,
            );
        }

        let mut abs_err_sum = 0u64;
        let mut diff_px = 0u64;
        for (a, b) in ref_pix
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(fast_pix.data().as_chunks::<4>().0.iter())
        {
            let mut px_diff = false;
            for ch in 0..4 {
                let d = a[ch].abs_diff(b[ch]);
                abs_err_sum += u64::from(d);
                if d > 2 {
                    px_diff = true;
                }
            }
            if px_diff {
                diff_px += 1;
            }
        }
        let mae = abs_err_sum as f64 / ((w as f64) * (h as f64) * 4.0);
        assert!(
            mae < 0.25,
            "solid_aa MAE vs tiny-skia too high: mae={mae:.4}/255 diff_px={diff_px}"
        );
    }

    #[test]
    #[ignore = "run with --release -- --ignored --nocapture to benchmark solid_aa vs tiny-skia"]
    fn bench_363_solid_paths_vs_tiny_skia() {
        let (w, h) = (360u32, 640u32);
        // Synthesize 363 realistic avatar-sized curved solid paths (60x80 avg, quads + lines).
        let mut paths = Vec::with_capacity(363);
        for i in 0..363usize {
            let mut pb = PathBuilder::new();
            let cx = 60.0 + ((i * 37) % 240) as f32;
            let cy = 60.0 + ((i * 53) % 520) as f32;
            let rx = 18.0 + ((i * 13) % 55) as f32;
            let ry = 20.0 + ((i * 19) % 70) as f32;
            pb.move_to(cx, cy - ry);
            pb.quad_to(cx + rx, cy - ry, cx + rx, cy);
            pb.quad_to(cx + rx, cy + ry, cx, cy + ry);
            pb.quad_to(cx - rx, cy + ry, cx - rx, cy);
            pb.quad_to(cx - rx, cy - ry, cx, cy - ry);
            pb.close();
            let path = pb.finish().expect("path");
            let rgba = [
                ((i * 73) & 0xFF) as u8,
                ((i * 137) & 0xFF) as u8,
                ((i * 199) & 0xFF) as u8,
                if i % 10 == 0 { 0xB0 } else { 0xFF },
            ];
            let rule = if i % 2 == 0 {
                SkiaFillRule::EvenOdd
            } else {
                SkiaFillRule::Winding
            };
            let ts = SkiaTransform::from_rotate((i % 30) as f32 - 15.0);
            paths.push((path, rgba, rule, ts));
        }

        let iters = 50usize;
        let mut pix_ref = Pixmap::new(w, h).expect("ref");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            pix_ref.fill(SkiaColor::TRANSPARENT);
            for (path, rgba, rule, ts) in &paths {
                let mut paint = Paint {
                    anti_alias: true,
                    blend_mode: SkiaBlend::SourceOver,
                    ..Paint::default()
                };
                paint.set_color(SkiaColor::from_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]));
                pix_ref.fill_path(path, &paint, *rule, *ts, None);
            }
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let mut pix_fast = Pixmap::new(w, h).expect("fast");
        let mut scratch = SolidRasterScratch::default();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            pix_fast.fill(SkiaColor::TRANSPARENT);
            let mut dst = pix_fast.as_mut();
            for (path, rgba, rule, ts) in &paths {
                let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), *ts);
                if let Some(clipped) = intersect_aabb(
                    (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                    (0.0, 0.0, w as f32, h as f32),
                ) {
                    fill_path_solid_aa(
                        path,
                        None,
                        *rgba,
                        *rule,
                        *ts,
                        clipped,
                        None,
                        &mut dst,
                        &mut scratch,
                    );
                }
            }
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let flat_paths: Vec<Option<FlatPoly>> = paths
            .iter()
            .map(|(p, _, _, _)| FlatPoly::from_path(p))
            .collect();
        let t1b = std::time::Instant::now();
        for _ in 0..iters {
            pix_fast.fill(SkiaColor::TRANSPARENT);
            let mut dst = pix_fast.as_mut();
            for ((path, rgba, rule, ts), flat) in paths.iter().zip(flat_paths.iter()) {
                let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), *ts);
                if let Some(clipped) = intersect_aabb(
                    (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                    (0.0, 0.0, w as f32, h as f32),
                ) {
                    fill_path_solid_aa(
                        path,
                        flat.as_ref(),
                        *rgba,
                        *rule,
                        *ts,
                        clipped,
                        None,
                        &mut dst,
                        &mut scratch,
                    );
                }
            }
        }
        let fast_flat_ms = t1b.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!(
            "363 large paths (360x640): tiny-skia={ref_ms:.2}ms solid_aa={fast_ms:.2}ms ({:.2}x) flat_poly={fast_flat_ms:.2}ms ({:.2}x)",
            ref_ms / fast_ms,
            ref_ms / fast_flat_ms
        );

        // Also benchmark 363 realistic avatar-sized paths (mix of small 12x16 eyes/hair/details + medium 35x50 limbs/clothes).
        let mut small_paths = Vec::with_capacity(363);
        for i in 0..363usize {
            let mut pb = PathBuilder::new();
            let cx = 60.0 + ((i * 37) % 240) as f32;
            let cy = 60.0 + ((i * 53) % 520) as f32;
            let rx = 5.0 + ((i * 13) % 22) as f32;
            let ry = 6.0 + ((i * 19) % 28) as f32;
            pb.move_to(cx, cy - ry);
            pb.quad_to(cx + rx, cy - ry, cx + rx, cy);
            pb.quad_to(cx + rx, cy + ry, cx, cy + ry);
            pb.quad_to(cx - rx, cy + ry, cx - rx, cy);
            pb.quad_to(cx - rx, cy - ry, cx, cy - ry);
            pb.close();
            let path = pb.finish().expect("path");
            let rgba = [
                ((i * 73) & 0xFF) as u8,
                ((i * 137) & 0xFF) as u8,
                ((i * 199) & 0xFF) as u8,
                if i % 10 == 0 { 0xB0 } else { 0xFF },
            ];
            let rule = if i % 2 == 0 {
                SkiaFillRule::EvenOdd
            } else {
                SkiaFillRule::Winding
            };
            let ts = SkiaTransform::from_rotate((i % 30) as f32 - 15.0);
            small_paths.push((path, rgba, rule, ts));
        }
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            pix_ref.fill(SkiaColor::TRANSPARENT);
            for (path, rgba, rule, ts) in &small_paths {
                let mut paint = Paint {
                    anti_alias: true,
                    blend_mode: SkiaBlend::SourceOver,
                    ..Paint::default()
                };
                paint.set_color(SkiaColor::from_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]));
                pix_ref.fill_path(path, &paint, *rule, *ts, None);
            }
        }
        let s_ref_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            pix_fast.fill(SkiaColor::TRANSPARENT);
            let mut dst = pix_fast.as_mut();
            for (path, rgba, rule, ts) in &small_paths {
                let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), *ts);
                if let Some(clipped) = intersect_aabb(
                    (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                    (0.0, 0.0, w as f32, h as f32),
                ) {
                    fill_path_solid_aa(
                        path,
                        None,
                        *rgba,
                        *rule,
                        *ts,
                        clipped,
                        None,
                        &mut dst,
                        &mut scratch,
                    );
                }
            }
        }
        let s_fast_ms = t3.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let small_flat: Vec<Option<FlatPoly>> = small_paths
            .iter()
            .map(|(p, _, _, _)| FlatPoly::from_path(p))
            .collect();
        let t3b = std::time::Instant::now();
        for _ in 0..iters {
            pix_fast.fill(SkiaColor::TRANSPARENT);
            let mut dst = pix_fast.as_mut();
            for ((path, rgba, rule, ts), flat) in small_paths.iter().zip(small_flat.iter()) {
                let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), *ts);
                if let Some(clipped) = intersect_aabb(
                    (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                    (0.0, 0.0, w as f32, h as f32),
                ) {
                    fill_path_solid_aa(
                        path,
                        flat.as_ref(),
                        *rgba,
                        *rule,
                        *ts,
                        clipped,
                        None,
                        &mut dst,
                        &mut scratch,
                    );
                }
            }
        }
        let s_flat_ms = t3b.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!(
            "363 small/med paths (360x640): tiny-skia={s_ref_ms:.2}ms solid_aa={s_fast_ms:.2}ms ({:.2}x) flat_poly={s_flat_ms:.2}ms ({:.2}x)",
            s_ref_ms / s_fast_ms,
            s_ref_ms / s_flat_ms
        );
    }

    #[test]
    fn gradient_aa_matches_tiny_skia_with_low_mae_linear_and_radial() {
        use swf::{GradientInterpolation, GradientRecord};
        let (w, h) = (360u32, 360u32);
        let mut ref_pix = Pixmap::new(w, h).expect("ref");
        let mut fast_pix = Pixmap::new(w, h).expect("fast");
        let mut scratch = SolidRasterScratch::default();

        // Build a curved rounded shape.
        let mut pb = PathBuilder::new();
        pb.move_to(80.0, 20.0);
        pb.quad_to(140.0, 20.0, 140.0, 80.0);
        pb.quad_to(140.0, 140.0, 80.0, 140.0);
        pb.quad_to(20.0, 140.0, 20.0, 80.0);
        pb.quad_to(20.0, 20.0, 80.0, 20.0);
        pb.close();
        let shape = pb.finish().expect("shape");
        let flat = FlatPoly::from_path(&shape);

        let mut mask = Mask::new(w, h).expect("mask");
        let mut mpb = PathBuilder::new();
        mpb.move_to(40.0, 40.0);
        mpb.line_to(320.0, 40.0);
        mpb.line_to(320.0, 320.0);
        mpb.line_to(40.0, 320.0);
        mpb.close();
        mask.fill_path(
            &mpb.finish().expect("mask path"),
            SkiaFillRule::Winding,
            true,
            SkiaTransform::identity(),
        );

        // Multi-stop gradient including translucent stop to validate straight-space interpolation.
        let records = vec![
            GradientRecord {
                ratio: 0,
                color: Color::from_rgb(0xFF4020, 255),
            },
            GradientRecord {
                ratio: 110,
                color: Color::from_rgb(0x40C0FF, 180),
            },
            GradientRecord {
                ratio: 255,
                color: Color::from_rgb(0x201080, 255),
            },
        ];

        for (is_radial, spread, masked) in [
            (false, SpreadMode::Pad, false),
            (false, SpreadMode::Reflect, false),
            (false, SpreadMode::Repeat, true),
            (true, SpreadMode::Pad, false),
            (true, SpreadMode::Reflect, false),
            (true, SpreadMode::Repeat, true),
        ] {
            ref_pix.fill(SkiaColor::from_rgba8(30, 50, 70, 255));
            fast_pix.fill(SkiaColor::from_rgba8(30, 50, 70, 255));

            let grad = Gradient {
                matrix: swf::Matrix::IDENTITY,
                spread: match spread {
                    SpreadMode::Pad => GradientSpread::Pad,
                    SpreadMode::Reflect => GradientSpread::Reflect,
                    SpreadMode::Repeat => GradientSpread::Repeat,
                },
                interpolation: GradientInterpolation::Rgb,
                records: records.clone(),
            };
            let grad_mat = SkiaTransform::from_translate(80.0, 80.0)
                .pre_rotate(23.0)
                .pre_scale(0.05, 0.04);
            let ts = SkiaTransform::from_translate(60.0, 50.0)
                .pre_rotate(12.0)
                .pre_scale(1.25, 1.15);

            let shader = if is_radial {
                build_radial_gradient_shader(
                    &grad,
                    grad_mat,
                    spread,
                    0.0,
                    &ColorTransform::IDENTITY,
                )
            } else {
                build_linear_gradient_shader(&grad, grad_mat, spread, &ColorTransform::IDENTITY)
            }
            .expect("shader");

            let paint = Paint {
                shader,
                anti_alias: true,
                blend_mode: SkiaBlend::SourceOver,
                ..Paint::default()
            };
            let use_mask = masked.then_some(&mask);
            ref_pix.fill_path(&shape, &paint, SkiaFillRule::EvenOdd, ts, use_mask);

            let GradientPaint::Lut(lut) = build_gradient_paint(&grad, &ColorTransform::IDENTITY)
            else {
                panic!("expected LUT gradient");
            };
            let inv = ts.pre_concat(grad_mat).invert().expect("invertible");
            let kind = if is_radial {
                GradientKind::radial_from_inv(inv, spread)
            } else {
                GradientKind::linear_from_inv(inv, spread)
            };
            let aabb = transformed_aabb(rect_to_ltrb(shape.bounds()), ts);
            let clipped = intersect_aabb(
                (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                (0.0, 0.0, w as f32, h as f32),
            )
            .expect("visible");
            let mut dst = fast_pix.as_mut();
            fill_path_gradient_aa(
                &shape,
                flat.as_ref(),
                &lut,
                kind,
                SkiaFillRule::EvenOdd,
                ts,
                clipped,
                use_mask,
                &mut dst,
                &mut scratch,
            );

            let total_abs: u64 = ref_pix
                .data()
                .iter()
                .zip(fast_pix.data().iter())
                .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                .sum();
            let mae = total_abs as f64 / (ref_pix.data().len() as f64);
            assert!(
                mae < 0.5,
                "gradient_aa MAE too high (radial={is_radial} spread={spread:?} masked={masked}): {mae:.4}/255"
            );
        }
    }

    #[test]
    #[ignore = "run with --release -- --ignored --nocapture to benchmark gradient_aa vs tiny-skia"]
    fn bench_gradients_vs_tiny_skia() {
        use swf::{GradientInterpolation, GradientRecord};
        let (w, h) = (360u32, 640u32);
        let mut pb = PathBuilder::new();
        pb.move_to(0.0, -70.0);
        pb.quad_to(65.0, -70.0, 65.0, 0.0);
        pb.quad_to(65.0, 70.0, 0.0, 70.0);
        pb.quad_to(-65.0, 70.0, -65.0, 0.0);
        pb.quad_to(-65.0, -70.0, 0.0, -70.0);
        pb.close();
        let path = pb.finish().expect("path");
        let flat = FlatPoly::from_path(&path);

        let records = vec![
            GradientRecord {
                ratio: 0,
                color: Color::from_rgb(0xFFE0B0, 255),
            },
            GradientRecord {
                ratio: 128,
                color: Color::from_rgb(0xE09060, 255),
            },
            GradientRecord {
                ratio: 255,
                color: Color::from_rgb(0x804020, 255),
            },
        ];
        let grad = Gradient {
            matrix: swf::Matrix::IDENTITY,
            spread: GradientSpread::Pad,
            interpolation: GradientInterpolation::Rgb,
            records,
        };
        let GradientPaint::Lut(lut) = build_gradient_paint(&grad, &ColorTransform::IDENTITY) else {
            panic!("lut");
        };

        // Match msp1:avatar gradient mix: 5 linear + 3 radial gradients.
        let mut draws = Vec::new();
        for i in 0..8usize {
            let is_radial = i >= 5;
            let grad_mat = SkiaTransform::from_rotate((i as f32) * 17.0).pre_scale(0.08, 0.08);
            let ts = SkiaTransform::from_translate(
                100.0 + ((i * 29) % 160) as f32,
                140.0 + ((i * 53) % 360) as f32,
            )
            .pre_rotate((i as f32) * 9.0);
            let shader = if is_radial {
                build_radial_gradient_shader(
                    &grad,
                    grad_mat,
                    SpreadMode::Pad,
                    0.0,
                    &ColorTransform::IDENTITY,
                )
            } else {
                build_linear_gradient_shader(
                    &grad,
                    grad_mat,
                    SpreadMode::Pad,
                    &ColorTransform::IDENTITY,
                )
            }
            .expect("shader");
            let inv = ts.pre_concat(grad_mat).invert().expect("inv");
            let kind = if is_radial {
                GradientKind::radial_from_inv(inv, SpreadMode::Pad)
            } else {
                GradientKind::linear_from_inv(inv, SpreadMode::Pad)
            };
            draws.push((is_radial, ts, shader, kind));
        }

        let iters = 200usize;
        let mut pix_ref = Pixmap::new(w, h).expect("ref");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            pix_ref.fill(SkiaColor::TRANSPARENT);
            for (_, ts, shader, _) in &draws {
                let paint = Paint {
                    shader: shader.clone(),
                    anti_alias: true,
                    blend_mode: SkiaBlend::SourceOver,
                    ..Paint::default()
                };
                pix_ref.fill_path(&path, &paint, SkiaFillRule::EvenOdd, *ts, None);
            }
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let mut pix_fast = Pixmap::new(w, h).expect("fast");
        let mut scratch = SolidRasterScratch::default();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            pix_fast.fill(SkiaColor::TRANSPARENT);
            let mut dst = pix_fast.as_mut();
            for (_, ts, _, kind) in &draws {
                let aabb = transformed_aabb(rect_to_ltrb(path.bounds()), *ts);
                if let Some(clipped) = intersect_aabb(
                    (aabb.0 - 1.0, aabb.1 - 1.0, aabb.2 + 1.0, aabb.3 + 1.0),
                    (0.0, 0.0, w as f32, h as f32),
                ) {
                    fill_path_gradient_aa(
                        &path,
                        flat.as_ref(),
                        &lut,
                        *kind,
                        SkiaFillRule::EvenOdd,
                        *ts,
                        clipped,
                        None,
                        &mut dst,
                        &mut scratch,
                    );
                }
            }
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!(
            "8 gradients (5 lin + 3 rad, 360x640): tiny-skia={ref_ms:.3}ms gradient_aa={fast_ms:.3}ms speedup={:.2}x",
            ref_ms / fast_ms
        );
    }

    #[test]
    fn resolve_sync_handle_uses_bytes_per_row_and_bounds_and_update_texture_uses_region_offset() {
        let mut backend = Cpu2dRenderBackend::new(8, 6, 1.0);
        let handle = backend
            .create_empty_texture(
                NonZeroU32::new(8).expect("nz"),
                NonZeroU32::new(6).expect("nz"),
            )
            .expect("empty texture");

        // Paint a known pattern into (2..6, 1..5) with premultiplied semi-transparent red.
        let mut cmds = CommandList::new();
        cmds.draw_rect(
            Color {
                r: 200,
                g: 100,
                b: 50,
                a: 128,
            },
            Matrix {
                a: 4.0,
                d: 4.0,
                tx: swf::Twips::from_pixels(2.0),
                ty: swf::Twips::from_pixels(1.0),
                ..Matrix::IDENTITY
            },
        );
        let full_bounds = PixelRegion::for_whole_size(8, 6);
        let sync_full = backend
            .render_offscreen(handle.clone(), cmds, StageQuality::High, full_bounds)
            .expect("sync handle");

        let mut captured_stride = 0u32;
        let mut captured_buf = Vec::new();
        backend
            .resolve_sync_handle(
                sync_full,
                Box::new(|buf, stride| {
                    captured_stride = stride;
                    captured_buf = buf.to_vec();
                }),
            )
            .expect("resolve full");
        // Stride MUST be bytes_per_row (8 * 4 = 32), not pixel width (8).
        assert_eq!(captured_stride, 32);
        assert_eq!(captured_buf.len(), 8 * 6 * 4);
        // Every row y=1..5, x=2..6 must hold premultiplied (100, 50, 25, 128) (±1).
        for y in 1..5usize {
            for x in 2..6usize {
                let off = (y * 8 + x) * 4;
                assert!(
                    (captured_buf[off] as i32 - 100).abs() <= 1
                        && (captured_buf[off + 1] as i32 - 50).abs() <= 1
                        && (captured_buf[off + 2] as i32 - 25).abs() <= 1
                        && captured_buf[off + 3] == 128,
                    "unexpected premul pixel at ({x},{y}): {:?}",
                    &captured_buf[off..off + 4]
                );
            }
        }

        // Sub-region readback must start at (bounds.x_min, bounds.y_min) with stride = bounds.width() * 4.
        let sub_bounds = PixelRegion::for_region(2, 1, 4, 4);
        let sync_sub = backend
            .render_offscreen(
                handle.clone(),
                CommandList::new(),
                StageQuality::High,
                sub_bounds,
            )
            .expect("sync sub");
        let mut sub_stride = 0u32;
        let mut sub_buf = Vec::new();
        backend
            .resolve_sync_handle(
                sync_sub,
                Box::new(|buf, stride| {
                    sub_stride = stride;
                    sub_buf = buf.to_vec();
                }),
            )
            .expect("resolve sub");
        assert_eq!(sub_stride, 4 * 4);
        assert_eq!(sub_buf.len(), 4 * 4 * 4);
        assert_eq!(sub_buf[3], 128);

        // Now verify update_texture uses source offset (x0, y0) and does NOT double-premultiply.
        let mut src_rgba = vec![0u8; 8 * 6 * 4];
        for y in 0..6usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                // Distinct premultiplied pixel at (x, y): r <= a, g <= a, b <= a.
                src_rgba[off] = (x as u8) * 10;
                src_rgba[off + 1] = (y as u8) * 20;
                src_rgba[off + 2] = 16;
                src_rgba[off + 3] = 128;
            }
        }
        let dirty = PixelRegion::for_region(3, 2, 3, 3);
        backend
            .update_texture(
                &handle,
                Bitmap::new(8, 6, ruffle_render::bitmap::BitmapFormat::Rgba, &src_rgba),
                dirty,
            )
            .expect("update_texture");

        let bmp = downcast_bitmap(&handle);
        let guard = bmp.pixmap.lock().expect("lock");
        let data = guard.data();
        // Pixel (4, 3) inside dirty region must equal src_rgba(4, 3) = [40, 60, 16, 128] verbatim.
        let off_in = (3 * 8 + 4) * 4;
        assert_eq!(&data[off_in..off_in + 4], &[40, 60, 16, 128]);
        // Pixel (2, 1) outside dirty region must still hold the previous offscreen fill.
        let off_out = (8 + 2) * 4;
        assert_eq!(data[off_out + 3], 128);
        assert!((data[off_out] as i32 - 100).abs() <= 1);
    }

    #[test]
    fn render_bitmap_respects_sub_region() {
        let mut backend = Cpu2dRenderBackend::new(4, 4, 1.0);
        // 4x4 bitmap with 4 distinct 2x2 quadrants: TL=red, TR=green, BL=blue, BR=white.
        let mut pixels = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let off = (y * 4 + x) * 4;
                let px = match (x >= 2, y >= 2) {
                    (false, false) => [255, 0, 0, 255],
                    (true, false) => [0, 255, 0, 255],
                    (false, true) => [0, 0, 255, 255],
                    (true, true) => [255, 255, 255, 255],
                };
                pixels[off..off + 4].copy_from_slice(&px);
            }
        }
        let handle = backend
            .register_bitmap(Bitmap::new(
                4,
                4,
                ruffle_render::bitmap::BitmapFormat::Rgba,
                pixels,
            ))
            .expect("register_bitmap");

        // Render only the bottom-right 2x2 white quadrant at (0, 0).
        let mut cmds = CommandList::new();
        cmds.render_bitmap(
            handle.clone(),
            Transform::default(),
            false,
            PixelSnapping::Always,
            PixelRegion::for_region(2, 2, 2, 2),
        );
        backend.submit_frame(Color::BLACK, cmds, Vec::new());

        let mut out = Vec::new();
        backend.capture_rgba_into(&mut out);
        // (0,0) and (1,1) should be white; (2,0) and (0,2) should remain black.
        assert_eq!(&out[0..4], &[255, 255, 255, 255]);
        assert_eq!(&out[(4 + 1) * 4..(4 + 1) * 4 + 4], &[255, 255, 255, 255]);
        assert_eq!(&out[2 * 4..2 * 4 + 4], &[0, 0, 0, 255]);
        assert_eq!(&out[(2 * 4) * 4..(2 * 4) * 4 + 4], &[0, 0, 0, 255]);

        // Also test tinted sub-region rendering (top-right green quadrant tinted to 50% green).
        let mut tinted_cmds = CommandList::new();
        tinted_cmds.render_bitmap(
            handle,
            Transform {
                matrix: Matrix::IDENTITY,
                color_transform: ColorTransform {
                    g_multiply: swf::Fixed8::from_f32(0.5),
                    ..ColorTransform::IDENTITY
                },
                ..Transform::default()
            },
            false,
            PixelSnapping::Always,
            PixelRegion::for_region(2, 0, 2, 2),
        );
        backend.submit_frame(Color::BLACK, tinted_cmds, Vec::new());
        backend.capture_rgba_into(&mut out);
        assert_eq!(out[0], 0);
        assert!((out[1] as i32 - 128).abs() <= 2);
        assert_eq!(out[2], 0);
        assert_eq!(&out[2 * 4..2 * 4 + 4], &[0, 0, 0, 255]);
    }

    #[test]
    fn filters_blur_glow_drop_shadow_bevel_and_color_matrix_work() {
        let mut backend = Cpu2dRenderBackend::new(32, 32, 1.0);

        let blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(8.0),
            blur_y: swf::Fixed16::from_f32(8.0),
            flags: swf::BlurFilterFlags::from_passes(2),
        });
        let glow = Filter::GlowFilter(swf::GlowFilter {
            color: Color::from_rgba(0xFF00_FF00),
            blur_x: swf::Fixed16::from_f32(6.0),
            blur_y: swf::Fixed16::from_f32(6.0),
            strength: swf::Fixed8::from_f32(1.5),
            flags: swf::GlowFilterFlags::from_passes(1) | swf::GlowFilterFlags::COMPOSITE_SOURCE,
        });
        let drop_shadow = Filter::DropShadowFilter(swf::DropShadowFilter {
            color: Color::from_rgba(0xFF00_0000),
            blur_x: swf::Fixed16::from_f32(4.0),
            blur_y: swf::Fixed16::from_f32(4.0),
            angle: swf::Fixed16::from_f32(0.0),
            distance: swf::Fixed16::from_f32(4.0),
            strength: swf::Fixed8::from_f32(1.0),
            flags: swf::DropShadowFilterFlags::from_passes(1)
                | swf::DropShadowFilterFlags::COMPOSITE_SOURCE,
        });
        let bevel = Filter::BevelFilter(swf::BevelFilter {
            shadow_color: Color::from_rgba(0xFF00_0000),
            highlight_color: Color::from_rgba(0xFFFF_FFFF),
            blur_x: swf::Fixed16::from_f32(4.0),
            blur_y: swf::Fixed16::from_f32(4.0),
            angle: swf::Fixed16::from_f32(0.0),
            distance: swf::Fixed16::from_f32(2.0),
            strength: swf::Fixed8::from_f32(1.0),
            flags: swf::BevelFilterFlags::from_passes(1) | swf::BevelFilterFlags::INNER_SHADOW,
        });
        let color_matrix = Filter::ColorMatrixFilter(swf::ColorMatrixFilter {
            // Swap R and B channels.
            matrix: [
                0.0, 0.0, 1.0, 0.0, 0.0, // R' = B
                0.0, 1.0, 0.0, 0.0, 0.0, // G' = G
                1.0, 0.0, 0.0, 0.0, 0.0, // B' = R
                0.0, 0.0, 0.0, 1.0, 0.0, // A' = A
            ],
        });
        assert!(backend.is_filter_supported(&blur));
        assert!(backend.is_filter_supported(&glow));
        assert!(backend.is_filter_supported(&drop_shadow));
        assert!(backend.is_filter_supported(&bevel));
        assert!(backend.is_filter_supported(&color_matrix));

        // 1. DisplayObject CAB path via submit_frame + BitmapCacheEntry.filters (solid red box -> soft blur).
        let cab = backend
            .create_empty_texture(
                NonZeroU32::new(32).expect("nz"),
                NonZeroU32::new(32).expect("nz"),
            )
            .expect("cab");
        let mut cab_cmds = CommandList::new();
        cab_cmds.draw_rect(
            Color {
                r: 200,
                g: 0,
                b: 0,
                a: 255,
            },
            Matrix {
                a: 8.0,
                d: 8.0,
                tx: swf::Twips::from_pixels(12.0),
                ty: swf::Twips::from_pixels(12.0),
                ..Matrix::IDENTITY
            },
        );
        let mut frame_cmds = CommandList::new();
        frame_cmds.render_bitmap(
            cab.clone(),
            Transform::default(),
            true,
            PixelSnapping::Always,
            PixelRegion::for_whole_size(32, 32),
        );
        backend.submit_frame(
            Color::WHITE,
            frame_cmds,
            vec![BitmapCacheEntry {
                handle: cab,
                commands: cab_cmds,
                clear: Color {
                    r: 0,
                    g: 0,
                    b: 0,
                    a: 0,
                },
                filters: vec![blur],
            }],
        );
        let mut frame = Vec::new();
        backend.capture_rgba_into(&mut frame);
        // Outside the original [12..20, 12..20] box at (10, 16), blur must bleed soft red over white.
        let halo_off = (16 * 32 + 10) * 4;
        assert!(
            frame[halo_off] > frame[halo_off + 1] && frame[halo_off + 1] < 250,
            "expected blurred halo outside original rect, got {:?}",
            &frame[halo_off..halo_off + 4]
        );
        // Inside the center (16, 16), blur must soften the solid red (no longer pure 200,0,0).
        let center_off = (16 * 32 + 16) * 4;
        assert!(
            frame[center_off + 1] > 0,
            "expected softened center over white, got {:?}",
            &frame[center_off..center_off + 4]
        );

        // 2. apply_filter in-place (source == destination) must NOT deadlock and must apply ColorMatrix.
        let tex = backend
            .create_empty_texture(
                NonZeroU32::new(16).expect("nz"),
                NonZeroU32::new(16).expect("nz"),
            )
            .expect("tex");
        let mut fill_cmds = CommandList::new();
        fill_cmds.draw_rect(
            Color {
                r: 220,
                g: 40,
                b: 10,
                a: 255,
            },
            Matrix {
                a: 4.0,
                d: 4.0,
                tx: swf::Twips::from_pixels(6.0),
                ty: swf::Twips::from_pixels(6.0),
                ..Matrix::IDENTITY
            },
        );
        backend.render_offscreen(
            tex.clone(),
            fill_cmds,
            StageQuality::High,
            PixelRegion::for_whole_size(16, 16),
        );
        let sync = backend
            .apply_filter(
                tex.clone(),
                (0, 0),
                (16, 16),
                tex.clone(),
                (0, 0),
                color_matrix,
            )
            .expect("in-place color matrix");
        let mut cm_out = Vec::new();
        backend
            .resolve_sync_handle(sync, Box::new(|buf, _| cm_out = buf.to_vec()))
            .expect("resolve cm");
        let px_off = (8 * 16 + 8) * 4;
        assert_eq!(&cm_out[px_off..px_off + 4], &[10, 40, 220, 255]);

        // 3. DropShadow (angle=0, distance=+4) must cast shadow to the RIGHT of the box (x=11, y=8).
        let dst = backend
            .create_empty_texture(
                NonZeroU32::new(16).expect("nz"),
                NonZeroU32::new(16).expect("nz"),
            )
            .expect("dst");
        let sync_ds = backend
            .apply_filter(
                tex.clone(),
                (0, 0),
                (16, 16),
                dst.clone(),
                (0, 0),
                drop_shadow,
            )
            .expect("drop shadow");
        let mut ds_out = Vec::new();
        backend
            .resolve_sync_handle(sync_ds, Box::new(|buf, _| ds_out = buf.to_vec()))
            .expect("resolve ds");
        let right_shadow = (8 * 16 + 12) * 4;
        let left_side = (8 * 16 + 2) * 4;
        assert!(
            ds_out[right_shadow + 3] > ds_out[left_side + 3] + 50,
            "expected drop shadow cast to the right: right_a={}, left_a={}",
            ds_out[right_shadow + 3],
            ds_out[left_side + 3]
        );

        // 4. Glow & Bevel produce valid non-empty premultiplied pixels.
        let sync_glow = backend
            .apply_filter(tex.clone(), (0, 0), (16, 16), dst.clone(), (0, 0), glow)
            .expect("glow");
        let mut glow_out = Vec::new();
        backend
            .resolve_sync_handle(sync_glow, Box::new(|buf, _| glow_out = buf.to_vec()))
            .expect("resolve glow");
        // Green outer glow must appear just outside the [6..10, 6..10] box at (5, 8).
        let glow_edge = (8 * 16 + 5) * 4;
        assert!(
            glow_out[glow_edge + 1] > 40 && glow_out[glow_edge + 3] > 40,
            "expected green outer glow at (5,8), got {:?}",
            &glow_out[glow_edge..glow_edge + 4]
        );

        let sync_bevel = backend
            .apply_filter(tex, (0, 0), (16, 16), dst, (0, 0), bevel)
            .expect("bevel");
        let mut bevel_out = Vec::new();
        backend
            .resolve_sync_handle(sync_bevel, Box::new(|buf, _| bevel_out = buf.to_vec()))
            .expect("resolve bevel");
        assert_eq!(bevel_out[(8 * 16 + 8) * 4 + 3], 255);
    }

    #[test]
    fn touching_translucent_fills_render_without_dark_seam() {
        use swf::Point as SwfPoint;
        struct EmptyBitmapSource;
        impl BitmapSource for EmptyBitmapSource {
            fn bitmap_size(&self, _id: u16) -> Option<ruffle_render::bitmap::BitmapSize> {
                None
            }
            fn bitmap_handle(
                &self,
                _id: u16,
                _renderer: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                None
            }
        }
        let mut backend = Cpu2dRenderBackend::new(24, 16, 1.0);
        let white_half = FillStyle::Color(Color {
            r: 255,
            g: 255,
            b: 255,
            a: 128,
        });
        // Two touching semi-transparent white rectangles meeting at a fractional x = 10.5
        // (matching Flash "Soften Fill Edges" touching annuli in a single DefineShape).
        let left_rect = DrawPath::Fill {
            style: Cow::Borrowed(&white_half),
            winding_rule: RuffleFillRule::EvenOdd,
            commands: vec![
                DrawCommand::MoveTo(SwfPoint::from_pixels(4.0, 2.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(10.5, 2.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(10.5, 14.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(4.0, 14.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(4.0, 2.0)),
            ],
        };
        let right_rect = DrawPath::Fill {
            style: Cow::Borrowed(&white_half),
            winding_rule: RuffleFillRule::EvenOdd,
            commands: vec![
                DrawCommand::MoveTo(SwfPoint::from_pixels(10.5, 2.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(20.0, 2.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(20.0, 14.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(10.5, 14.0)),
                DrawCommand::LineTo(SwfPoint::from_pixels(10.5, 2.0)),
            ],
        };
        let distilled = DistilledShape {
            paths: vec![left_rect, right_rect],
            shape_bounds: swf::Rectangle {
                x_min: swf::Twips::from_pixels(4.0),
                x_max: swf::Twips::from_pixels(20.0),
                y_min: swf::Twips::from_pixels(2.0),
                y_max: swf::Twips::from_pixels(14.0),
            },
            edge_bounds: swf::Rectangle {
                x_min: swf::Twips::from_pixels(4.0),
                x_max: swf::Twips::from_pixels(20.0),
                y_min: swf::Twips::from_pixels(2.0),
                y_max: swf::Twips::from_pixels(14.0),
            },
            id: 42,
        };
        let shape = backend.register_shape(distilled, &EmptyBitmapSource);
        assert!(downcast_shape(&shape).has_multi_translucent_fills);

        let mut cmds = CommandList::new();
        cmds.render_shape(shape, Transform::default());
        let sky = Color {
            r: 100,
            g: 140,
            b: 220,
            a: 255,
        };
        backend.submit_frame(sky, cmds, Vec::new());

        let mut rgba = Vec::new();
        backend.capture_rgba_into(&mut rgba);
        let plateau_r = rgba[(8 * 24 + 7) * 4];
        let seam_r = rgba[(8 * 24 + 10) * 4];
        let right_r = rgba[(8 * 24 + 13) * 4];
        assert_eq!(plateau_r, right_r);
        assert!(
            (seam_r as i32 - plateau_r as i32).abs() <= 1,
            "dark seam detected at shared edge x=10.5: plateau_r={plateau_r}, seam_r={seam_r}"
        );
    }
}
