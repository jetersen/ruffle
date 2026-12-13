//! Fast zero-allocation analytic-AA scanline rasterizer for solid `SourceOver` path fills.
//!
//! Replaces `tiny-skia`'s 4× supersampled active-edge-table + per-call path/blitter heap
//! allocations for the 94%+ common case (solid `SourceOver` fills), using:
//! - Pre-flattened local-space closed polylines (`FlatPoly`, cached once in `CpuShapeCache`)
//!   with batched FMA affine transformation (auto-vectorized to AVX2/AVX-512/NEON) for draws
//!   with `max_scale <= 2.5`, falling back to dynamic screen-space Wang flattening above 2.5×.
//! - Exact signed trapezoid area accumulation with division-free single-row / single-column
//!   fast paths and per-row `[min_x, max_x]` dirty bounds.
//! - Const-generic `FillRule` + opaque `sa == 255` specialized span sweep with 8-wide zero
//!   skipping and 8-pixel (256-bit) opaque interior span fills.

use tiny_skia::{
    FillRule as SkiaFillRule, Mask, Path, PathSegment, PixmapMut, SpreadMode,
    Transform as SkiaTransform,
};

/// Number of premultiplied RGBA8 entries in [`GradientLut`] (2 KiB, L1-resident;
/// max quantization error <= 0.25/255).
pub(crate) const GRADIENT_LUT_LEN: usize = 512;

/// Pre-baked 512-entry premultiplied RGBA8 gradient lookup table for zero-allocation
/// scanline gradient fills.
#[derive(Debug, Clone)]
pub(crate) struct GradientLut {
    pub(crate) entries: [[u8; 4]; GRADIENT_LUT_LEN],
    /// `true` when every entry has `alpha == 255` (enables direct opaque interior stores).
    pub(crate) all_opaque: bool,
}

impl GradientLut {
    /// Builds a 512-entry premultiplied RGBA8 LUT from normalized stops `(pos in 0..=1, straight rgba8)`.
    pub(crate) fn from_stops(stops: &[(f32, [u8; 4])]) -> Self {
        let mut entries = [[0u8; 4]; GRADIENT_LUT_LEN];
        if stops.is_empty() {
            return Self {
                entries,
                all_opaque: false,
            };
        }

        let to_premul = |r: f32, g: f32, b: f32, a: f32| -> [u8; 4] {
            let a_u8 = (a + 0.5).clamp(0.0, 255.0) as u8;
            if a_u8 == 255 {
                [
                    (r + 0.5).clamp(0.0, 255.0) as u8,
                    (g + 0.5).clamp(0.0, 255.0) as u8,
                    (b + 0.5).clamp(0.0, 255.0) as u8,
                    255,
                ]
            } else if a_u8 == 0 {
                [0, 0, 0, 0]
            } else {
                let af = a * (1.0 / 255.0);
                [
                    (r * af + 0.5).clamp(0.0, 255.0) as u8,
                    (g * af + 0.5).clamp(0.0, 255.0) as u8,
                    (b * af + 0.5).clamp(0.0, 255.0) as u8,
                    a_u8,
                ]
            }
        };

        if stops.len() == 1 {
            let c = stops[0].1;
            let px = to_premul(c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32);
            entries.fill(px);
            return Self {
                entries,
                all_opaque: px[3] == 255,
            };
        }

        let mut all_opaque = true;
        let last_idx = stops.len() - 1;
        let inv_max = 1.0 / ((GRADIENT_LUT_LEN - 1) as f32);
        let mut seg = 0usize;

        for (i, slot) in entries.iter_mut().enumerate() {
            let t = (i as f32) * inv_max;
            let px = if t <= stops[0].0 {
                let c = stops[0].1;
                to_premul(c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32)
            } else if t >= stops[last_idx].0 {
                let c = stops[last_idx].1;
                to_premul(c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32)
            } else {
                while seg + 1 < last_idx && stops[seg + 1].0 <= t {
                    seg += 1;
                }
                let (p0, c0) = stops[seg];
                let (p1, c1) = stops[seg + 1];
                let span = p1 - p0;
                if span <= 1e-6 {
                    to_premul(c1[0] as f32, c1[1] as f32, c1[2] as f32, c1[3] as f32)
                } else {
                    let f = ((t - p0) / span).clamp(0.0, 1.0);
                    let r = c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f;
                    let g = c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f;
                    let b = c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f;
                    let a = c0[3] as f32 + (c1[3] as f32 - c0[3] as f32) * f;
                    to_premul(r, g, b, a)
                }
            };
            if px[3] != 255 {
                all_opaque = false;
            }
            *slot = px;
        }

        Self {
            entries,
            all_opaque,
        }
    }
}

/// Screen-space gradient parameters pre-inverted for zero-alloc scanline evaluation.
#[derive(Clone, Copy)]
pub(crate) enum GradientKind {
    Linear {
        dt_dx: f32,
        dt_dy: f32,
        t00: f32,
        spread: SpreadMode,
    },
    Radial {
        du_dx: f32,
        du_dy: f32,
        u00: f32,
        dv_dx: f32,
        dv_dy: f32,
        v00: f32,
        spread: SpreadMode,
    },
}

impl GradientKind {
    /// Builds screen-space linear gradient parameters for SWF gradient space `[-819.2, +819.2]`
    /// transformed by `total = ts.pre_concat(grad_matrix)`.
    #[inline]
    pub(crate) fn linear_from_inv(inv: SkiaTransform, spread: SpreadMode) -> Self {
        const INV_SPAN: f32 = 1.0 / 1638.4;
        Self::Linear {
            dt_dx: inv.sx * INV_SPAN,
            dt_dy: inv.kx * INV_SPAN,
            t00: (inv.tx + 819.2) * INV_SPAN,
            spread,
        }
    }

    /// Builds screen-space centered radial gradient parameters for SWF radius `819.2`
    /// transformed by `total = ts.pre_concat(grad_matrix)`.
    #[inline]
    pub(crate) fn radial_from_inv(inv: SkiaTransform, spread: SpreadMode) -> Self {
        const INV_R: f32 = 1.0 / 819.2;
        Self::Radial {
            du_dx: inv.sx * INV_R,
            du_dy: inv.kx * INV_R,
            u00: inv.tx * INV_R,
            dv_dx: inv.ky * INV_R,
            dv_dy: inv.sy * INV_R,
            v00: inv.ty * INV_R,
            spread,
        }
    }
}

#[inline(always)]
pub(crate) fn spread_t_scalar(t: f32, spread: SpreadMode) -> f32 {
    match spread {
        SpreadMode::Pad => t.clamp(0.0, 1.0),
        SpreadMode::Repeat => t - t.floor(),
        SpreadMode::Reflect => {
            let half = t * 0.5;
            let frac = (half - half.floor()) * 2.0;
            if frac > 1.0 { 2.0 - frac } else { frac }
        }
    }
}

#[inline(always)]
pub(crate) fn blend_premul_pixel_with_cov(dst: &mut [u8; 4], src: [u8; 4], cov: u32) {
    if cov == 0 {
        return;
    }
    let sa = u32::from(src[3]);
    if cov == 255 && sa == 255 {
        *dst = src;
        return;
    }
    let (sr, sg, sb, eff_a) = if cov == 255 {
        (u32::from(src[0]), u32::from(src[1]), u32::from(src[2]), sa)
    } else {
        (
            mul255(u32::from(src[0]), cov),
            mul255(u32::from(src[1]), cov),
            mul255(u32::from(src[2]), cov),
            mul255(sa, cov),
        )
    };
    let inv_a = 255 - eff_a;
    dst[0] = (sr + mul255(u32::from(dst[0]), inv_a)).min(255) as u8;
    dst[1] = (sg + mul255(u32::from(dst[1]), inv_a)).min(255) as u8;
    dst[2] = (sb + mul255(u32::from(dst[2]), inv_a)).min(255) as u8;
    dst[3] = (eff_a + mul255(u32::from(dst[3]), inv_a)).min(255) as u8;
}

/// Maximum coverage-delta buffer elements (`f32`) for single-pass rasterization (~192 KiB, L2-hot).
/// Paths whose tight clipped bbox exceeds this are processed in `STRIP_HEIGHT`-row strips.
const SINGLE_PASS_MAX_ELEMS: usize = 49_152;
const STRIP_HEIGHT: i32 = 32;

/// Squared max linear scale (`1.8² = 3.24`) up to which pre-flattened local polylines
/// (flattened at `0.15 px` local tolerance -> `<= 0.27 px` screen error at 1.8×) are reused.
const FLAT_POLY_MAX_SCALE_SQ: f32 = 3.24;

/// Pre-flattened closed contours of a `tiny_skia::Path` in shape-local pixel space (SoA layout
/// for auto-vectorized batched affine transformation at draw time).
#[derive(Debug, Clone)]
pub(crate) struct FlatPoly {
    xs: Box<[f32]>,
    ys: Box<[f32]>,
    /// Exclusive end index in `xs`/`ys` for each closed contour (every contour repeats its first
    /// vertex at the end, so segments are simply `i -> i + 1` for `i in start..end - 1`).
    contour_ends: Box<[u32]>,
}

impl FlatPoly {
    /// Pre-flattens `path` in local pixel space at `tol = 0.08 px` (`|dd| / 8 <= 0.08`).
    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut contour_ends = Vec::new();

        let mut start = (0.0f32, 0.0f32);
        let mut cur = (0.0f32, 0.0f32);
        let mut contour_start_idx = 0usize;
        let mut has_subpath = false;

        let finish_contour = |xs: &mut Vec<f32>,
                              ys: &mut Vec<f32>,
                              ends: &mut Vec<u32>,
                              contour_start: usize,
                              start_pt: (f32, f32),
                              cur_pt: (f32, f32)| {
            let len = xs.len();
            if len > contour_start + 1 {
                if cur_pt != start_pt {
                    xs.push(start_pt.0);
                    ys.push(start_pt.1);
                }
                ends.push(xs.len() as u32);
            } else {
                xs.truncate(contour_start);
                ys.truncate(contour_start);
            }
        };

        for seg in path.segments() {
            match seg {
                PathSegment::MoveTo(p) => {
                    if has_subpath {
                        finish_contour(
                            &mut xs,
                            &mut ys,
                            &mut contour_ends,
                            contour_start_idx,
                            start,
                            cur,
                        );
                    }
                    contour_start_idx = xs.len();
                    start = (p.x, p.y);
                    cur = start;
                    xs.push(p.x);
                    ys.push(p.y);
                    has_subpath = true;
                }
                PathSegment::LineTo(p) => {
                    let sp = (p.x, p.y);
                    if sp != cur {
                        xs.push(sp.0);
                        ys.push(sp.1);
                        cur = sp;
                    }
                }
                PathSegment::QuadTo(p1, p2) => {
                    let sp1 = (p1.x, p1.y);
                    let sp2 = (p2.x, p2.y);
                    flatten_quad_tol(cur, sp1, sp2, 0.15, |_, _, nx, ny| {
                        xs.push(nx);
                        ys.push(ny);
                    });
                    cur = sp2;
                }
                PathSegment::CubicTo(p1, p2, p3) => {
                    let sp1 = (p1.x, p1.y);
                    let sp2 = (p2.x, p2.y);
                    let sp3 = (p3.x, p3.y);
                    flatten_cubic_tol(cur, sp1, sp2, sp3, 0.15, |_, _, nx, ny| {
                        xs.push(nx);
                        ys.push(ny);
                    });
                    cur = sp3;
                }
                PathSegment::Close => {
                    if has_subpath {
                        finish_contour(
                            &mut xs,
                            &mut ys,
                            &mut contour_ends,
                            contour_start_idx,
                            start,
                            cur,
                        );
                        has_subpath = false;
                    }
                }
            }
        }
        if has_subpath {
            finish_contour(
                &mut xs,
                &mut ys,
                &mut contour_ends,
                contour_start_idx,
                start,
                cur,
            );
        }

        if contour_ends.is_empty() {
            return None;
        }
        Some(Self {
            xs: xs.into_boxed_slice(),
            ys: ys.into_boxed_slice(),
            contour_ends: contour_ends.into_boxed_slice(),
        })
    }
}

#[derive(Clone, Copy)]
struct ClippedSeg {
    ay: f32,
    by: f32,
    ax: f32,
    dx_dy: f32,
    dir: f32,
}

/// Reusable scratch buffers kept on `Cpu2dRenderBackend` so solid fills perform zero heap
/// allocations per path.
///
/// Invariant: `cov` is always all-zero between `fill_path_solid_aa` calls (every row sweep
/// resets every dirty cell in `[min_x..=max_x]` back to `0.0`).
#[derive(Default)]
pub(crate) struct SolidRasterScratch {
    cov: Vec<f32>,
    /// Per-row `(min_col, max_col)` inclusive dirty range in `[0..=rw]`.
    /// Empty row sentinel: `(u16::MAX, 0)`.
    row_bounds: Vec<(u16, u16)>,
    segs: Vec<ClippedSeg>,
    /// Reusable transformed vertex buffers for batched `FlatPoly` transforms.
    tx: Vec<f32>,
    ty: Vec<f32>,
}

impl SolidRasterScratch {
    pub(crate) fn clear(&mut self) {
        self.cov.clear();
        self.cov.shrink_to_fit();
        self.row_bounds.clear();
        self.row_bounds.shrink_to_fit();
        self.segs.clear();
        self.segs.shrink_to_fit();
        self.tx.clear();
        self.tx.shrink_to_fit();
        self.ty.clear();
        self.ty.shrink_to_fit();
    }

    #[inline]
    fn prepare_band(&mut self, elems: usize, rows: usize) {
        if self.cov.len() < elems {
            self.cov.resize(elems, 0.0);
        }
        self.row_bounds.clear();
        self.row_bounds.resize(rows, (u16::MAX, 0));
    }

    #[inline]
    fn transform_poly(&mut self, poly: &FlatPoly, ts: SkiaTransform) -> (f32, f32, f32, f32) {
        let n = poly.xs.len();
        self.tx.resize(n, 0.0);
        self.ty.resize(n, 0.0);
        crate::solid_aa_simd::transform_poly_simd(
            &poly.xs[..n],
            &poly.ys[..n],
            &mut self.tx[..n],
            &mut self.ty[..n],
            ts,
        )
    }
}

#[inline(always)]
fn map_pt(x: f32, y: f32, ts: SkiaTransform) -> (f32, f32) {
    (ts.sx * x + ts.kx * y + ts.tx, ts.ky * x + ts.sy * y + ts.ty)
}

#[inline(always)]
pub(crate) fn mul255(a: u32, b: u32) -> u32 {
    ((a * b + 128) * 257) >> 16
}

#[inline(always)]
fn mark_row_cols(rb: &mut (u16, u16), c0: usize, c1: usize) {
    let lo = c0 as u16;
    let hi = c1 as u16;
    if lo < rb.0 {
        rb.0 = lo;
    }
    if hi > rb.1 {
        rb.1 = hi;
    }
}

/// Fast unclipped row-span accumulator when `lx >= fx0 && rx <= fx1 && clip_x0 >= 0` is
/// guaranteed (the ~95% common case for shapes inside the viewport). Zero horizontal clip
/// branches and uses integer truncation (`lx as i32`) since `lx >= 0.0`.
#[inline(always)]
fn add_row_span_unclipped(
    lx: f32,
    rx: f32,
    sy: f32,
    sy_per_x_pre: Option<f32>,
    clip_x0: i32,
    cov_row: &mut [f32],
    rb: &mut (u16, u16),
) {
    let rw = cov_row.len() - 1;
    let cx0 = lx as i32;
    let c = (cx0 - clip_x0) as usize;
    if c >= rw {
        return;
    }
    let next_edge = (cx0 + 1) as f32;
    if rx <= next_edge {
        let area = sy * (next_edge - 0.5 * (lx + rx));
        cov_row[c] += area;
        cov_row[c + 1] += sy - area;
        mark_row_cols(rb, c, c + 1);
        return;
    }

    let sy_per_x = sy_per_x_pre.unwrap_or_else(|| sy / (rx - lx));
    let next_edge2 = (cx0 + 2) as f32;
    if rx <= next_edge2 && c + 2 < cov_row.len() {
        let dx0 = next_edge - lx;
        let sy0 = sy_per_x * dx0;
        let area0 = sy0 * (0.5 * dx0);
        let sy1 = sy - sy0;
        let area1 = sy1 * (next_edge2 - 0.5 * (next_edge + rx));
        cov_row[c] += area0;
        cov_row[c + 1] += (sy0 - area0) + area1;
        cov_row[c + 2] += sy1 - area1;
        mark_row_cols(rb, c, c + 2);
        return;
    }

    let cx_end = ((rx.ceil() as i32) - 1).min(clip_x0 + (rw as i32) - 1);
    if cx0 <= cx_end {
        let c_last = (cx_end - clip_x0) as usize + 1;
        mark_row_cols(rb, c, c_last);
        for cx in cx0..=cx_end {
            let cx_f = cx as f32;
            let px0 = lx.max(cx_f);
            let px1 = rx.min(cx_f + 1.0);
            let piece_dx = px1 - px0;
            if piece_dx <= 0.0 {
                continue;
            }
            let piece_sy = sy_per_x * piece_dx;
            let area = piece_sy * ((cx_f + 1.0) - 0.5 * (px0 + px1));
            let col = (cx - clip_x0) as usize;
            if col < rw {
                cov_row[col] += area;
                cov_row[col + 1] += piece_sy - area;
            }
        }
    }
}

/// Fast-path line rasterizer when the entire path lies strictly inside `[clip_x0..clip_x1] × [band_y0..band_y1]`
/// (with `clip_x0 >= 0, band_y0 >= 0`): skips all viewport/band clipping branches and uses fast
/// non-negative truncation (`as i32`) plus inline 1-row and 2-row fast paths.
#[inline]
#[expect(clippy::too_many_arguments)]
fn rasterize_line_unclipped(
    ax_in: f32,
    ay_in: f32,
    bx_in: f32,
    by_in: f32,
    clip_x0: i32,
    band_y0: i32,
    rh: usize,
    stride: usize,
    cov: &mut [f32],
    row_bounds: &mut [(u16, u16)],
) {
    if ay_in == by_in {
        return;
    }
    let going_down = ay_in < by_in;
    let dir = if going_down { 1.0f32 } else { -1.0f32 };
    let (ax, ay, bx, by) = if going_down {
        (ax_in, ay_in, bx_in, by_in)
    } else {
        (bx_in, by_in, ax_in, ay_in)
    };
    let dy_total = by - ay;
    if dy_total < 1e-6 {
        return;
    }

    let iy0 = ay as i32;
    let r0 = (iy0 - band_y0) as usize;
    if r0 >= rh {
        return;
    }
    let next_y = (iy0 + 1) as f32;
    if by <= next_y {
        // Single-row segment (zero divisions!).
        let lx = ax.min(bx);
        let rx = ax.max(bx);
        let row_off = r0 * stride;
        add_row_span_unclipped(
            lx,
            rx,
            dir * dy_total,
            None,
            clip_x0,
            &mut cov[row_off..row_off + stride],
            &mut row_bounds[r0],
        );
        return;
    }

    let dx_dy = (bx - ax) / dy_total;
    if !dx_dy.is_finite() {
        return;
    }

    let dy0 = next_y - ay;
    let mut cur_x = ax + dy0 * dx_dy;
    let mut row_off = r0 * stride;
    {
        let lx = ax.min(cur_x);
        let rx = ax.max(cur_x);
        add_row_span_unclipped(
            lx,
            rx,
            dir * dy0,
            None,
            clip_x0,
            &mut cov[row_off..row_off + stride],
            &mut row_bounds[r0],
        );
    }

    // Fast 2-row segment check (~35% of short Flash curve chords).
    let next_y2 = (iy0 + 2) as f32;
    if by <= next_y2 {
        let r1 = r0 + 1;
        if r1 < rh {
            row_off += stride;
            let dy1 = by - next_y;
            let lx = cur_x.min(bx);
            let rx = cur_x.max(bx);
            add_row_span_unclipped(
                lx,
                rx,
                dir * dy1,
                None,
                clip_x0,
                &mut cov[row_off..row_off + stride],
                &mut row_bounds[r1],
            );
        }
        return;
    }

    let iy_end = (by.ceil() as i32).min(band_y0 + (rh as i32));
    let mid_end = iy_end - 1;
    let abs_dx_dy = dx_dy.abs();
    let sy_per_x = if mid_end > iy0 + 1 && abs_dx_dy > 0.25 {
        Some(dir / abs_dx_dy)
    } else {
        None
    };
    let going_right = dx_dy >= 0.0;
    let mut r = r0 + 1;
    for _iy in (iy0 + 1)..mid_end {
        row_off += stride;
        let next_x = cur_x + dx_dy;
        let (lx, rx) = if going_right {
            (cur_x, next_x)
        } else {
            (next_x, cur_x)
        };
        cur_x = next_x;
        add_row_span_unclipped(
            lx,
            rx,
            dir,
            sy_per_x,
            clip_x0,
            &mut cov[row_off..row_off + stride],
            &mut row_bounds[r],
        );
        r += 1;
    }

    if mid_end > iy0 && mid_end < band_y0 + (rh as i32) {
        let dy_last = by - (mid_end as f32);
        if dy_last > 0.0 {
            row_off += stride;
            let next_x = cur_x + dy_last * dx_dy;
            let lx = cur_x.min(next_x);
            let rx = cur_x.max(next_x);
            add_row_span_unclipped(
                lx,
                rx,
                dir * dy_last,
                sy_per_x,
                clip_x0,
                &mut cov[row_off..row_off + stride],
                &mut row_bounds[r],
            );
        }
    }
}

/// Accumulates exact signed trapezoid area of a single sub-row `[lx, rx]` with signed height `sy`
/// into `cov_row` (`len == rw + 1`) and updates `rb` dirty bounds.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn add_row_span(
    lx: f32,
    rx: f32,
    sy: f32,
    sy_per_x_pre: Option<f32>,
    clip_x0: i32,
    clip_x1: i32,
    fx0: f32,
    fx1: f32,
    cov_row: &mut [f32],
    rb: &mut (u16, u16),
) {
    if lx >= fx1 {
        return;
    }
    if rx <= fx0 {
        cov_row[0] += sy;
        mark_row_cols(rb, 0, 0);
        return;
    }

    let cx0 = lx.floor() as i32;
    let next_edge = (cx0 + 1) as f32;
    if rx <= next_edge {
        // Fast path: entire row piece lies within a single pixel column `cx0` (zero divisions).
        if cx0 >= clip_x0 && cx0 < clip_x1 {
            let c = (cx0 - clip_x0) as usize;
            let area = sy * (next_edge - 0.5 * (lx + rx));
            cov_row[c] += area;
            cov_row[c + 1] += sy - area;
            mark_row_cols(rb, c, c + 1);
        }
        return;
    }

    let sy_per_x = sy_per_x_pre.unwrap_or_else(|| sy / (rx - lx));

    // Fast 2-column crossing (`cx0` and `cx0 + 1`, common for ~45° edges).
    let next_edge2 = (cx0 + 2) as f32;
    if rx <= next_edge2 && lx >= fx0 && cx0 + 1 < clip_x1 {
        let c = (cx0 - clip_x0) as usize;
        let dx0 = next_edge - lx;
        let sy0 = sy_per_x * dx0;
        let area0 = sy0 * (0.5 * dx0);
        let sy1 = sy - sy0;
        let area1 = sy1 * (next_edge2 - 0.5 * (next_edge + rx));
        cov_row[c] += area0;
        cov_row[c + 1] += (sy0 - area0) + area1;
        cov_row[c + 2] += sy1 - area1;
        mark_row_cols(rb, c, c + 2);
        return;
    }

    // General multi-column diagonal piece: split at integer x boundaries.
    if lx < fx0 {
        let left_dx = rx.min(fx0) - lx;
        cov_row[0] += sy_per_x * left_dx;
        mark_row_cols(rb, 0, 0);
    }

    let cx_start = cx0.max(clip_x0);
    let cx_end = ((rx.ceil() as i32) - 1).min(clip_x1 - 1);
    if cx_start <= cx_end {
        let c_first = (cx_start - clip_x0) as usize;
        let c_last = (cx_end - clip_x0) as usize + 1;
        mark_row_cols(rb, c_first, c_last);
        for cx in cx_start..=cx_end {
            let cx_f = cx as f32;
            let px0 = lx.max(cx_f);
            let px1 = rx.min(cx_f + 1.0);
            let piece_dx = px1 - px0;
            if piece_dx <= 0.0 {
                continue;
            }
            let piece_sy = sy_per_x * piece_dx;
            let area = piece_sy * ((cx_f + 1.0) - 0.5 * (px0 + px1));
            let c = (cx - clip_x0) as usize;
            cov_row[c] += area;
            cov_row[c + 1] += piece_sy - area;
        }
    }
}

/// Accumulates exact signed trapezoid area of a single line segment `(ax, ay) -> (bx, by)`
/// into `cov` for the vertical band `[band_y0, band_y1)` and horizontal clip `[clip_x0, clip_x1)`.
#[inline]
#[expect(clippy::too_many_arguments)]
fn rasterize_line_into_band(
    mut ax: f32,
    mut ay: f32,
    mut bx: f32,
    mut by: f32,
    clip_x0: i32,
    clip_x1: i32,
    band_y0: i32,
    band_y1: i32,
    stride: usize,
    cov: &mut [f32],
    row_bounds: &mut [(u16, u16)],
) {
    if ay == by {
        return;
    }
    let dir = if ay < by {
        1.0f32
    } else {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut ay, &mut by);
        -1.0f32
    };

    let fy0 = band_y0 as f32;
    let fy1 = band_y1 as f32;
    if by <= fy0 || ay >= fy1 {
        return;
    }

    let dy_total = by - ay;
    if dy_total < 1e-6 {
        return;
    }

    // Division-free fast path when the entire segment lies inside a single pixel row.
    let iy0 = ay.floor() as i32;
    if ay >= fy0 && by <= fy1 && by <= (iy0 + 1) as f32 && iy0 >= band_y0 && iy0 < band_y1 {
        let (lx, rx) = if ax <= bx { (ax, bx) } else { (bx, ax) };
        let row_idx = (iy0 - band_y0) as usize;
        let row_off = row_idx * stride;
        add_row_span(
            lx,
            rx,
            dir * dy_total,
            None,
            clip_x0,
            clip_x1,
            clip_x0 as f32,
            clip_x1 as f32,
            &mut cov[row_off..row_off + stride],
            &mut row_bounds[row_idx],
        );
        return;
    }

    let dx_dy = (bx - ax) / dy_total;
    if !dx_dy.is_finite() {
        return;
    }
    if ay < fy0 {
        ax += (fy0 - ay) * dx_dy;
        ay = fy0;
    }
    if by > fy1 {
        by = fy1;
    }

    rasterize_clipped_seg_into_band(
        ClippedSeg {
            ay,
            by,
            ax,
            dx_dy,
            dir,
        },
        clip_x0,
        clip_x1,
        band_y0,
        band_y1,
        stride,
        cov,
        row_bounds,
    );
}

#[inline]
#[expect(clippy::too_many_arguments)]
fn rasterize_clipped_seg_into_band(
    seg: ClippedSeg,
    clip_x0: i32,
    clip_x1: i32,
    band_y0: i32,
    band_y1: i32,
    stride: usize,
    cov: &mut [f32],
    row_bounds: &mut [(u16, u16)],
) {
    let fy0 = band_y0 as f32;
    let fy1 = band_y1 as f32;
    if seg.by <= fy0 || seg.ay >= fy1 {
        return;
    }

    let mut ay = seg.ay;
    let mut ax = seg.ax;
    let by = seg.by.min(fy1);
    if ay < fy0 {
        ax += (fy0 - ay) * seg.dx_dy;
        ay = fy0;
    }

    let iy_start = (ay.floor() as i32).max(band_y0);
    let iy_end = (by.ceil() as i32).min(band_y1);
    if iy_start >= iy_end {
        return;
    }

    let fx0 = clip_x0 as f32;
    let fx1 = clip_x1 as f32;
    let dx_dy = seg.dx_dy;
    let dir = seg.dir;
    let abs_dx_dy = dx_dy.abs();
    let sy_per_x = if abs_dx_dy > 1e-9 {
        Some(dir / abs_dx_dy)
    } else {
        Some(0.0)
    };

    let mut cur_x = ax;

    // 1. First (possibly partial) row `iy_start`.
    {
        let row_top = (iy_start as f32).max(ay);
        let row_bot = ((iy_start + 1) as f32).min(by);
        let dy = row_bot - row_top;
        if dy > 0.0 {
            let next_x = cur_x + dy * dx_dy;
            let (lx, rx) = if cur_x <= next_x {
                (cur_x, next_x)
            } else {
                (next_x, cur_x)
            };
            cur_x = next_x;
            let row_idx = (iy_start - band_y0) as usize;
            let row_off = row_idx * stride;
            add_row_span(
                lx,
                rx,
                dir * dy,
                sy_per_x,
                clip_x0,
                clip_x1,
                fx0,
                fx1,
                &mut cov[row_off..row_off + stride],
                &mut row_bounds[row_idx],
            );
        }
    }

    if iy_start + 1 >= iy_end {
        return;
    }

    // 2. Full-height interior rows (`dy == 1.0`, `sy == dir`).
    let mid_end = iy_end - 1;
    let going_right = dx_dy >= 0.0;
    for iy in (iy_start + 1)..mid_end {
        let next_x = cur_x + dx_dy;
        let (lx, rx) = if going_right {
            (cur_x, next_x)
        } else {
            (next_x, cur_x)
        };
        cur_x = next_x;
        let row_idx = (iy - band_y0) as usize;
        let row_off = row_idx * stride;
        add_row_span(
            lx,
            rx,
            dir,
            sy_per_x,
            clip_x0,
            clip_x1,
            fx0,
            fx1,
            &mut cov[row_off..row_off + stride],
            &mut row_bounds[row_idx],
        );
    }

    // 3. Final (possibly partial) row `iy_end - 1`.
    {
        let iy = mid_end;
        let row_top = iy as f32;
        let row_bot = ((iy + 1) as f32).min(by);
        let dy = row_bot - row_top;
        if dy > 0.0 {
            let next_x = cur_x + dy * dx_dy;
            let (lx, rx) = if cur_x <= next_x {
                (cur_x, next_x)
            } else {
                (next_x, cur_x)
            };
            let row_idx = (iy - band_y0) as usize;
            let row_off = row_idx * stride;
            add_row_span(
                lx,
                rx,
                dir * dy,
                sy_per_x,
                clip_x0,
                clip_x1,
                fx0,
                fx1,
                &mut cov[row_off..row_off + stride],
                &mut row_bounds[row_idx],
            );
        }
    }
}

/// Flattens a quadratic Bezier `(p0, p1, p2)` via Wang's formula at tolerance `tol` pixels.
#[inline]
fn flatten_quad_tol(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    tol: f32,
    mut emit: impl FnMut(f32, f32, f32, f32),
) {
    let ddx = p0.0 - 2.0 * p1.0 + p2.0;
    let ddy = p0.1 - 2.0 * p1.1 + p2.1;
    let d2 = ddx * ddx + ddy * ddy;
    let eight_tol = 8.0 * tol;
    if d2 <= eight_tol * eight_tol {
        emit(p0.0, p0.1, p2.0, p2.1);
        return;
    }
    let n = ((d2.sqrt() / eight_tol).sqrt().ceil() as u32).clamp(2, 64);
    let inv_n = 1.0 / (n as f32);
    let inv_n2 = inv_n * inv_n;

    let ax = ddx * inv_n2;
    let ay = ddy * inv_n2;
    let bx = 2.0 * (p1.0 - p0.0) * inv_n;
    let by = 2.0 * (p1.1 - p0.1) * inv_n;

    let mut step_x = bx + ax;
    let mut step_y = by + ay;
    let dd_x = 2.0 * ax;
    let dd_y = 2.0 * ay;

    let mut cx = p0.0;
    let mut cy = p0.1;
    for _ in 1..n {
        let nx = cx + step_x;
        let ny = cy + step_y;
        emit(cx, cy, nx, ny);
        cx = nx;
        cy = ny;
        step_x += dd_x;
        step_y += dd_y;
    }
    emit(cx, cy, p2.0, p2.1);
}

/// Flattens a cubic Bezier `(p0, p1, p2, p3)` via Wang's formula at tolerance `tol` pixels.
#[inline]
fn flatten_cubic_tol(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    tol: f32,
    mut emit: impl FnMut(f32, f32, f32, f32),
) {
    let d0x = p0.0 - 2.0 * p1.0 + p2.0;
    let d0y = p0.1 - 2.0 * p1.1 + p2.1;
    let d1x = p1.0 - 2.0 * p2.0 + p3.0;
    let d1y = p1.1 - 2.0 * p2.1 + p3.1;
    let m2 = (d0x * d0x + d0y * d0y).max(d1x * d1x + d1y * d1y);
    let factor = 0.75 / tol;
    let n = if m2 * factor * factor <= 1.0 {
        1u32
    } else {
        ((factor * m2.sqrt()).sqrt().ceil() as u32).clamp(2, 64)
    };
    if n == 1 {
        emit(p0.0, p0.1, p3.0, p3.1);
        return;
    }

    let inv_n = 1.0 / (n as f32);
    let mut cx = p0.0;
    let mut cy = p0.1;
    for k in 1..n {
        let t = (k as f32) * inv_n;
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let w0 = mt2 * mt;
        let w1 = 3.0 * mt2 * t;
        let w2 = 3.0 * mt * t2;
        let w3 = t2 * t;
        let nx = w0 * p0.0 + w1 * p1.0 + w2 * p2.0 + w3 * p3.0;
        let ny = w0 * p0.1 + w1 * p1.1 + w2 * p2.1 + w3 * p3.1;
        emit(cx, cy, nx, ny);
        cx = nx;
        cy = ny;
    }
    emit(cx, cy, p3.0, p3.1);
}

#[inline]
fn walk_path_segments(path: &Path, ts: SkiaTransform, mut emit: impl FnMut(f32, f32, f32, f32)) {
    let mut start = (0.0f32, 0.0f32);
    let mut cur = (0.0f32, 0.0f32);
    let mut has_subpath = false;

    for seg in path.segments() {
        match seg {
            PathSegment::MoveTo(p) => {
                if has_subpath && cur != start {
                    emit(cur.0, cur.1, start.0, start.1);
                }
                let sp = map_pt(p.x, p.y, ts);
                start = sp;
                cur = sp;
                has_subpath = true;
            }
            PathSegment::LineTo(p) => {
                let sp = map_pt(p.x, p.y, ts);
                emit(cur.0, cur.1, sp.0, sp.1);
                cur = sp;
            }
            PathSegment::QuadTo(p1, p2) => {
                let sp1 = map_pt(p1.x, p1.y, ts);
                let sp2 = map_pt(p2.x, p2.y, ts);
                flatten_quad_tol(cur, sp1, sp2, 0.125, &mut emit);
                cur = sp2;
            }
            PathSegment::CubicTo(p1, p2, p3) => {
                let sp1 = map_pt(p1.x, p1.y, ts);
                let sp2 = map_pt(p2.x, p2.y, ts);
                let sp3 = map_pt(p3.x, p3.y, ts);
                flatten_cubic_tol(cur, sp1, sp2, sp3, 0.125, &mut emit);
                cur = sp3;
            }
            PathSegment::Close => {
                if has_subpath && cur != start {
                    emit(cur.0, cur.1, start.0, start.1);
                }
                cur = start;
            }
        }
    }
    if has_subpath && cur != start {
        emit(cur.0, cur.1, start.0, start.1);
    }
}

#[inline(always)]
pub(crate) fn coverage_u8_const<const EVEN_ODD: bool>(acc: f32) -> u32 {
    let cov = if EVEN_ODD {
        let t = acc.abs();
        let m = t - 2.0 * ((0.5 * t) as i32 as f32);
        if m > 1.0 { 2.0 - m } else { m }
    } else {
        acc.abs().min(1.0)
    };
    (cov * 255.0 + 0.5) as u32
}

/// Advances `c` past consecutive `0.0` deltas in `cov_row[..end]`, checking 8 floats at a time.
#[inline(always)]
pub(crate) fn skip_zero_deltas(cov_row: &[f32], mut c: usize, end: usize) -> usize {
    while c + 8 <= end {
        let bits = cov_row[c].to_bits()
            | cov_row[c + 1].to_bits()
            | cov_row[c + 2].to_bits()
            | cov_row[c + 3].to_bits()
            | cov_row[c + 4].to_bits()
            | cov_row[c + 5].to_bits()
            | cov_row[c + 6].to_bits()
            | cov_row[c + 7].to_bits();
        if bits != 0 {
            break;
        }
        c += 8;
    }
    while c < end && cov_row[c].to_bits() == 0 {
        c += 1;
    }
    c
}

#[inline(always)]
fn fill_opaque_span(dst_pixels: &mut [[u8; 4]], opaque_px: [u8; 4]) {
    let oct = [opaque_px; 8];
    let (chunks, rem) = dst_pixels.as_chunks_mut::<8>();
    for chunk in chunks {
        *chunk = oct;
    }
    for px in rem {
        *px = opaque_px;
    }
}

#[inline(always)]
pub(crate) fn blend_span_opaque(
    dst_pixels: &mut [[u8; 4]],
    opaque_px: [u8; 4],
    pr: u32,
    pg: u32,
    pb: u32,
    cov_u8: u32,
) {
    if cov_u8 == 0 {
        return;
    }
    if cov_u8 == 255 {
        fill_opaque_span(dst_pixels, opaque_px);
        return;
    }
    let sr = mul255(pr, cov_u8);
    let sg = mul255(pg, cov_u8);
    let sb = mul255(pb, cov_u8);
    let inv_a = 255 - cov_u8;
    for px in dst_pixels {
        px[0] = (sr + mul255(u32::from(px[0]), inv_a)).min(255) as u8;
        px[1] = (sg + mul255(u32::from(px[1]), inv_a)).min(255) as u8;
        px[2] = (sb + mul255(u32::from(px[2]), inv_a)).min(255) as u8;
        px[3] = (cov_u8 + mul255(u32::from(px[3]), inv_a)).min(255) as u8;
    }
}

#[inline(always)]
pub(crate) fn blend_span_translucent(
    dst_pixels: &mut [[u8; 4]],
    pr: u32,
    pg: u32,
    pb: u32,
    sa: u32,
    cov_u8: u32,
) {
    if cov_u8 == 0 {
        return;
    }
    let (sr, sg, sb, eff_a) = if cov_u8 == 255 {
        (pr, pg, pb, sa)
    } else {
        (
            mul255(pr, cov_u8),
            mul255(pg, cov_u8),
            mul255(pb, cov_u8),
            mul255(sa, cov_u8),
        )
    };
    let inv_a = 255 - eff_a;
    for px in dst_pixels {
        px[0] = (sr + mul255(u32::from(px[0]), inv_a)).min(255) as u8;
        px[1] = (sg + mul255(u32::from(px[1]), inv_a)).min(255) as u8;
        px[2] = (sb + mul255(u32::from(px[2]), inv_a)).min(255) as u8;
        px[3] = (eff_a + mul255(u32::from(px[3]), inv_a)).min(255) as u8;
    }
}

#[inline(always)]
fn blend_pixel_premul(dst: &mut [u8; 4], pr: u32, pg: u32, pb: u32, sa: u32, cov: u32) {
    if cov == 0 {
        return;
    }
    if cov == 255 && sa == 255 {
        *dst = [pr as u8, pg as u8, pb as u8, 255];
        return;
    }
    let (sr, sg, sb, eff_a) = if cov == 255 {
        (pr, pg, pb, sa)
    } else if sa == 255 {
        (mul255(pr, cov), mul255(pg, cov), mul255(pb, cov), cov)
    } else {
        (
            mul255(pr, cov),
            mul255(pg, cov),
            mul255(pb, cov),
            mul255(sa, cov),
        )
    };
    let inv_a = 255 - eff_a;
    dst[0] = (sr + mul255(u32::from(dst[0]), inv_a)).min(255) as u8;
    dst[1] = (sg + mul255(u32::from(dst[1]), inv_a)).min(255) as u8;
    dst[2] = (sb + mul255(u32::from(dst[2]), inv_a)).min(255) as u8;
    dst[3] = (eff_a + mul255(u32::from(dst[3]), inv_a)).min(255) as u8;
}

#[inline(always)]
pub(crate) fn blend_span_masked(
    dst_pixels: &mut [[u8; 4]],
    mask_row: &[u8],
    pr: u32,
    pg: u32,
    pb: u32,
    sa: u32,
    cov_u8: u32,
) {
    if cov_u8 == 0 {
        return;
    }
    for (px, &m_byte) in dst_pixels.iter_mut().zip(mask_row.iter()) {
        let m = u32::from(m_byte);
        if m == 0 {
            continue;
        }
        let eff_cov = if m == 255 {
            cov_u8
        } else if cov_u8 == 255 {
            m
        } else {
            mul255(cov_u8, m)
        };
        blend_pixel_premul(px, pr, pg, pb, sa, eff_cov);
    }
}

/// Sweeps a rasterized coverage-delta band `[band_y0, band_y1)` × `[clip_x0, clip_x1)`,
/// dispatching to SIMD (AVX-512 / AVX2 / NEON) or scalar const-specialized loops.
#[expect(clippy::too_many_arguments)]
fn sweep_band(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rule: SkiaFillRule,
    rgba: [u8; 4],
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
) {
    use crate::solid_aa_simd::{sweep_band_masked_dispatch, sweep_band_unmasked_dispatch};
    match (mask, rule, rgba[3] == 255) {
        (None, SkiaFillRule::Winding, true) => sweep_band_unmasked_dispatch::<false, true>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
        ),
        (None, SkiaFillRule::EvenOdd, true) => sweep_band_unmasked_dispatch::<true, true>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
        ),
        (None, SkiaFillRule::Winding, false) => sweep_band_unmasked_dispatch::<false, false>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
        ),
        (None, SkiaFillRule::EvenOdd, false) => sweep_band_unmasked_dispatch::<true, false>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
        ),
        (Some(m), SkiaFillRule::Winding, _) => sweep_band_masked_dispatch::<false>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, m, target,
        ),
        (Some(m), SkiaFillRule::EvenOdd, _) => sweep_band_masked_dispatch::<true>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, m, target,
        ),
    }
}

#[inline]
fn push_clipped_seg(
    mut ax: f32,
    mut ay: f32,
    mut bx: f32,
    mut by: f32,
    fy0: f32,
    fy1: f32,
    segs: &mut Vec<ClippedSeg>,
) {
    if ay == by {
        return;
    }
    let dir = if ay < by {
        1.0f32
    } else {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut ay, &mut by);
        -1.0f32
    };
    if by <= fy0 || ay >= fy1 {
        return;
    }
    let dy_total = by - ay;
    if dy_total < 1e-6 {
        return;
    }
    let dx_dy = (bx - ax) / dy_total;
    if !dx_dy.is_finite() {
        return;
    }
    if ay < fy0 {
        ax += (fy0 - ay) * dx_dy;
        ay = fy0;
    }
    if by > fy1 {
        by = fy1;
    }
    segs.push(ClippedSeg {
        ay,
        by,
        ax,
        dx_dy,
        dir,
    });
}

/// Shared rasterization driver for both solid and gradient `SourceOver` analytic-AA fills.
#[inline]
fn rasterize_and_sweep(
    path: &Path,
    flat_poly: Option<&FlatPoly>,
    ts: SkiaTransform,
    clip_aabb: (f32, f32, f32, f32),
    target: &mut PixmapMut<'_>,
    scratch: &mut SolidRasterScratch,
    mut on_band: impl FnMut(&mut [f32], &[(u16, u16)], usize, i32, usize, i32, i32, &mut PixmapMut<'_>),
) {
    let w = target.width() as i32;
    let h = target.height() as i32;
    let x0 = (clip_aabb.0.floor() as i32).clamp(0, w);
    let y0 = (clip_aabb.1.floor() as i32).clamp(0, h);
    let x1 = (clip_aabb.2.ceil() as i32).clamp(0, w);
    let y1 = (clip_aabb.3.ceil() as i32).clamp(0, h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let max_scale_sq = (ts.sx * ts.sx + ts.ky * ts.ky).max(ts.kx * ts.kx + ts.sy * ts.sy);
    let use_poly = flat_poly.filter(|_| max_scale_sq <= FLAT_POLY_MAX_SCALE_SQ);

    // For `FlatPoly`, transform vertices up front and compute tight screen-space bounds in the
    // same register pass (shrinking the coverage buffer for rotated shapes and avoiding a second
    // bounds scan).
    let poly_bounds = if let Some(poly) = use_poly {
        let bounds = scratch.transform_poly(poly, ts);
        let px0 = (bounds.0.floor() as i32).clamp(0, w);
        let py0 = (bounds.1.floor() as i32).clamp(0, h);
        let px1 = (bounds.2.ceil() as i32).clamp(0, w);
        let py1 = (bounds.3.ceil() as i32).clamp(0, h);
        if px0 >= px1 || py0 >= py1 {
            return;
        }
        Some((bounds, px0.max(x0), py0.max(y0), px1.min(x1), py1.min(y1)))
    } else {
        None
    };

    let (x0, y0, x1, y1, poly_raw_bounds) = if let Some((raw, px0, py0, px1, py1)) = poly_bounds {
        if px0 >= px1 || py0 >= py1 {
            return;
        }
        (px0, py0, px1, py1, Some(raw))
    } else {
        (x0, y0, x1, y1, None)
    };

    let rw = (x1 - x0) as usize;
    let rh = (y1 - y0) as usize;
    let stride = rw + 1;

    if stride * rh <= SINGLE_PASS_MAX_ELEMS {
        let needed = stride * rh;
        scratch.prepare_band(needed, rh);
        if let Some(poly) = use_poly
            && let Some((min_x, min_y, max_x, max_y)) = poly_raw_bounds
        {
            let tx = &scratch.tx[..poly.xs.len()];
            let ty = &scratch.ty[..poly.ys.len()];
            let (fx0, fy0, fx1, fy1) = (x0 as f32, y0 as f32, x1 as f32, y1 as f32);
            let fully_inside = min_x >= fx0 && max_x <= fx1 && min_y >= fy0 && max_y <= fy1;

            let cov = &mut scratch.cov[..needed];
            let row_bounds = &mut scratch.row_bounds[..rh];
            let mut start = 0usize;
            if fully_inside {
                for &end_u32 in &poly.contour_ends {
                    let end = end_u32 as usize;
                    for i in start..end.saturating_sub(1) {
                        rasterize_line_unclipped(
                            tx[i],
                            ty[i],
                            tx[i + 1],
                            ty[i + 1],
                            x0,
                            y0,
                            rh,
                            stride,
                            cov,
                            row_bounds,
                        );
                    }
                    start = end;
                }
            } else {
                for &end_u32 in &poly.contour_ends {
                    let end = end_u32 as usize;
                    for i in start..end.saturating_sub(1) {
                        rasterize_line_into_band(
                            tx[i],
                            ty[i],
                            tx[i + 1],
                            ty[i + 1],
                            x0,
                            x1,
                            y0,
                            y1,
                            stride,
                            cov,
                            row_bounds,
                        );
                    }
                    start = end;
                }
            }
        } else {
            let cov = &mut scratch.cov[..needed];
            let row_bounds = &mut scratch.row_bounds[..rh];
            walk_path_segments(path, ts, |ax, ay, bx, by| {
                rasterize_line_into_band(ax, ay, bx, by, x0, x1, y0, y1, stride, cov, row_bounds);
            });
        }
        let cov = &mut scratch.cov[..needed];
        let row_bounds = &scratch.row_bounds[..rh];
        on_band(cov, row_bounds, stride, x0, rw, y0, y1, target);
    } else {
        // Large path: emit clipped segments once into reusable buffer, then rasterize in L2-hot strips.
        scratch.segs.clear();
        let fy0 = y0 as f32;
        let fy1 = y1 as f32;
        if let Some(poly) = use_poly {
            let tx = &scratch.tx[..poly.xs.len()];
            let ty = &scratch.ty[..poly.ys.len()];
            let mut start = 0usize;
            for &end_u32 in &poly.contour_ends {
                let end = end_u32 as usize;
                for i in start..end.saturating_sub(1) {
                    push_clipped_seg(
                        tx[i],
                        ty[i],
                        tx[i + 1],
                        ty[i + 1],
                        fy0,
                        fy1,
                        &mut scratch.segs,
                    );
                }
                start = end;
            }
        } else {
            walk_path_segments(path, ts, |ax, ay, bx, by| {
                push_clipped_seg(ax, ay, bx, by, fy0, fy1, &mut scratch.segs);
            });
        }

        let strip_h = STRIP_HEIGHT.min(y1 - y0).max(1);
        let needed = stride * (strip_h as usize);
        let mut band_y0 = y0;
        while band_y0 < y1 {
            let band_y1 = (band_y0 + strip_h).min(y1);
            let band_rows = (band_y1 - band_y0) as usize;
            let band_elems = stride * band_rows;
            scratch.prepare_band(needed, band_rows);
            let cov = &mut scratch.cov[..band_elems];
            let row_bounds = &mut scratch.row_bounds[..band_rows];
            for &seg in &scratch.segs {
                rasterize_clipped_seg_into_band(
                    seg, x0, x1, band_y0, band_y1, stride, cov, row_bounds,
                );
            }
            on_band(cov, row_bounds, stride, x0, rw, band_y0, band_y1, target);
            band_y0 = band_y1;
        }
    }
}

/// Fills `path` (or its pre-flattened local polyline `flat_poly` when `max_scale <= 1.8`) with a
/// solid straight-RGBA8 color `rgba` under `SourceOver` compositing using zero-allocation
/// analytic antialiasing.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fill_path_solid_aa(
    path: &Path,
    flat_poly: Option<&FlatPoly>,
    rgba: [u8; 4],
    rule: SkiaFillRule,
    ts: SkiaTransform,
    clip_aabb: (f32, f32, f32, f32),
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
    scratch: &mut SolidRasterScratch,
) {
    if rgba[3] == 0 {
        return;
    }
    rasterize_and_sweep(
        path,
        flat_poly,
        ts,
        clip_aabb,
        target,
        scratch,
        |cov, row_bounds, stride, x0, rw, band_y0, band_y1, dst| {
            sweep_band(
                cov, row_bounds, stride, x0, rw, band_y0, band_y1, rule, rgba, mask, dst,
            );
        },
    );
}

/// Fills `path` with a pre-baked 512-entry [`GradientLut`] (linear or centered radial) under
/// `SourceOver` compositing using zero-allocation analytic antialiasing and SIMD scanline sweep.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fill_path_gradient_aa(
    path: &Path,
    flat_poly: Option<&FlatPoly>,
    lut: &GradientLut,
    kind: GradientKind,
    rule: SkiaFillRule,
    ts: SkiaTransform,
    clip_aabb: (f32, f32, f32, f32),
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
    scratch: &mut SolidRasterScratch,
) {
    rasterize_and_sweep(
        path,
        flat_poly,
        ts,
        clip_aabb,
        target,
        scratch,
        |cov, row_bounds, stride, x0, rw, band_y0, band_y1, dst| {
            crate::solid_aa_simd::sweep_band_gradient_dispatch(
                cov, row_bounds, stride, x0, rw, band_y0, band_y1, rule, lut, kind, mask, dst,
            );
        },
    );
}

#[cfg(test)]
mod bench {
    use super::*;
    use tiny_skia::{BlendMode, Color, Paint, PathBuilder, Pixmap};

    #[test]
    #[ignore = "microbenchmark"]
    fn bench_solid_aa_breakdown() {
        let (w, h) = (360u32, 640u32);
        // 363 complex Flash-like avatar contours: 32 quadratic curves each (~40x60 bbox).
        let mut paths = Vec::with_capacity(363);
        for i in 0..363usize {
            let mut pb = PathBuilder::new();
            let cx = 60.0 + ((i * 37) % 240) as f32;
            let cy = 60.0 + ((i * 53) % 520) as f32;
            let rx = 14.0 + ((i * 13) % 35) as f32;
            let ry = 18.0 + ((i * 19) % 45) as f32;
            let segs = 32usize;
            for k in 0..segs {
                let a0 = (k as f32) * std::f32::consts::TAU / (segs as f32);
                let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                let am = 0.5 * (a0 + a1);
                let r_mod = if k % 2 == 0 { 1.0 } else { 0.85 };
                let x0 = cx + rx * a0.cos();
                let y0 = cy + ry * a0.sin();
                let xm = cx + rx * 1.08 * r_mod * am.cos();
                let ym = cy + ry * 1.08 * r_mod * am.sin();
                let x1 = cx + rx * a1.cos();
                let y1 = cy + ry * a1.sin();
                if k == 0 {
                    pb.move_to(x0, y0);
                }
                pb.quad_to(xm, ym, x1, y1);
            }
            pb.close();
            let path = pb.finish().expect("path");
            let flat = FlatPoly::from_path(&path);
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
            paths.push((path, flat, rgba, rule, ts));
        }

        let iters = 50usize;
        let mut pix = Pixmap::new(w, h).expect("pix");

        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            pix.fill(Color::TRANSPARENT);
            for (path, _, rgba, rule, ts) in &paths {
                let mut paint = Paint {
                    anti_alias: true,
                    blend_mode: BlendMode::SourceOver,
                    ..Paint::default()
                };
                paint.set_color(Color::from_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]));
                pix.fill_path(path, &paint, *rule, *ts, None);
            }
        }
        let skia_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let mut scratch = SolidRasterScratch::default();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            pix.fill(Color::TRANSPARENT);
            let mut dst = pix.as_mut();
            for (path, flat, rgba, rule, ts) in &paths {
                let pb = path.bounds();
                let corners = [
                    map_pt(pb.left(), pb.top(), *ts),
                    map_pt(pb.right(), pb.top(), *ts),
                    map_pt(pb.left(), pb.bottom(), *ts),
                    map_pt(pb.right(), pb.bottom(), *ts),
                ];
                let min_x = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
                let max_x = corners
                    .iter()
                    .map(|c| c.0)
                    .fold(f32::NEG_INFINITY, f32::max);
                let min_y = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
                let max_y = corners
                    .iter()
                    .map(|c| c.1)
                    .fold(f32::NEG_INFINITY, f32::max);
                fill_path_solid_aa(
                    path,
                    flat.as_ref(),
                    *rgba,
                    *rule,
                    *ts,
                    (min_x - 1.0, min_y - 1.0, max_x + 1.0, max_y + 1.0),
                    None,
                    &mut dst,
                    &mut scratch,
                );
            }
        }
        let poly_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        // Sub-phase timing breakdown (transform + prepare vs rasterize vs sweep).
        let mut t_prep_ns = 0u64;
        let mut t_rast_ns = 0u64;
        let mut t_sweep_ns = 0u64;
        for _ in 0..iters {
            pix.fill(Color::TRANSPARENT);
            let mut dst = pix.as_mut();
            for (_path, flat, rgba, rule, ts) in &paths {
                let Some(poly) = flat.as_ref() else { continue };
                let ta = std::time::Instant::now();
                let raw = scratch.transform_poly(poly, *ts);
                let x0 = (raw.0.floor() as i32).clamp(0, w as i32);
                let y0 = (raw.1.floor() as i32).clamp(0, h as i32);
                let x1 = (raw.2.ceil() as i32).clamp(0, w as i32);
                let y1 = (raw.3.ceil() as i32).clamp(0, h as i32);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                let rw = (x1 - x0) as usize;
                let rh = (y1 - y0) as usize;
                let stride = rw + 1;
                let needed = stride * rh;
                scratch.prepare_band(needed, rh);
                t_prep_ns += ta.elapsed().as_nanos() as u64;

                let tb = std::time::Instant::now();
                let tx = &scratch.tx[..poly.xs.len()];
                let ty = &scratch.ty[..poly.ys.len()];
                let cov = &mut scratch.cov[..needed];
                let row_bounds = &mut scratch.row_bounds[..rh];
                let fully_inside = raw.0 >= x0 as f32
                    && raw.2 <= x1 as f32
                    && raw.1 >= y0 as f32
                    && raw.3 <= y1 as f32;
                let mut start = 0usize;
                if fully_inside {
                    for &end_u32 in &poly.contour_ends {
                        let end = end_u32 as usize;
                        for i in start..end.saturating_sub(1) {
                            rasterize_line_unclipped(
                                tx[i],
                                ty[i],
                                tx[i + 1],
                                ty[i + 1],
                                x0,
                                y0,
                                rh,
                                stride,
                                cov,
                                row_bounds,
                            );
                        }
                        start = end;
                    }
                } else {
                    for &end_u32 in &poly.contour_ends {
                        let end = end_u32 as usize;
                        for i in start..end.saturating_sub(1) {
                            rasterize_line_into_band(
                                tx[i],
                                ty[i],
                                tx[i + 1],
                                ty[i + 1],
                                x0,
                                x1,
                                y0,
                                y1,
                                stride,
                                cov,
                                row_bounds,
                            );
                        }
                        start = end;
                    }
                }
                t_rast_ns += tb.elapsed().as_nanos() as u64;

                let tc = std::time::Instant::now();
                sweep_band(
                    cov, row_bounds, stride, x0, rw, y0, y1, *rule, *rgba, None, &mut dst,
                );
                t_sweep_ns += tc.elapsed().as_nanos() as u64;
            }
        }
        let prep_ms = t_prep_ns as f64 / 1e6 / (iters as f64);
        let rast_ms = t_rast_ns as f64 / 1e6 / (iters as f64);
        let sweep_ms = t_sweep_ns as f64 / 1e6 / (iters as f64);
        eprintln!(
            "363x32-quad paths: tiny-skia={skia_ms:.2}ms | solid_aa(FlatPoly)={poly_ms:.2}ms ({:.2}x) [prep={prep_ms:.2}ms rast={rast_ms:.2}ms sweep={sweep_ms:.2}ms]",
            skia_ms / poly_ms,
        );
    }
}
