//! Pure-CPU implementations of Flash DisplayObject / `BitmapData.applyFilter` filters,
//! matching the `render/wgpu` filter shaders (`blur.wgsl`, `glow.wgsl`, `bevel.wgsl`,
//! `color_matrix.wgsl`) with O(W * H) separable prefix-sum box blur and zero extra deps.

use ruffle_render::filters::Filter;
use swf::{
    BevelFilter as BevelFilterArgs, BlurFilter as BlurFilterArgs,
    ColorMatrixFilter as ColorMatrixFilterArgs, DropShadowFilter as DropShadowFilterArgs,
    GlowFilter as GlowFilterArgs,
};
use tiny_skia::Pixmap;

/// Returns whether the CPU2D backend implements `filter`.
#[inline]
pub(crate) fn is_filter_supported(filter: &Filter) -> bool {
    matches!(
        filter,
        Filter::BlurFilter(_)
            | Filter::GlowFilter(_)
            | Filter::DropShadowFilter(_)
            | Filter::ColorMatrixFilter(_)
            | Filter::BevelFilter(_)
    )
}

/// Applies a slice of Flash filters in sequence directly to a `cacheAsBitmap` pixmap.
pub(crate) fn apply_filters_in_place(pixmap: &mut Pixmap, filters: &[Filter]) {
    let w = pixmap.width();
    let h = pixmap.height();
    if w == 0 || h == 0 || filters.is_empty() {
        return;
    }

    let mut cur: Vec<u8> = pixmap.data().to_vec();
    let mut modified = false;
    for filter in filters {
        if let Some(next) = apply_filter_region(&cur, w, h, (0, 0), (w, h), filter) {
            cur = next;
            modified = true;
        }
    }
    if modified {
        pixmap.data_mut().copy_from_slice(&cur);
    }
}

/// Applies a single `Filter` to the sub-rectangle `(source_point, source_size)` of
/// premultiplied RGBA buffer `src` (`src_w x src_h`), returning a tightly packed
/// `source_size.0 x source_size.1` premultiplied RGBA buffer.
///
/// Returns `None` if `source_size` is empty or the filter is a no-op / unsupported
/// (callers should fall back to copying the source region).
pub(crate) fn apply_filter_region(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &Filter,
) -> Option<Vec<u8>> {
    if src_w == 0 || src_h == 0 || source_size.0 == 0 || source_size.1 == 0 {
        return None;
    }
    match filter {
        Filter::BlurFilter(args) => apply_blur(src, src_w, src_h, source_point, source_size, args),
        Filter::GlowFilter(args) => Some(apply_glow(
            src,
            src_w,
            src_h,
            source_point,
            source_size,
            args,
            (0.0, 0.0),
        )),
        Filter::DropShadowFilter(args) => Some(apply_drop_shadow(
            src,
            src_w,
            src_h,
            source_point,
            source_size,
            args,
        )),
        Filter::ColorMatrixFilter(args) => Some(apply_color_matrix(
            src,
            src_w,
            src_h,
            source_point,
            source_size,
            args,
        )),
        Filter::BevelFilter(args) => Some(apply_bevel(
            src,
            src_w,
            src_h,
            source_point,
            source_size,
            args,
        )),
        _ => None,
    }
}

/// Copies the `(source_point, source_size)` sub-region (clamped to edge, matching `wgpu`
/// `ClampToEdge` sampling) into a standalone `source_size.0 x source_size.1` RGBA buffer.
pub(crate) fn copy_source_region(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
) -> Vec<u8> {
    let (out_w, out_h) = source_size;
    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return out;
    }
    let max_x = src_w - 1;
    let max_y = src_h - 1;
    let stride = (src_w as usize) * 4;
    let out_stride = (out_w as usize) * 4;
    for y in 0..out_h {
        let sy = (source_point.1 + y).min(max_y) as usize;
        if source_point.0 + out_w <= src_w {
            let s_off = sy * stride + (source_point.0 as usize) * 4;
            let d_off = (y as usize) * out_stride;
            out[d_off..d_off + out_stride].copy_from_slice(&src[s_off..s_off + out_stride]);
        } else {
            for x in 0..out_w {
                let sx = (source_point.0 + x).min(max_x) as usize;
                let s_off = sy * stride + sx * 4;
                let d_off = (y as usize) * out_stride + (x as usize) * 4;
                out[d_off..d_off + 4].copy_from_slice(&src[s_off..s_off + 4]);
            }
        }
    }
    out
}

#[inline]
fn sample_clamped_rgba_f32(src: &[u8], src_w: u32, src_h: u32, x: u32, y: u32) -> [f32; 4] {
    let sx = x.min(src_w - 1) as usize;
    let sy = y.min(src_h - 1) as usize;
    let off = (sy * (src_w as usize) + sx) * 4;
    [
        f32::from(src[off]) * (1.0 / 255.0),
        f32::from(src[off + 1]) * (1.0 / 255.0),
        f32::from(src[off + 2]) * (1.0 / 255.0),
        f32::from(src[off + 3]) * (1.0 / 255.0),
    ]
}

#[inline]
fn pack_premul_rgba(c: [f32; 4]) -> [u8; 4] {
    let a = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let r = ((c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8).min(a);
    let g = ((c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8).min(a);
    let b = ((c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8).min(a);
    [r, g, b, a]
}

/// Separable fractional box blur matching `render/wgpu/src/filters/blur.rs` and `blur.wgsl`.
///
/// Uses an exact `u32` prefix sum per row/column so runtime is O(W * H * num_passes),
/// independent of blur radius, with zero floating-point sliding-window drift.
fn apply_blur(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &BlurFilterArgs,
) -> Option<Vec<u8>> {
    let (out_w, out_h) = source_size;
    let byte_len = (out_w as usize) * (out_h as usize) * 4;
    let mut flip = vec![0u8; byte_len];
    let mut flop = vec![0u8; byte_len];
    let mut prefix: Vec<[u32; 4]> = Vec::new();
    let mut first = true;

    for _ in 0..(filter.num_passes() as usize) {
        for horizontal in [true, false] {
            let strength = if horizontal {
                filter.blur_x.to_f32()
            } else {
                filter.blur_y.to_f32()
            };
            let full_size = strength.min(255.0);
            if full_size <= 1.0 {
                continue;
            }
            let radius = (full_size - 1.0) / 2.0;
            let m = radius.ceil() - 1.0;
            let alpha = ((radius - m) * 255.0).floor() / 255.0;
            let m_int = m as i32;

            if first {
                first = false;
                if horizontal {
                    blur_1d_horizontal(
                        src,
                        src_w,
                        src_h,
                        source_point,
                        out_w,
                        out_h,
                        m_int,
                        alpha,
                        full_size,
                        &mut prefix,
                        &mut flop,
                    );
                } else {
                    blur_1d_vertical(
                        src,
                        src_w,
                        src_h,
                        source_point,
                        out_w,
                        out_h,
                        m_int,
                        alpha,
                        full_size,
                        &mut prefix,
                        &mut flop,
                    );
                }
            } else if horizontal {
                blur_1d_horizontal(
                    &flip,
                    out_w,
                    out_h,
                    (0, 0),
                    out_w,
                    out_h,
                    m_int,
                    alpha,
                    full_size,
                    &mut prefix,
                    &mut flop,
                );
            } else {
                blur_1d_vertical(
                    &flip,
                    out_w,
                    out_h,
                    (0, 0),
                    out_w,
                    out_h,
                    m_int,
                    alpha,
                    full_size,
                    &mut prefix,
                    &mut flop,
                );
            }
            std::mem::swap(&mut flip, &mut flop);
        }
    }

    if first { None } else { Some(flip) }
}

#[allow(clippy::too_many_arguments)]
fn blur_1d_horizontal(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    origin: (u32, u32),
    out_w: u32,
    out_h: u32,
    m_int: i32,
    alpha: f32,
    full_size: f32,
    prefix: &mut Vec<[u32; 4]>,
    dst: &mut [u8],
) {
    let sw = src_w as usize;
    let max_x = (src_w - 1) as i32;
    let max_y = src_h - 1;
    let src_stride = sw * 4;
    let dst_stride = (out_w as usize) * 4;
    let center_len = (2 * m_int + 1) as u32;

    prefix.resize(sw + 1, [0; 4]);

    for y in 0..out_h {
        let sy = (origin.1 + y).min(max_y) as usize;
        let row = &src[sy * src_stride..(sy + 1) * src_stride];
        prefix[0] = [0; 4];
        let mut acc = [0u32; 4];
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            acc[0] += u32::from(px[0]);
            acc[1] += u32::from(px[1]);
            acc[2] += u32::from(px[2]);
            acc[3] += u32::from(px[3]);
            prefix[x + 1] = acc;
        }

        let first_px = [row[0], row[1], row[2], row[3]];
        let last_off = (sw - 1) * 4;
        let last_px = [
            row[last_off],
            row[last_off + 1],
            row[last_off + 2],
            row[last_off + 3],
        ];
        let dst_row = &mut dst[(y as usize) * dst_stride..(y as usize + 1) * dst_stride];

        for x in 0..out_w {
            let cx = (origin.0 + x) as i32;
            let lo = cx - m_int;
            let hi = cx + m_int;

            let center = if hi < 0 {
                [
                    u32::from(first_px[0]) * center_len,
                    u32::from(first_px[1]) * center_len,
                    u32::from(first_px[2]) * center_len,
                    u32::from(first_px[3]) * center_len,
                ]
            } else if lo > max_x {
                [
                    u32::from(last_px[0]) * center_len,
                    u32::from(last_px[1]) * center_len,
                    u32::from(last_px[2]) * center_len,
                    u32::from(last_px[3]) * center_len,
                ]
            } else {
                let left_clamp = (-lo).max(0) as u32;
                let right_clamp = (hi - max_x).max(0) as u32;
                let c_lo = lo.max(0) as usize;
                let c_hi = hi.min(max_x) as usize;
                let p_hi = prefix[c_hi + 1];
                let p_lo = prefix[c_lo];
                [
                    (p_hi[0] - p_lo[0])
                        + left_clamp * u32::from(first_px[0])
                        + right_clamp * u32::from(last_px[0]),
                    (p_hi[1] - p_lo[1])
                        + left_clamp * u32::from(first_px[1])
                        + right_clamp * u32::from(last_px[1]),
                    (p_hi[2] - p_lo[2])
                        + left_clamp * u32::from(first_px[2])
                        + right_clamp * u32::from(last_px[2]),
                    (p_hi[3] - p_lo[3])
                        + left_clamp * u32::from(first_px[3])
                        + right_clamp * u32::from(last_px[3]),
                ]
            };

            let l_idx = (cx - m_int - 1).clamp(0, max_x) as usize * 4;
            let r_idx = (cx + m_int + 1).clamp(0, max_x) as usize * 4;
            let d_off = (x as usize) * 4;
            for c in 0..4 {
                let edge = u32::from(row[l_idx + c]) + u32::from(row[r_idx + c]);
                let total = center[c] as f32 + edge as f32 * alpha;
                dst_row[d_off + c] = (total / full_size).floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blur_1d_vertical(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    origin: (u32, u32),
    out_w: u32,
    out_h: u32,
    m_int: i32,
    alpha: f32,
    full_size: f32,
    prefix: &mut Vec<[u32; 4]>,
    dst: &mut [u8],
) {
    let sh = src_h as usize;
    let max_x = src_w - 1;
    let max_y = (src_h - 1) as i32;
    let src_stride = (src_w as usize) * 4;
    let dst_stride = (out_w as usize) * 4;
    let center_len = (2 * m_int + 1) as u32;

    prefix.resize(sh + 1, [0; 4]);

    for x in 0..out_w {
        let sx_off = (origin.0 + x).min(max_x) as usize * 4;
        prefix[0] = [0; 4];
        let mut acc = [0u32; 4];
        for y in 0..sh {
            let off = y * src_stride + sx_off;
            acc[0] += u32::from(src[off]);
            acc[1] += u32::from(src[off + 1]);
            acc[2] += u32::from(src[off + 2]);
            acc[3] += u32::from(src[off + 3]);
            prefix[y + 1] = acc;
        }

        let first_px = [
            src[sx_off],
            src[sx_off + 1],
            src[sx_off + 2],
            src[sx_off + 3],
        ];
        let last_off = (sh - 1) * src_stride + sx_off;
        let last_px = [
            src[last_off],
            src[last_off + 1],
            src[last_off + 2],
            src[last_off + 3],
        ];
        let dx_off = (x as usize) * 4;

        for y in 0..out_h {
            let cy = (origin.1 + y) as i32;
            let lo = cy - m_int;
            let hi = cy + m_int;

            let center = if hi < 0 {
                [
                    u32::from(first_px[0]) * center_len,
                    u32::from(first_px[1]) * center_len,
                    u32::from(first_px[2]) * center_len,
                    u32::from(first_px[3]) * center_len,
                ]
            } else if lo > max_y {
                [
                    u32::from(last_px[0]) * center_len,
                    u32::from(last_px[1]) * center_len,
                    u32::from(last_px[2]) * center_len,
                    u32::from(last_px[3]) * center_len,
                ]
            } else {
                let left_clamp = (-lo).max(0) as u32;
                let right_clamp = (hi - max_y).max(0) as u32;
                let c_lo = lo.max(0) as usize;
                let c_hi = hi.min(max_y) as usize;
                let p_hi = prefix[c_hi + 1];
                let p_lo = prefix[c_lo];
                [
                    (p_hi[0] - p_lo[0])
                        + left_clamp * u32::from(first_px[0])
                        + right_clamp * u32::from(last_px[0]),
                    (p_hi[1] - p_lo[1])
                        + left_clamp * u32::from(first_px[1])
                        + right_clamp * u32::from(last_px[1]),
                    (p_hi[2] - p_lo[2])
                        + left_clamp * u32::from(first_px[2])
                        + right_clamp * u32::from(last_px[2]),
                    (p_hi[3] - p_lo[3])
                        + left_clamp * u32::from(first_px[3])
                        + right_clamp * u32::from(last_px[3]),
                ]
            };

            let l_off = (cy - m_int - 1).clamp(0, max_y) as usize * src_stride + sx_off;
            let r_off = (cy + m_int + 1).clamp(0, max_y) as usize * src_stride + sx_off;
            let d_off = (y as usize) * dst_stride + dx_off;
            for c in 0..4 {
                let edge = u32::from(src[l_off + c]) + u32::from(src[r_off + c]);
                let total = center[c] as f32 + edge as f32 * alpha;
                dst[d_off + c] = (total / full_size).floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Samples the alpha channel of `blurred` (or `src` when `blurred` is `None`) at
/// `(px + 0.5 + offset.0, py + 0.5 + offset.1)`, returning `0.0` outside the region.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_blur_alpha(
    blurred: Option<&[u8]>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    origin: (u32, u32),
    out_w: u32,
    out_h: u32,
    px: u32,
    py: u32,
    offset: (f32, f32),
) -> f32 {
    let bx = (px as f32 + 0.5 + offset.0).floor() as i32;
    let by = (py as f32 + 0.5 + offset.1).floor() as i32;
    if bx < 0 || bx >= out_w as i32 || by < 0 || by >= out_h as i32 {
        return 0.0;
    }
    if let Some(b) = blurred {
        let off = ((by as usize) * (out_w as usize) + (bx as usize)) * 4;
        f32::from(b[off + 3]) * (1.0 / 255.0)
    } else {
        sample_clamped_rgba_f32(
            src,
            src_w,
            src_h,
            origin.0 + bx as u32,
            origin.1 + by as u32,
        )[3]
    }
}

/// Glow filter matching `render/wgpu/src/filters/glow.rs` and `glow.wgsl`.
fn apply_glow(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &GlowFilterArgs,
    blur_offset: (f32, f32),
) -> Vec<u8> {
    let (out_w, out_h) = source_size;
    let blurred = apply_blur(
        src,
        src_w,
        src_h,
        source_point,
        source_size,
        &filter.inner_blur_filter(),
    );
    let blurred_ref = blurred.as_deref();

    let color_r = f32::from(filter.color.r) * (1.0 / 255.0);
    let color_g = f32::from(filter.color.g) * (1.0 / 255.0);
    let color_b = f32::from(filter.color.b) * (1.0 / 255.0);
    let color_a = f32::from(filter.color.a) * (1.0 / 255.0);
    let strength = filter.strength.to_f32();
    let inner = filter.is_inner();
    let knockout = filter.is_knockout();
    let composite_source = filter.composite_source();

    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for py in 0..out_h {
        for px in 0..out_w {
            let dest = sample_clamped_rgba_f32(
                src,
                src_w,
                src_h,
                source_point.0 + px,
                source_point.1 + py,
            );
            let blur = sample_blur_alpha(
                blurred_ref,
                src,
                src_w,
                src_h,
                source_point,
                out_w,
                out_h,
                px,
                py,
                blur_offset,
            );

            let c = if inner {
                let alpha = color_a * ((1.0 - blur) * strength).clamp(0.0, 1.0);
                let s = alpha * dest[3];
                if knockout || !composite_source {
                    [color_r * s, color_g * s, color_b * s, s]
                } else {
                    let inv = 1.0 - alpha;
                    [
                        color_r * s + dest[0] * inv,
                        color_g * s + dest[1] * inv,
                        color_b * s + dest[2] * inv,
                        s + dest[3] * inv,
                    ]
                }
            } else {
                let alpha = color_a * (blur * strength).clamp(0.0, 1.0);
                if knockout {
                    let s = alpha * (1.0 - dest[3]);
                    [color_r * s, color_g * s, color_b * s, s]
                } else if composite_source {
                    let s = alpha * (1.0 - dest[3]);
                    [
                        color_r * s + dest[0],
                        color_g * s + dest[1],
                        color_b * s + dest[2],
                        s + dest[3],
                    ]
                } else {
                    [color_r * alpha, color_g * alpha, color_b * alpha, alpha]
                }
            };

            let off = ((py as usize) * (out_w as usize) + (px as usize)) * 4;
            out[off..off + 4].copy_from_slice(&pack_premul_rgba(c));
        }
    }
    out
}

/// Drop shadow filter matching `render/wgpu/src/filters/drop_shadow.rs`.
fn apply_drop_shadow(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &DropShadowFilterArgs,
) -> Vec<u8> {
    let distance = filter.distance.to_f32();
    let angle = filter.angle.to_f32();
    let x = angle.cos() * distance;
    let y = angle.sin() * distance;
    apply_glow(
        src,
        src_w,
        src_h,
        source_point,
        source_size,
        &filter.inner_glow_filter(),
        (-x, -y),
    )
}

/// Bevel filter matching `render/wgpu/src/filters/bevel.rs` and `bevel.wgsl`.
fn apply_bevel(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &BevelFilterArgs,
) -> Vec<u8> {
    let (out_w, out_h) = source_size;
    let blurred = apply_blur(
        src,
        src_w,
        src_h,
        source_point,
        source_size,
        &filter.inner_blur_filter(),
    );
    let blurred_ref = blurred.as_deref();

    let distance = filter.distance.to_f32();
    let angle = filter.angle.to_f32();
    let blur_offset = (angle.cos() * distance, angle.sin() * distance);

    let hi_a = f32::from(filter.highlight_color.a) * (1.0 / 255.0);
    let hi = [
        f32::from(filter.highlight_color.r) * (1.0 / 255.0) * hi_a,
        f32::from(filter.highlight_color.g) * (1.0 / 255.0) * hi_a,
        f32::from(filter.highlight_color.b) * (1.0 / 255.0) * hi_a,
        hi_a,
    ];
    let sh_a = f32::from(filter.shadow_color.a) * (1.0 / 255.0);
    let sh = [
        f32::from(filter.shadow_color.r) * (1.0 / 255.0) * sh_a,
        f32::from(filter.shadow_color.g) * (1.0 / 255.0) * sh_a,
        f32::from(filter.shadow_color.b) * (1.0 / 255.0) * sh_a,
        sh_a,
    ];

    let strength = filter.strength.to_f32();
    let (outer, inner) = if filter.is_on_top() {
        (true, true)
    } else if filter.is_inner() {
        (false, true)
    } else {
        (true, false)
    };
    let knockout = filter.is_knockout();

    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for py in 0..out_h {
        for px in 0..out_w {
            let dest = sample_clamped_rgba_f32(
                src,
                src_w,
                src_h,
                source_point.0 + px,
                source_point.1 + py,
            );
            let blur_left = sample_blur_alpha(
                blurred_ref,
                src,
                src_w,
                src_h,
                source_point,
                out_w,
                out_h,
                px,
                py,
                blur_offset,
            );
            let blur_right = sample_blur_alpha(
                blurred_ref,
                src,
                src_w,
                src_h,
                source_point,
                out_w,
                out_h,
                px,
                py,
                (-blur_offset.0, -blur_offset.1),
            );

            let hi_alpha = ((blur_left - blur_right) * strength).clamp(0.0, 1.0);
            let sh_alpha = ((blur_right - blur_left) * strength).clamp(0.0, 1.0);
            let glow = [
                hi[0] * hi_alpha + sh[0] * sh_alpha,
                hi[1] * hi_alpha + sh[1] * sh_alpha,
                hi[2] * hi_alpha + sh[2] * sh_alpha,
                hi[3] * hi_alpha + sh[3] * sh_alpha,
            ];

            let c = if inner && outer {
                if knockout {
                    glow
                } else {
                    let inv = 1.0 - glow[3];
                    [
                        dest[0] * inv + glow[0],
                        dest[1] * inv + glow[1],
                        dest[2] * inv + glow[2],
                        dest[3] * inv + glow[3],
                    ]
                }
            } else if inner {
                if knockout {
                    [
                        glow[0] * dest[3],
                        glow[1] * dest[3],
                        glow[2] * dest[3],
                        glow[3] * dest[3],
                    ]
                } else {
                    let inv = 1.0 - glow[3];
                    [
                        glow[0] * dest[3] + dest[0] * inv,
                        glow[1] * dest[3] + dest[1] * inv,
                        glow[2] * dest[3] + dest[2] * inv,
                        glow[3] * dest[3] + dest[3] * inv,
                    ]
                }
            } else if knockout {
                let inv = 1.0 - dest[3];
                [glow[0] * inv, glow[1] * inv, glow[2] * inv, glow[3] * inv]
            } else {
                let inv = 1.0 - dest[3];
                [
                    dest[0] + glow[0] * inv,
                    dest[1] + glow[1] * inv,
                    dest[2] + glow[2] * inv,
                    dest[3] + glow[3] * inv,
                ]
            };

            let off = ((py as usize) * (out_w as usize) + (px as usize)) * 4;
            out[off..off + 4].copy_from_slice(&pack_premul_rgba(c));
        }
    }
    out
}

/// 4x5 color matrix filter matching `render/wgpu/shaders/filter/color_matrix.wgsl`.
fn apply_color_matrix(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    source_point: (u32, u32),
    source_size: (u32, u32),
    filter: &ColorMatrixFilterArgs,
) -> Vec<u8> {
    let (out_w, out_h) = source_size;
    let m = &filter.matrix;
    let r_extra = m[4] * (1.0 / 255.0);
    let g_extra = m[9] * (1.0 / 255.0);
    let b_extra = m[14] * (1.0 / 255.0);
    let a_extra = m[19] * (1.0 / 255.0);

    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    for py in 0..out_h {
        for px in 0..out_w {
            let p = sample_clamped_rgba_f32(
                src,
                src_w,
                src_h,
                source_point.0 + px,
                source_point.1 + py,
            );
            let (r, g, b) = if p[3] > 0.0 {
                let inv = 1.0 / p[3];
                (p[0] * inv, p[1] * inv, p[2] * inv)
            } else {
                (0.0, 0.0, 0.0)
            };
            let a = p[3];

            let nr = (m[0] * r + m[1] * g + m[2] * b + m[3] * a + r_extra).clamp(0.0, 1.0);
            let ng = (m[5] * r + m[6] * g + m[7] * b + m[8] * a + g_extra).clamp(0.0, 1.0);
            let nb = (m[10] * r + m[11] * g + m[12] * b + m[13] * a + b_extra).clamp(0.0, 1.0);
            let na = (m[15] * r + m[16] * g + m[17] * b + m[18] * a + a_extra).clamp(0.0, 1.0);

            let off = ((py as usize) * (out_w as usize) + (px as usize)) * 4;
            out[off..off + 4].copy_from_slice(&pack_premul_rgba([nr * na, ng * na, nb * na, na]));
        }
    }
    out
}
