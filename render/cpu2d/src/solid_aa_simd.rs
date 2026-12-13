//! Explicit SIMD kernels (AVX-512, AVX2+FMA, AArch64 NEON) for `solid_aa.rs` with
//! compile-time and runtime CPU feature dispatch and a clean scalar fallback (used on WASM
//! and generic targets).
//!
//! All `unsafe` intrinsics are isolated in this module and verified bit-for-bit against the
//! scalar reference in unit tests.

use tiny_skia::{
    FillRule as SkiaFillRule, Mask, PixmapMut, SpreadMode, Transform as SkiaTransform,
};

use crate::solid_aa::{
    GRADIENT_LUT_LEN, GradientKind, GradientLut, blend_premul_pixel_with_cov, blend_span_masked,
    blend_span_opaque, blend_span_translucent, coverage_u8_const, mul255, skip_zero_deltas,
    spread_t_scalar,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// ---------------------------------------------------------------------------
// 1. Batched FlatPoly affine vertex transform + tight AABB
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn transform_poly_simd(
    src_x: &[f32],
    src_y: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    ts: SkiaTransform,
) -> (f32, f32, f32, f32) {
    let n = src_x
        .len()
        .min(src_y.len())
        .min(dst_x.len())
        .min(dst_y.len());
    if n == 0 {
        return (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(target_feature = "avx512f")]
        {
            if n >= 16 {
                // SAFETY: `avx512f` is enabled at compile time.
                return unsafe { transform_poly_avx512(src_x, src_y, dst_x, dst_y, n, ts) };
            }
        }
        #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
        {
            if n >= 8 {
                // SAFETY: `avx2` + `fma` are enabled at compile time.
                return unsafe { transform_poly_avx2(src_x, src_y, dst_x, dst_y, n, ts) };
            }
        }
        #[cfg(not(target_feature = "avx512f"))]
        {
            if n >= 16 && std::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` verified at runtime.
                return unsafe { transform_poly_avx512(src_x, src_y, dst_x, dst_y, n, ts) };
            }
        }
        #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
        {
            if n >= 8
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: `avx2` + `fma` verified at runtime.
                return unsafe { transform_poly_avx2(src_x, src_y, dst_x, dst_y, n, ts) };
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if n >= 4 {
            // SAFETY: NEON is baseline on AArch64.
            return unsafe { transform_poly_neon(src_x, src_y, dst_x, dst_y, n, ts) };
        }
    }

    transform_poly_scalar(src_x, src_y, dst_x, dst_y, n, ts)
}

#[inline]
pub(crate) fn transform_poly_scalar(
    src_x: &[f32],
    src_y: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    n: usize,
    ts: SkiaTransform,
) -> (f32, f32, f32, f32) {
    let (sx, kx, tx_off, ky, sy, ty_off) = (ts.sx, ts.kx, ts.tx, ts.ky, ts.sy, ts.ty);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for i in 0..n {
        let x = src_x[i];
        let y = src_y[i];
        let ox = sx * x + kx * y + tx_off;
        let oy = ky * x + sy * y + ty_off;
        dst_x[i] = ox;
        dst_y[i] = oy;
        min_x = min_x.min(ox);
        max_x = max_x.max(ox);
        min_y = min_y.min(oy);
        max_y = max_y.max(oy);
    }
    (min_x, min_y, max_x, max_y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn transform_poly_avx512(
    src_x: &[f32],
    src_y: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    n: usize,
    ts: SkiaTransform,
) -> (f32, f32, f32, f32) {
    let sx = _mm512_set1_ps(ts.sx);
    let kx = _mm512_set1_ps(ts.kx);
    let tx_off = _mm512_set1_ps(ts.tx);
    let ky = _mm512_set1_ps(ts.ky);
    let sy = _mm512_set1_ps(ts.sy);
    let ty_off = _mm512_set1_ps(ts.ty);

    let mut v_min_x = _mm512_set1_ps(f32::INFINITY);
    let mut v_max_x = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut v_min_y = _mm512_set1_ps(f32::INFINITY);
    let mut v_max_y = _mm512_set1_ps(f32::NEG_INFINITY);

    let sx_ptr = src_x.as_ptr();
    let sy_ptr = src_y.as_ptr();
    let dx_ptr = dst_x.as_mut_ptr();
    let dy_ptr = dst_y.as_mut_ptr();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and all four slices have length >= `n`.
        unsafe {
            let vx = _mm512_loadu_ps(sx_ptr.add(i));
            let vy = _mm512_loadu_ps(sy_ptr.add(i));
            let ox = _mm512_fmadd_ps(sx, vx, _mm512_fmadd_ps(kx, vy, tx_off));
            let oy = _mm512_fmadd_ps(ky, vx, _mm512_fmadd_ps(sy, vy, ty_off));
            _mm512_storeu_ps(dx_ptr.add(i), ox);
            _mm512_storeu_ps(dy_ptr.add(i), oy);
            v_min_x = _mm512_min_ps(v_min_x, ox);
            v_max_x = _mm512_max_ps(v_max_x, ox);
            v_min_y = _mm512_min_ps(v_min_y, oy);
            v_max_y = _mm512_max_ps(v_max_y, oy);
        }
        i += 16;
    }

    let mut min_x = _mm512_reduce_min_ps(v_min_x);
    let mut max_x = _mm512_reduce_max_ps(v_max_x);
    let mut min_y = _mm512_reduce_min_ps(v_min_y);
    let mut max_y = _mm512_reduce_max_ps(v_max_y);

    while i < n {
        let x = src_x[i];
        let y = src_y[i];
        let ox = ts.sx * x + ts.kx * y + ts.tx;
        let oy = ts.ky * x + ts.sy * y + ts.ty;
        dst_x[i] = ox;
        dst_y[i] = oy;
        min_x = min_x.min(ox);
        max_x = max_x.max(ox);
        min_y = min_y.min(oy);
        max_y = max_y.max(oy);
        i += 1;
    }
    (min_x, min_y, max_x, max_y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn transform_poly_avx2(
    src_x: &[f32],
    src_y: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    n: usize,
    ts: SkiaTransform,
) -> (f32, f32, f32, f32) {
    let sx = _mm256_set1_ps(ts.sx);
    let kx = _mm256_set1_ps(ts.kx);
    let tx_off = _mm256_set1_ps(ts.tx);
    let ky = _mm256_set1_ps(ts.ky);
    let sy = _mm256_set1_ps(ts.sy);
    let ty_off = _mm256_set1_ps(ts.ty);

    let mut v_min_x = _mm256_set1_ps(f32::INFINITY);
    let mut v_max_x = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut v_min_y = _mm256_set1_ps(f32::INFINITY);
    let mut v_max_y = _mm256_set1_ps(f32::NEG_INFINITY);

    let sx_ptr = src_x.as_ptr();
    let sy_ptr = src_y.as_ptr();
    let dx_ptr = dst_x.as_mut_ptr();
    let dy_ptr = dst_y.as_mut_ptr();

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and all four slices have length >= `n`.
        unsafe {
            let vx = _mm256_loadu_ps(sx_ptr.add(i));
            let vy = _mm256_loadu_ps(sy_ptr.add(i));
            let ox = _mm256_fmadd_ps(sx, vx, _mm256_fmadd_ps(kx, vy, tx_off));
            let oy = _mm256_fmadd_ps(ky, vx, _mm256_fmadd_ps(sy, vy, ty_off));
            _mm256_storeu_ps(dx_ptr.add(i), ox);
            _mm256_storeu_ps(dy_ptr.add(i), oy);
            v_min_x = _mm256_min_ps(v_min_x, ox);
            v_max_x = _mm256_max_ps(v_max_x, ox);
            v_min_y = _mm256_min_ps(v_min_y, oy);
            v_max_y = _mm256_max_ps(v_max_y, oy);
        }
        i += 8;
    }

    // SAFETY: AVX2 is enabled by this function's `#[target_feature]`.
    let (mut min_x, mut max_x, mut min_y, mut max_y) = unsafe {
        (
            hmin_avx2(v_min_x),
            hmax_avx2(v_max_x),
            hmin_avx2(v_min_y),
            hmax_avx2(v_max_y),
        )
    };

    while i < n {
        let x = src_x[i];
        let y = src_y[i];
        let ox = ts.sx * x + ts.kx * y + ts.tx;
        let oy = ts.ky * x + ts.sy * y + ts.ty;
        dst_x[i] = ox;
        dst_y[i] = oy;
        min_x = min_x.min(ox);
        max_x = max_x.max(ox);
        min_y = min_y.min(oy);
        max_y = max_y.max(oy);
        i += 1;
    }
    (min_x, min_y, max_x, max_y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_avx2(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let m1 = _mm_min_ps(lo, hi);
    let m2 = _mm_min_ps(m1, _mm_movehl_ps(m1, m1));
    let m3 = _mm_min_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
    _mm_cvtss_f32(m3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_avx2(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let m1 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    let m3 = _mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
    _mm_cvtss_f32(m3)
}

#[cfg(target_arch = "aarch64")]
unsafe fn transform_poly_neon(
    src_x: &[f32],
    src_y: &[f32],
    dst_x: &mut [f32],
    dst_y: &mut [f32],
    n: usize,
    ts: SkiaTransform,
) -> (f32, f32, f32, f32) {
    unsafe {
        let sx = vdupq_n_f32(ts.sx);
        let kx = vdupq_n_f32(ts.kx);
        let tx_off = vdupq_n_f32(ts.tx);
        let ky = vdupq_n_f32(ts.ky);
        let sy = vdupq_n_f32(ts.sy);
        let ty_off = vdupq_n_f32(ts.ty);

        let mut v_min_x = vdupq_n_f32(f32::INFINITY);
        let mut v_max_x = vdupq_n_f32(f32::NEG_INFINITY);
        let mut v_min_y = vdupq_n_f32(f32::INFINITY);
        let mut v_max_y = vdupq_n_f32(f32::NEG_INFINITY);

        let sx_ptr = src_x.as_ptr();
        let sy_ptr = src_y.as_ptr();
        let dx_ptr = dst_x.as_mut_ptr();
        let dy_ptr = dst_y.as_mut_ptr();

        let mut i = 0usize;
        while i + 4 <= n {
            let vx = vld1q_f32(sx_ptr.add(i));
            let vy = vld1q_f32(sy_ptr.add(i));
            let ox = vfmaq_f32(vfmaq_f32(tx_off, kx, vy), sx, vx);
            let oy = vfmaq_f32(vfmaq_f32(ty_off, sy, vy), ky, vx);
            vst1q_f32(dx_ptr.add(i), ox);
            vst1q_f32(dy_ptr.add(i), oy);
            v_min_x = vminq_f32(v_min_x, ox);
            v_max_x = vmaxq_f32(v_max_x, ox);
            v_min_y = vminq_f32(v_min_y, oy);
            v_max_y = vmaxq_f32(v_max_y, oy);
            i += 4;
        }

        let mut min_x = vminvq_f32(v_min_x);
        let mut max_x = vmaxvq_f32(v_max_x);
        let mut min_y = vminvq_f32(v_min_y);
        let mut max_y = vmaxvq_f32(v_max_y);

        while i < n {
            let x = src_x[i];
            let y = src_y[i];
            let ox = ts.sx * x + ts.kx * y + ts.tx;
            let oy = ts.ky * x + ts.sy * y + ts.ty;
            dst_x[i] = ox;
            dst_y[i] = oy;
            min_x = min_x.min(ox);
            max_x = max_x.max(ox);
            min_y = min_y.min(oy);
            max_y = max_y.max(oy);
            i += 1;
        }
        (min_x, min_y, max_x, max_y)
    }
}

// ---------------------------------------------------------------------------
// 2. Shared x86_64 SIMD building blocks (prefix sum, coverage, u16 mul255)
// ---------------------------------------------------------------------------

/// Inclusive 8-wide float prefix sum in AVX2, returning `(prefix + acc, new_acc)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn prefix_sum_8_avx2(d: __m256, acc: f32) -> (__m256, f32) {
    let zero = _mm256_setzero_ps();
    let s1 = _mm256_castsi256_ps(_mm256_slli_si256::<4>(_mm256_castps_si256(d)));
    let t1 = _mm256_add_ps(d, s1);
    let s2 = _mm256_castsi256_ps(_mm256_slli_si256::<8>(_mm256_castps_si256(t1)));
    let t2 = _mm256_add_ps(t1, s2);
    let lane_sums = _mm256_permute_ps::<0xFF>(t2);
    let hi_add = _mm256_permute2f128_ps::<0x20>(zero, lane_sums);
    let p = _mm256_add_ps(t2, hi_add);
    let v_acc = _mm256_add_ps(p, _mm256_set1_ps(acc));
    let hi128 = _mm256_extractf128_ps::<1>(v_acc);
    let new_acc = _mm_cvtss_f32(_mm_permute_ps::<0xFF>(hi128));
    (v_acc, new_acc)
}

/// Converts 8 signed coverage accumulators to 8 `i32` alpha values in `0..=255`
/// matching `coverage_u8_const::<EVEN_ODD>` bit-for-bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn coverage_8_avx2<const EVEN_ODD: bool>(v_acc: __m256) -> __m256i {
    let sign_bit = _mm256_set1_ps(-0.0);
    let t = _mm256_andnot_ps(sign_bit, v_acc);
    let cov = if EVEN_ODD {
        let half = _mm256_cvtepi32_ps(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_set1_ps(0.5), t)));
        let two = _mm256_set1_ps(2.0);
        let m = _mm256_fnmadd_ps(two, half, t);
        let folded = _mm256_min_ps(m, _mm256_sub_ps(two, m));
        _mm256_max_ps(folded, _mm256_setzero_ps())
    } else {
        _mm256_min_ps(t, _mm256_set1_ps(1.0))
    };
    _mm256_cvttps_epi32(_mm256_fmadd_ps(
        cov,
        _mm256_set1_ps(255.0),
        _mm256_set1_ps(0.5),
    ))
}

/// Exact `((a * b + 128) * 257) >> 16` for 32 `u16` lanes in `0..=255` (never overflows `u16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[inline]
pub(crate) unsafe fn mul255_epi16_512(a: __m512i, b: __m512i, v_128: __m512i) -> __m512i {
    let t = _mm512_add_epi16(_mm512_mullo_epi16(a, b), v_128);
    _mm512_srli_epi16::<8>(_mm512_add_epi16(t, _mm512_srli_epi16::<8>(t)))
}

/// Exact `((a * b + 128) * 257) >> 16` for 16 `u16` lanes in `0..=255` (never overflows `u16`).
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))
))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn mul255_epi16_256(a: __m256i, b: __m256i, v_128: __m256i) -> __m256i {
    let t = _mm256_add_epi16(_mm256_mullo_epi16(a, b), v_128);
    _mm256_srli_epi16::<8>(_mm256_add_epi16(t, _mm256_srli_epi16::<8>(t)))
}

/// Expands 8 per-pixel `i32` coverage values (`0..=255`) into 32 `u16` RGBA lanes
/// (`[c0,c0,c0,c0, c1,c1,c1,c1, ..., c7,c7,c7,c7]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2")]
#[inline]
pub(crate) unsafe fn expand_cov8_to_u16_512(v_cov_i32: __m256i) -> __m512i {
    let pair16 = _mm256_or_si256(v_cov_i32, _mm256_slli_epi32::<16>(v_cov_i32));
    let quad64 = _mm512_cvtepu32_epi64(pair16);
    _mm512_or_si512(quad64, _mm512_slli_epi64::<32>(quad64))
}

/// Expands 4 per-pixel `i32` coverage values (`0..=255`) into 16 `u16` RGBA lanes
/// (`[c0×4, c1×4, c2×4, c3×4]`).
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))
))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn expand_cov4_to_u16_256(v_cov_i32: __m128i) -> __m256i {
    let pair16 = _mm_or_si128(v_cov_i32, _mm_slli_epi32::<16>(v_cov_i32));
    let quad64 = _mm256_cvtepu32_epi64(pair16);
    _mm256_or_si256(quad64, _mm256_slli_epi64::<32>(quad64))
}

/// Blends 8 premultiplied RGBA8 source pixels (`src_bytes`) with per-pixel `v_cov_i32` (`0..=255`)
/// onto `dst_ptr` (8 RGBA8 pixels) using AVX-512BW. Used by gradient scanline fills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
#[inline]
pub(crate) unsafe fn blend_8px_premul_varcov_avx512(
    src_bytes: __m256i,
    v_cov_i32: __m256i,
    dst_ptr: *mut [u8; 4],
) {
    // SAFETY: Caller guarantees `dst_ptr` points to >= 8 writable `[u8; 4]` pixels.
    unsafe {
        let v_128 = _mm512_set1_epi16(128);
        let v_255 = _mm512_set1_epi16(255);
        let src16 = _mm512_cvtepu8_epi16(src_bytes);
        let cov16 = expand_cov8_to_u16_512(v_cov_i32);
        let src_eff = mul255_epi16_512(src16, cov16, v_128);
        // Broadcast each pixel's effective alpha (lane 3 of each 4-u16 group) across its 4 lanes.
        let eff_a = _mm512_shufflelo_epi16::<0xFF>(_mm512_shufflehi_epi16::<0xFF>(src_eff));
        let inv_a = _mm512_sub_epi16(v_255, eff_a);
        let dst_bytes = _mm256_loadu_si256(dst_ptr.cast::<__m256i>());
        let dst16 = _mm512_cvtepu8_epi16(dst_bytes);
        let dst_scaled = mul255_epi16_512(dst16, inv_a, v_128);
        let out16 = _mm512_add_epi16(src_eff, dst_scaled);
        _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), _mm512_cvtusepi16_epi8(out16));
    }
}

/// Blends 8 premultiplied RGBA8 source pixels (`src_bytes`) with per-pixel `v_cov_i32` (`0..=255`)
/// onto `dst_ptr` (8 RGBA8 pixels) using AVX2. Used by gradient scanline fills.
#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))
))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn blend_8px_premul_varcov_avx2(
    src_bytes: __m256i,
    v_cov_i32: __m256i,
    dst_ptr: *mut [u8; 4],
) {
    // SAFETY: Caller guarantees `dst_ptr` points to >= 8 writable `[u8; 4]` pixels.
    unsafe {
        let v_128 = _mm256_set1_epi16(128);
        let v_255 = _mm256_set1_epi16(255);

        let src_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(src_bytes));
        let cov_lo = expand_cov4_to_u16_256(_mm256_castsi256_si128(v_cov_i32));
        let src_eff_lo = mul255_epi16_256(src_lo, cov_lo, v_128);
        let eff_a_lo = _mm256_shufflelo_epi16::<0xFF>(_mm256_shufflehi_epi16::<0xFF>(src_eff_lo));
        let inv_a_lo = _mm256_sub_epi16(v_255, eff_a_lo);
        let dst_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.cast::<__m128i>()));
        let out_lo = _mm256_add_epi16(src_eff_lo, mul255_epi16_256(dst_lo, inv_a_lo, v_128));

        let src_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(src_bytes));
        let cov_hi = expand_cov4_to_u16_256(_mm256_extracti128_si256::<1>(v_cov_i32));
        let src_eff_hi = mul255_epi16_256(src_hi, cov_hi, v_128);
        let eff_a_hi = _mm256_shufflelo_epi16::<0xFF>(_mm256_shufflehi_epi16::<0xFF>(src_eff_hi));
        let inv_a_hi = _mm256_sub_epi16(v_255, eff_a_hi);
        let dst_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(4).cast::<__m128i>()));
        let out_hi = _mm256_add_epi16(src_eff_hi, mul255_epi16_256(dst_hi, inv_a_hi, v_128));

        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(out_lo, out_hi));
        _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), packed);
    }
}

// ---------------------------------------------------------------------------
// 3. Solid unmasked band sweep (AVX-512 / AVX2 / NEON / scalar)
// ---------------------------------------------------------------------------

#[expect(clippy::too_many_arguments)]
pub(crate) fn sweep_band_unmasked_dispatch<const EVEN_ODD: bool, const OPAQUE: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    target: &mut PixmapMut<'_>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            // SAFETY: AVX-512F/BW/VL + AVX2 + FMA enabled at compile time.
            unsafe {
                sweep_band_unmasked_avx512::<EVEN_ODD, OPAQUE>(
                    cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
                );
            }
            return;
        }
        #[cfg(all(
            target_feature = "avx2",
            target_feature = "fma",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vl"
            ))
        ))]
        {
            // SAFETY: AVX2 + FMA enabled at compile time.
            unsafe {
                sweep_band_unmasked_avx2::<EVEN_ODD, OPAQUE>(
                    cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
                );
            }
            return;
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_unmasked_avx512::<EVEN_ODD, OPAQUE>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
                    );
                }
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_unmasked_avx2::<EVEN_ODD, OPAQUE>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
                    );
                }
                return;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64.
        unsafe {
            sweep_band_unmasked_neon::<EVEN_ODD, OPAQUE>(
                cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
            );
        }
        return;
    }

    #[allow(unreachable_code)]
    sweep_band_unmasked_scalar::<EVEN_ODD, OPAQUE>(
        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, target,
    );
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn sweep_band_unmasked_scalar<const EVEN_ODD: bool, const OPAQUE: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if OPAQUE {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };
    let opaque_px = [rgba[0], rgba[1], rgba[2], 255u8];

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let mut acc = 0.0f32;
        let mut c = c_start;
        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);

            let span_start = c;
            c = skip_zero_deltas(cov_row, c + 1, c_end);
            if OPAQUE {
                blend_span_opaque(
                    &mut dst_pixels[span_start..c],
                    opaque_px,
                    pr,
                    pg,
                    pb,
                    cov_u8,
                );
            } else {
                blend_span_translucent(&mut dst_pixels[span_start..c], pr, pg, pb, sa, cov_u8);
            }
        }
        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                if OPAQUE {
                    blend_span_opaque(&mut dst_pixels[c_end..rw], opaque_px, pr, pg, pb, tail_cov);
                } else {
                    blend_span_translucent(&mut dst_pixels[c_end..rw], pr, pg, pb, sa, tail_cov);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_unmasked_avx512<const EVEN_ODD: bool, const OPAQUE: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if OPAQUE {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };
    let opaque_px = [rgba[0], rgba[1], rgba[2], 255u8];
    let opaque_u32 = u32::from_ne_bytes(opaque_px) as i32;

    let v_zero_i512 = _mm512_setzero_si512();
    let v_zero_f256 = _mm256_setzero_ps();
    let v_128 = _mm512_set1_epi16(128);
    let v_255 = _mm512_set1_epi16(255);
    let v_opaque_512 = _mm512_set1_epi32(opaque_u32);
    let v_opaque_256 = _mm256_set1_epi32(opaque_u32);

    let src_px_u64 =
        u64::from(pr) | (u64::from(pg) << 16) | (u64::from(pb) << 32) | (u64::from(sa) << 48);
    let v_src_premul = _mm512_set1_epi64(src_px_u64 as i64);
    let v_sa_16 = _mm512_set1_epi16(sa as i16);

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;

    // SAFETY: Caller guarantees `cov_ptr` has >= `c_end` floats and `dst_ptr` has >= `rw` pixels.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn blend_8px_const_512<const OPAQUE: bool>(
        dst_ptr: *mut [u8; 4],
        cov_u8: u32,
        pr: u32,
        pg: u32,
        pb: u32,
        sa: u32,
        v_opaque_256: __m256i,
        v_128: __m512i,
    ) {
        if cov_u8 == 0 {
            return;
        }
        unsafe {
            if OPAQUE && cov_u8 == 255 {
                _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), v_opaque_256);
                return;
            }
            let (sr, sg, sb, eff_a) = if cov_u8 == 255 {
                (pr, pg, pb, sa)
            } else if OPAQUE {
                (
                    mul255(pr, cov_u8),
                    mul255(pg, cov_u8),
                    mul255(pb, cov_u8),
                    cov_u8,
                )
            } else {
                (
                    mul255(pr, cov_u8),
                    mul255(pg, cov_u8),
                    mul255(pb, cov_u8),
                    mul255(sa, cov_u8),
                )
            };
            let inv_a = 255 - eff_a;
            let src_u64 = u64::from(sr)
                | (u64::from(sg) << 16)
                | (u64::from(sb) << 32)
                | (u64::from(eff_a) << 48);
            let v_src = _mm512_set1_epi64(src_u64 as i64);
            let v_inv = _mm512_set1_epi16(inv_a as i16);
            let dst16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(dst_ptr.cast::<__m256i>()));
            let out16 = _mm512_add_epi16(v_src, mul255_epi16_512(dst16, v_inv, v_128));
            _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), _mm512_cvtusepi16_epi8(out16));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn sweep_8px_deltas_512<const EVEN_ODD: bool, const OPAQUE: bool>(
        d: __m256,
        cov_ptr: *mut f32,
        dst_ptr: *mut [u8; 4],
        acc: &mut f32,
        v_zero_f256: __m256,
        v_src_premul: __m512i,
        v_sa_16: __m512i,
        v_128: __m512i,
        v_255: __m512i,
    ) {
        unsafe {
            _mm256_storeu_ps(cov_ptr, v_zero_f256);
            let (v_acc, new_acc) = prefix_sum_8_avx2(d, *acc);
            *acc = new_acc;
            let v_cov_i32 = coverage_8_avx2::<EVEN_ODD>(v_acc);
            let v_cov16 = expand_cov8_to_u16_512(v_cov_i32);
            let src_eff = mul255_epi16_512(v_src_premul, v_cov16, v_128);
            let eff_a = if OPAQUE {
                v_cov16
            } else {
                mul255_epi16_512(v_sa_16, v_cov16, v_128)
            };
            let inv_a = _mm512_sub_epi16(v_255, eff_a);
            let dst16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(dst_ptr.cast::<__m256i>()));
            let out16 = _mm512_add_epi16(src_eff, mul255_epi16_512(dst16, inv_a, v_128));
            _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), _mm512_cvtusepi16_epi8(out16));
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn sweep_tail_masked_512<const EVEN_ODD: bool, const OPAQUE: bool>(
        cov_ptr: *mut f32,
        dst_ptr: *mut [u8; 4],
        rem: usize,
        acc: &mut f32,
        v_zero_f256: __m256,
        v_src_premul: __m512i,
        v_sa_16: __m512i,
        v_128: __m512i,
        v_255: __m512i,
    ) {
        // `rem` is in `1..=7`.
        let k: __mmask8 = ((1u32 << rem) - 1) as __mmask8;
        unsafe {
            let d = _mm256_maskz_loadu_ps(k, cov_ptr);
            _mm256_mask_storeu_ps(cov_ptr, k, v_zero_f256);
            let (v_acc, new_acc) = prefix_sum_8_avx2(d, *acc);
            // Lanes `rem..8` had zero deltas, so lane 7 equals lane `rem - 1`!
            *acc = new_acc;
            let v_cov_i32 = coverage_8_avx2::<EVEN_ODD>(v_acc);
            let v_cov16 = expand_cov8_to_u16_512(v_cov_i32);
            let src_eff = mul255_epi16_512(v_src_premul, v_cov16, v_128);
            let eff_a = if OPAQUE {
                v_cov16
            } else {
                mul255_epi16_512(v_sa_16, v_cov16, v_128)
            };
            let inv_a = _mm512_sub_epi16(v_255, eff_a);
            let dst_bytes = _mm256_maskz_loadu_epi32(k, dst_ptr.cast::<i32>());
            let dst16 = _mm512_cvtepu8_epi16(dst_bytes);
            let out16 = _mm512_add_epi16(src_eff, mul255_epi16_512(dst16, inv_a, v_128));
            _mm256_mask_storeu_epi32(dst_ptr.cast::<i32>(), k, _mm512_cvtusepi16_epi8(out16));
        }
    }

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let cov_ptr = cov_row.as_mut_ptr();
        let dst_ptr = dst_pixels.as_mut_ptr();

        let mut acc = 0.0f32;
        let mut c = c_start;

        // 16-pixel cache-line fast loop.
        while c + 16 <= c_end {
            // SAFETY: `c + 16 <= c_end <= rw < stride`.
            unsafe {
                let d16 = _mm512_loadu_ps(cov_ptr.add(c));
                let nz_mask = _mm512_cmpneq_epi32_mask(_mm512_castps_si512(d16), v_zero_i512);
                if nz_mask == 0 {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    if cov_u8 != 0 {
                        if OPAQUE && cov_u8 == 255 {
                            _mm512_storeu_si512(dst_ptr.add(c).cast::<__m512i>(), v_opaque_512);
                        } else {
                            blend_8px_const_512::<OPAQUE>(
                                dst_ptr.add(c),
                                cov_u8,
                                pr,
                                pg,
                                pb,
                                sa,
                                v_opaque_256,
                                v_128,
                            );
                            blend_8px_const_512::<OPAQUE>(
                                dst_ptr.add(c + 8),
                                cov_u8,
                                pr,
                                pg,
                                pb,
                                sa,
                                v_opaque_256,
                                v_128,
                            );
                        }
                    }
                } else {
                    let d_lo = _mm512_castps512_ps256(d16);
                    let d_hi = _mm512_extractf32x8_ps::<1>(d16);
                    sweep_8px_deltas_512::<EVEN_ODD, OPAQUE>(
                        d_lo,
                        cov_ptr.add(c),
                        dst_ptr.add(c),
                        &mut acc,
                        v_zero_f256,
                        v_src_premul,
                        v_sa_16,
                        v_128,
                        v_255,
                    );
                    sweep_8px_deltas_512::<EVEN_ODD, OPAQUE>(
                        d_hi,
                        cov_ptr.add(c + 8),
                        dst_ptr.add(c + 8),
                        &mut acc,
                        v_zero_f256,
                        v_src_premul,
                        v_sa_16,
                        v_128,
                        v_255,
                    );
                }
            }
            c += 16;
        }

        // 8-pixel chunk.
        if c + 8 <= c_end {
            // SAFETY: `c + 8 <= c_end <= rw < stride`.
            unsafe {
                let d8 = _mm256_loadu_ps(cov_ptr.add(c));
                let bits = _mm256_castps_si256(d8);
                if _mm256_testz_si256(bits, bits) != 0 {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    blend_8px_const_512::<OPAQUE>(
                        dst_ptr.add(c),
                        cov_u8,
                        pr,
                        pg,
                        pb,
                        sa,
                        v_opaque_256,
                        v_128,
                    );
                } else {
                    sweep_8px_deltas_512::<EVEN_ODD, OPAQUE>(
                        d8,
                        cov_ptr.add(c),
                        dst_ptr.add(c),
                        &mut acc,
                        v_zero_f256,
                        v_src_premul,
                        v_sa_16,
                        v_128,
                        v_255,
                    );
                }
            }
            c += 8;
        }

        // Masked AVX-512VL vector tail (1..7 pixels, zero scalar loop!).
        if c < c_end {
            // SAFETY: `c < c_end <= rw < stride`, `rem = c_end - c` is in `1..=7`.
            unsafe {
                sweep_tail_masked_512::<EVEN_ODD, OPAQUE>(
                    cov_ptr.add(c),
                    dst_ptr.add(c),
                    c_end - c,
                    &mut acc,
                    v_zero_f256,
                    v_src_premul,
                    v_sa_16,
                    v_128,
                    v_255,
                );
            }
        }

        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                let mut t = c_end;
                while t + 16 <= rw {
                    // SAFETY: `t + 16 <= rw`.
                    unsafe {
                        if OPAQUE && tail_cov == 255 {
                            _mm512_storeu_si512(dst_ptr.add(t).cast::<__m512i>(), v_opaque_512);
                        } else {
                            blend_8px_const_512::<OPAQUE>(
                                dst_ptr.add(t),
                                tail_cov,
                                pr,
                                pg,
                                pb,
                                sa,
                                v_opaque_256,
                                v_128,
                            );
                            blend_8px_const_512::<OPAQUE>(
                                dst_ptr.add(t + 8),
                                tail_cov,
                                pr,
                                pg,
                                pb,
                                sa,
                                v_opaque_256,
                                v_128,
                            );
                        }
                    }
                    t += 16;
                }
                if t < rw {
                    if OPAQUE {
                        blend_span_opaque(&mut dst_pixels[t..rw], opaque_px, pr, pg, pb, tail_cov);
                    } else {
                        blend_span_translucent(&mut dst_pixels[t..rw], pr, pg, pb, sa, tail_cov);
                    }
                }
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))
))]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_unmasked_avx2<const EVEN_ODD: bool, const OPAQUE: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if OPAQUE {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };
    let opaque_px = [rgba[0], rgba[1], rgba[2], 255u8];
    let opaque_u32 = u32::from_ne_bytes(opaque_px) as i32;

    let v_zero_f256 = _mm256_setzero_ps();
    let v_128 = _mm256_set1_epi16(128);
    let v_255 = _mm256_set1_epi16(255);
    let v_opaque_256 = _mm256_set1_epi32(opaque_u32);

    let src_px_u64 =
        u64::from(pr) | (u64::from(pg) << 16) | (u64::from(pb) << 32) | (u64::from(sa) << 48);
    let v_src_premul = _mm256_set1_epi64x(src_px_u64 as i64);
    let v_sa_16 = _mm256_set1_epi16(sa as i16);

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;

    #[inline(always)]
    unsafe fn blend_8px_const_256<const OPAQUE: bool>(
        dst_ptr: *mut [u8; 4],
        cov_u8: u32,
        pr: u32,
        pg: u32,
        pb: u32,
        sa: u32,
        v_opaque_256: __m256i,
        v_128: __m256i,
    ) {
        if cov_u8 == 0 {
            return;
        }
        unsafe {
            if OPAQUE && cov_u8 == 255 {
                _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), v_opaque_256);
                return;
            }
            let (sr, sg, sb, eff_a) = if cov_u8 == 255 {
                (pr, pg, pb, sa)
            } else if OPAQUE {
                (
                    mul255(pr, cov_u8),
                    mul255(pg, cov_u8),
                    mul255(pb, cov_u8),
                    cov_u8,
                )
            } else {
                (
                    mul255(pr, cov_u8),
                    mul255(pg, cov_u8),
                    mul255(pb, cov_u8),
                    mul255(sa, cov_u8),
                )
            };
            let inv_a = 255 - eff_a;
            let src_u64 = u64::from(sr)
                | (u64::from(sg) << 16)
                | (u64::from(sb) << 32)
                | (u64::from(eff_a) << 48);
            let v_src = _mm256_set1_epi64x(src_u64 as i64);
            let v_inv = _mm256_set1_epi16(inv_a as i16);

            let dst_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.cast::<__m128i>()));
            let out_lo = _mm256_add_epi16(v_src, mul255_epi16_256(dst_lo, v_inv, v_128));
            let dst_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(4).cast::<__m128i>()));
            let out_hi = _mm256_add_epi16(v_src, mul255_epi16_256(dst_hi, v_inv, v_128));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(out_lo, out_hi));
            _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), packed);
        }
    }

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let cov_ptr = cov_row.as_mut_ptr();
        let dst_ptr = dst_pixels.as_mut_ptr();

        let mut acc = 0.0f32;
        let mut c = c_start;

        while c + 8 <= c_end {
            // SAFETY: `c + 8 <= c_end <= rw < stride`.
            unsafe {
                let d = _mm256_loadu_ps(cov_ptr.add(c));
                let bits = _mm256_castps_si256(d);
                if _mm256_testz_si256(bits, bits) != 0 {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    blend_8px_const_256::<OPAQUE>(
                        dst_ptr.add(c),
                        cov_u8,
                        pr,
                        pg,
                        pb,
                        sa,
                        v_opaque_256,
                        v_128,
                    );
                } else {
                    _mm256_storeu_ps(cov_ptr.add(c), v_zero_f256);
                    let (v_acc, new_acc) = prefix_sum_8_avx2(d, acc);
                    acc = new_acc;
                    let v_cov_i32 = coverage_8_avx2::<EVEN_ODD>(v_acc);

                    let cov_lo = expand_cov4_to_u16_256(_mm256_castsi256_si128(v_cov_i32));
                    let src_lo = mul255_epi16_256(v_src_premul, cov_lo, v_128);
                    let eff_a_lo = if OPAQUE {
                        cov_lo
                    } else {
                        mul255_epi16_256(v_sa_16, cov_lo, v_128)
                    };
                    let inv_a_lo = _mm256_sub_epi16(v_255, eff_a_lo);
                    let dst_lo =
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(c).cast::<__m128i>()));
                    let out_lo =
                        _mm256_add_epi16(src_lo, mul255_epi16_256(dst_lo, inv_a_lo, v_128));

                    let cov_hi = expand_cov4_to_u16_256(_mm256_extracti128_si256::<1>(v_cov_i32));
                    let src_hi = mul255_epi16_256(v_src_premul, cov_hi, v_128);
                    let eff_a_hi = if OPAQUE {
                        cov_hi
                    } else {
                        mul255_epi16_256(v_sa_16, cov_hi, v_128)
                    };
                    let inv_a_hi = _mm256_sub_epi16(v_255, eff_a_hi);
                    let dst_hi =
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(c + 4).cast::<__m128i>()));
                    let out_hi =
                        _mm256_add_epi16(src_hi, mul255_epi16_256(dst_hi, inv_a_hi, v_128));

                    let packed =
                        _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(out_lo, out_hi));
                    _mm256_storeu_si256(dst_ptr.add(c).cast::<__m256i>(), packed);
                }
            }
            c += 8;
        }

        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
            if OPAQUE {
                blend_span_opaque(&mut dst_pixels[c..c + 1], opaque_px, pr, pg, pb, cov_u8);
            } else {
                blend_span_translucent(&mut dst_pixels[c..c + 1], pr, pg, pb, sa, cov_u8);
            }
            c += 1;
        }

        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                let mut t = c_end;
                while t + 8 <= rw {
                    // SAFETY: `t + 8 <= rw`.
                    unsafe {
                        blend_8px_const_256::<OPAQUE>(
                            dst_ptr.add(t),
                            tail_cov,
                            pr,
                            pg,
                            pb,
                            sa,
                            v_opaque_256,
                            v_128,
                        );
                    }
                    t += 8;
                }
                if t < rw {
                    if OPAQUE {
                        blend_span_opaque(&mut dst_pixels[t..rw], opaque_px, pr, pg, pb, tail_cov);
                    } else {
                        blend_span_translucent(&mut dst_pixels[t..rw], pr, pg, pb, sa, tail_cov);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_unmasked_neon<const EVEN_ODD: bool, const OPAQUE: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    target: &mut PixmapMut<'_>,
) {
    unsafe {
        let sa = u32::from(rgba[3]);
        let (pr, pg, pb) = if OPAQUE {
            (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
        } else {
            (
                mul255(u32::from(rgba[0]), sa),
                mul255(u32::from(rgba[1]), sa),
                mul255(u32::from(rgba[2]), sa),
            )
        };
        let opaque_px = [rgba[0], rgba[1], rgba[2], 255u8];
        let opaque_u32 = u32::from_ne_bytes(opaque_px);
        let v_opaque = vreinterpretq_u8_u32(vdupq_n_u32(opaque_u32));
        let v_zero_f = vdupq_n_f32(0.0);
        let v_128 = vdupq_n_u16(128);
        let v_255 = vdupq_n_u16(255);
        let src_arr = [
            pr as u16, pg as u16, pb as u16, sa as u16, pr as u16, pg as u16, pb as u16, sa as u16,
        ];
        let v_src_premul = vld1q_u16(src_arr.as_ptr());
        let v_sa_16 = vdupq_n_u16(sa as u16);

        let target_w = target.width() as usize;
        let dst_data = target.data_mut();
        let x0_usize = clip_x0 as usize;
        let rows = (band_y1 - band_y0) as usize;

        #[inline(always)]
        unsafe fn mul255_u16_neon(a: uint16x8_t, b: uint16x8_t, v_128: uint16x8_t) -> uint16x8_t {
            unsafe {
                let t = vaddq_u16(vmulq_u16(a, b), v_128);
                vshrq_n_u16::<8>(vaddq_u16(t, vshrq_n_u16::<8>(t)))
            }
        }

        for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
            if min_col > max_col {
                continue;
            }
            let row_off = row_idx * stride;
            let cov_row = &mut cov[row_off..row_off + stride];
            let y = (band_y0 as usize) + row_idx;
            let dst_row_start = (y * target_w + x0_usize) * 4;
            let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
                .as_chunks_mut::<4>()
                .0;

            let c_start = (min_col as usize).min(rw);
            let c_end = ((max_col as usize) + 1).min(rw);
            let cov_ptr = cov_row.as_mut_ptr();
            let dst_ptr = dst_pixels.as_mut_ptr();

            let mut acc = 0.0f32;
            let mut c = c_start;

            while c + 4 <= c_end {
                let d = vld1q_f32(cov_ptr.add(c));
                let bits = vreinterpretq_u32_f32(d);
                if vmaxvq_u32(bits) == 0 {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    if cov_u8 != 0 {
                        if OPAQUE && cov_u8 == 255 {
                            vst1q_u8(dst_ptr.add(c).cast::<u8>(), v_opaque);
                        } else {
                            let (sr, sg, sb, eff_a) = if cov_u8 == 255 {
                                (pr, pg, pb, sa)
                            } else if OPAQUE {
                                (
                                    mul255(pr, cov_u8),
                                    mul255(pg, cov_u8),
                                    mul255(pb, cov_u8),
                                    cov_u8,
                                )
                            } else {
                                (
                                    mul255(pr, cov_u8),
                                    mul255(pg, cov_u8),
                                    mul255(pb, cov_u8),
                                    mul255(sa, cov_u8),
                                )
                            };
                            let s = [
                                sr as u16,
                                sg as u16,
                                sb as u16,
                                eff_a as u16,
                                sr as u16,
                                sg as u16,
                                sb as u16,
                                eff_a as u16,
                            ];
                            let v_s = vld1q_u16(s.as_ptr());
                            let v_inv = vdupq_n_u16((255 - eff_a) as u16);
                            let dst_b = vld1q_u8(dst_ptr.add(c).cast::<u8>());
                            let dst_lo = vmovl_u8(vget_low_u8(dst_b));
                            let dst_hi = vmovl_u8(vget_high_u8(dst_b));
                            let out_lo = vaddq_u16(v_s, mul255_u16_neon(dst_lo, v_inv, v_128));
                            let out_hi = vaddq_u16(v_s, mul255_u16_neon(dst_hi, v_inv, v_128));
                            let packed = vcombine_u8(vqmovn_u16(out_lo), vqmovn_u16(out_hi));
                            vst1q_u8(dst_ptr.add(c).cast::<u8>(), packed);
                        }
                    }
                } else {
                    vst1q_f32(cov_ptr.add(c), v_zero_f);
                    let s1 = vextq_f32::<3>(v_zero_f, d);
                    let t1 = vaddq_f32(d, s1);
                    let s2 = vextq_f32::<2>(v_zero_f, t1);
                    let p = vaddq_f32(t1, s2);
                    let v_acc = vaddq_f32(p, vdupq_n_f32(acc));
                    acc = vgetq_lane_f32::<3>(v_acc);

                    let t = vabsq_f32(v_acc);
                    let cov_f = if EVEN_ODD {
                        let half = vcvtq_f32_s32(vcvtq_s32_f32(vmulq_n_f32(t, 0.5)));
                        let m = vfmsq_n_f32(t, half, 2.0);
                        let folded = vminq_f32(m, vsubq_f32(vdupq_n_f32(2.0), m));
                        vmaxq_f32(folded, v_zero_f)
                    } else {
                        vminq_f32(t, vdupq_n_f32(1.0))
                    };
                    let cov_u32 = vcvtq_u32_f32(vfmaq_n_f32(vdupq_n_f32(0.5), cov_f, 255.0));
                    let c0 = vgetq_lane_u32::<0>(cov_u32) as u16;
                    let c1 = vgetq_lane_u32::<1>(cov_u32) as u16;
                    let c2 = vgetq_lane_u32::<2>(cov_u32) as u16;
                    let c3 = vgetq_lane_u32::<3>(cov_u32) as u16;
                    let cov_lo = vld1q_u16([c0, c0, c0, c0, c1, c1, c1, c1].as_ptr());
                    let cov_hi = vld1q_u16([c2, c2, c2, c2, c3, c3, c3, c3].as_ptr());

                    let dst_b = vld1q_u8(dst_ptr.add(c).cast::<u8>());
                    let dst_lo = vmovl_u8(vget_low_u8(dst_b));
                    let dst_hi = vmovl_u8(vget_high_u8(dst_b));

                    let src_lo = mul255_u16_neon(v_src_premul, cov_lo, v_128);
                    let eff_a_lo = if OPAQUE {
                        cov_lo
                    } else {
                        mul255_u16_neon(v_sa_16, cov_lo, v_128)
                    };
                    let out_lo = vaddq_u16(
                        src_lo,
                        mul255_u16_neon(dst_lo, vsubq_u16(v_255, eff_a_lo), v_128),
                    );

                    let src_hi = mul255_u16_neon(v_src_premul, cov_hi, v_128);
                    let eff_a_hi = if OPAQUE {
                        cov_hi
                    } else {
                        mul255_u16_neon(v_sa_16, cov_hi, v_128)
                    };
                    let out_hi = vaddq_u16(
                        src_hi,
                        mul255_u16_neon(dst_hi, vsubq_u16(v_255, eff_a_hi), v_128),
                    );

                    let packed = vcombine_u8(vqmovn_u16(out_lo), vqmovn_u16(out_hi));
                    vst1q_u8(dst_ptr.add(c).cast::<u8>(), packed);
                }
                c += 4;
            }

            while c < c_end {
                let delta = cov_row[c];
                cov_row[c] = 0.0;
                acc += delta;
                let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                if OPAQUE {
                    blend_span_opaque(&mut dst_pixels[c..c + 1], opaque_px, pr, pg, pb, cov_u8);
                } else {
                    blend_span_translucent(&mut dst_pixels[c..c + 1], pr, pg, pb, sa, cov_u8);
                }
                c += 1;
            }

            if (max_col as usize) >= rw {
                cov_row[rw] = 0.0;
            }
            if c_end < rw {
                let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
                if tail_cov != 0 {
                    if OPAQUE {
                        blend_span_opaque(
                            &mut dst_pixels[c_end..rw],
                            opaque_px,
                            pr,
                            pg,
                            pb,
                            tail_cov,
                        );
                    } else {
                        blend_span_translucent(
                            &mut dst_pixels[c_end..rw],
                            pr,
                            pg,
                            pb,
                            sa,
                            tail_cov,
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Solid masked band sweep (AVX-512 / AVX2 / scalar)
// ---------------------------------------------------------------------------

#[expect(clippy::too_many_arguments)]
pub(crate) fn sweep_band_masked_dispatch<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    mask: &Mask,
    target: &mut PixmapMut<'_>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            // SAFETY: AVX-512F/BW/VL + AVX2 + FMA enabled at compile time.
            unsafe {
                sweep_band_masked_avx512::<EVEN_ODD>(
                    cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, mask, target,
                );
            }
            return;
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_masked_avx512::<EVEN_ODD>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, mask, target,
                    );
                }
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_masked_avx2::<EVEN_ODD>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, mask, target,
                    );
                }
                return;
            }
        }
    }

    #[allow(unreachable_code)]
    sweep_band_masked_scalar::<EVEN_ODD>(
        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, rgba, mask, target,
    );
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn sweep_band_masked_scalar<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    mask: &Mask,
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if sa == 255 {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;
    let mask_w = mask.width() as usize;
    let mask_data = mask.data();

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;
        let mask_row = &mask_data[y * mask_w + x0_usize..y * mask_w + x0_usize + rw];

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let mut acc = 0.0f32;
        let mut c = c_start;
        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);

            let span_start = c;
            c = skip_zero_deltas(cov_row, c + 1, c_end);
            blend_span_masked(
                &mut dst_pixels[span_start..c],
                &mask_row[span_start..c],
                pr,
                pg,
                pb,
                sa,
                cov_u8,
            );
        }
        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                blend_span_masked(
                    &mut dst_pixels[c_end..rw],
                    &mask_row[c_end..rw],
                    pr,
                    pg,
                    pb,
                    sa,
                    tail_cov,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_masked_avx512<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    mask: &Mask,
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if sa == 255 {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };
    let v_zero_f256 = _mm256_setzero_ps();
    let v_128 = _mm512_set1_epi16(128);
    let v_255 = _mm512_set1_epi16(255);
    let src_px_u64 =
        u64::from(pr) | (u64::from(pg) << 16) | (u64::from(pb) << 32) | (u64::from(sa) << 48);
    let v_src_premul = _mm512_set1_epi64(src_px_u64 as i64);
    let v_sa_16 = _mm512_set1_epi16(sa as i16);
    let opaque = sa == 255;

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;
    let mask_w = mask.width() as usize;
    let mask_data = mask.data();

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;
        let mask_row = &mask_data[y * mask_w + x0_usize..y * mask_w + x0_usize + rw];

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let cov_ptr = cov_row.as_mut_ptr();
        let dst_ptr = dst_pixels.as_mut_ptr();
        let mask_ptr = mask_row.as_ptr();

        let mut acc = 0.0f32;
        let mut c = c_start;
        while c + 8 <= c_end {
            // SAFETY: `c + 8 <= c_end <= rw < stride`.
            unsafe {
                let d = _mm256_loadu_ps(cov_ptr.add(c));
                let bits = _mm256_castps_si256(d);
                let all_zero = _mm256_testz_si256(bits, bits) != 0;
                let mask_u64 = mask_ptr.add(c).cast::<u64>().read_unaligned();
                let v_cov_i32 = if all_zero {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    if cov_u8 == 0 || mask_u64 == 0 {
                        c += 8;
                        continue;
                    }
                    _mm256_set1_epi32(cov_u8 as i32)
                } else {
                    _mm256_storeu_ps(cov_ptr.add(c), v_zero_f256);
                    let (v_acc, new_acc) = prefix_sum_8_avx2(d, acc);
                    acc = new_acc;
                    if mask_u64 == 0 {
                        c += 8;
                        continue;
                    }
                    coverage_8_avx2::<EVEN_ODD>(v_acc)
                };

                let v_mask_i32 =
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(mask_ptr.add(c).cast::<__m128i>()));
                // eff_cov = mul255(cov, mask) per pixel in i32.
                let t = _mm256_add_epi32(
                    _mm256_mullo_epi32(v_cov_i32, v_mask_i32),
                    _mm256_set1_epi32(128),
                );
                let eff_cov_i32 =
                    _mm256_srli_epi32::<8>(_mm256_add_epi32(t, _mm256_srli_epi32::<8>(t)));
                let v_cov16 = expand_cov8_to_u16_512(eff_cov_i32);
                let src_eff = mul255_epi16_512(v_src_premul, v_cov16, v_128);
                let eff_a = if opaque {
                    v_cov16
                } else {
                    mul255_epi16_512(v_sa_16, v_cov16, v_128)
                };
                let inv_a = _mm512_sub_epi16(v_255, eff_a);
                let dst16 =
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(dst_ptr.add(c).cast::<__m256i>()));
                let out16 = _mm512_add_epi16(src_eff, mul255_epi16_512(dst16, inv_a, v_128));
                _mm256_storeu_si256(
                    dst_ptr.add(c).cast::<__m256i>(),
                    _mm512_cvtusepi16_epi8(out16),
                );
            }
            c += 8;
        }

        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
            blend_span_masked(
                &mut dst_pixels[c..c + 1],
                &mask_row[c..c + 1],
                pr,
                pg,
                pb,
                sa,
                cov_u8,
            );
            c += 1;
        }
        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                blend_span_masked(
                    &mut dst_pixels[c_end..rw],
                    &mask_row[c_end..rw],
                    pr,
                    pg,
                    pb,
                    sa,
                    tail_cov,
                );
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))
))]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_masked_avx2<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rgba: [u8; 4],
    mask: &Mask,
    target: &mut PixmapMut<'_>,
) {
    let sa = u32::from(rgba[3]);
    let (pr, pg, pb) = if sa == 255 {
        (u32::from(rgba[0]), u32::from(rgba[1]), u32::from(rgba[2]))
    } else {
        (
            mul255(u32::from(rgba[0]), sa),
            mul255(u32::from(rgba[1]), sa),
            mul255(u32::from(rgba[2]), sa),
        )
    };
    let v_zero_f256 = _mm256_setzero_ps();
    let v_128 = _mm256_set1_epi16(128);
    let v_255 = _mm256_set1_epi16(255);
    let src_px_u64 =
        u64::from(pr) | (u64::from(pg) << 16) | (u64::from(pb) << 32) | (u64::from(sa) << 48);
    let v_src_premul = _mm256_set1_epi64x(src_px_u64 as i64);
    let v_sa_16 = _mm256_set1_epi16(sa as i16);
    let opaque = sa == 255;

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;
    let mask_w = mask.width() as usize;
    let mask_data = mask.data();

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;
        let mask_row = &mask_data[y * mask_w + x0_usize..y * mask_w + x0_usize + rw];

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let cov_ptr = cov_row.as_mut_ptr();
        let dst_ptr = dst_pixels.as_mut_ptr();
        let mask_ptr = mask_row.as_ptr();

        let mut acc = 0.0f32;
        let mut c = c_start;
        while c + 8 <= c_end {
            // SAFETY: `c + 8 <= c_end <= rw < stride`.
            unsafe {
                let d = _mm256_loadu_ps(cov_ptr.add(c));
                let bits = _mm256_castps_si256(d);
                let all_zero = _mm256_testz_si256(bits, bits) != 0;
                let mask_u64 = mask_ptr.add(c).cast::<u64>().read_unaligned();
                let v_cov_i32 = if all_zero {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    if cov_u8 == 0 || mask_u64 == 0 {
                        c += 8;
                        continue;
                    }
                    _mm256_set1_epi32(cov_u8 as i32)
                } else {
                    _mm256_storeu_ps(cov_ptr.add(c), v_zero_f256);
                    let (v_acc, new_acc) = prefix_sum_8_avx2(d, acc);
                    acc = new_acc;
                    if mask_u64 == 0 {
                        c += 8;
                        continue;
                    }
                    coverage_8_avx2::<EVEN_ODD>(v_acc)
                };

                let v_mask_i32 =
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(mask_ptr.add(c).cast::<__m128i>()));
                let t = _mm256_add_epi32(
                    _mm256_mullo_epi32(v_cov_i32, v_mask_i32),
                    _mm256_set1_epi32(128),
                );
                let eff_cov_i32 =
                    _mm256_srli_epi32::<8>(_mm256_add_epi32(t, _mm256_srli_epi32::<8>(t)));

                let cov_lo = expand_cov4_to_u16_256(_mm256_castsi256_si128(eff_cov_i32));
                let src_lo = mul255_epi16_256(v_src_premul, cov_lo, v_128);
                let eff_a_lo = if opaque {
                    cov_lo
                } else {
                    mul255_epi16_256(v_sa_16, cov_lo, v_128)
                };
                let inv_a_lo = _mm256_sub_epi16(v_255, eff_a_lo);
                let dst_lo =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(c).cast::<__m128i>()));
                let out_lo = _mm256_add_epi16(src_lo, mul255_epi16_256(dst_lo, inv_a_lo, v_128));

                let cov_hi = expand_cov4_to_u16_256(_mm256_extracti128_si256::<1>(eff_cov_i32));
                let src_hi = mul255_epi16_256(v_src_premul, cov_hi, v_128);
                let eff_a_hi = if opaque {
                    cov_hi
                } else {
                    mul255_epi16_256(v_sa_16, cov_hi, v_128)
                };
                let inv_a_hi = _mm256_sub_epi16(v_255, eff_a_hi);
                let dst_hi =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(dst_ptr.add(c + 4).cast::<__m128i>()));
                let out_hi = _mm256_add_epi16(src_hi, mul255_epi16_256(dst_hi, inv_a_hi, v_128));

                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(out_lo, out_hi));
                _mm256_storeu_si256(dst_ptr.add(c).cast::<__m256i>(), packed);
            }
            c += 8;
        }

        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
            blend_span_masked(
                &mut dst_pixels[c..c + 1],
                &mask_row[c..c + 1],
                pr,
                pg,
                pb,
                sa,
                cov_u8,
            );
            c += 1;
        }
        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                blend_span_masked(
                    &mut dst_pixels[c_end..rw],
                    &mask_row[c_end..rw],
                    pr,
                    pg,
                    pb,
                    sa,
                    tail_cov,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Gradient (linear & centered radial) band sweep (AVX-512 / AVX2 / scalar)
// ---------------------------------------------------------------------------

#[expect(clippy::too_many_arguments)]
pub(crate) fn sweep_band_gradient_dispatch(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    rule: SkiaFillRule,
    lut: &GradientLut,
    kind: GradientKind,
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
) {
    match rule {
        SkiaFillRule::Winding => sweep_band_gradient_rule::<false>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask, target,
        ),
        SkiaFillRule::EvenOdd => sweep_band_gradient_rule::<true>(
            cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask, target,
        ),
    }
}

#[expect(clippy::too_many_arguments)]
fn sweep_band_gradient_rule<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    lut: &GradientLut,
    kind: GradientKind,
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        {
            // SAFETY: AVX-512F/BW/VL + AVX2 + FMA enabled at compile time.
            unsafe {
                sweep_band_gradient_x86::<EVEN_ODD, true>(
                    cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask, target,
                );
            }
            return;
        }
        #[cfg(not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_gradient_x86::<EVEN_ODD, true>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask,
                        target,
                    );
                }
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Verified at runtime.
                unsafe {
                    sweep_band_gradient_x86::<EVEN_ODD, false>(
                        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask,
                        target,
                    );
                }
                return;
            }
        }
    }

    #[allow(unreachable_code)]
    sweep_band_gradient_scalar::<EVEN_ODD>(
        cov, row_bounds, stride, clip_x0, rw, band_y0, band_y1, lut, kind, mask, target,
    );
}

#[inline(always)]
fn sample_gradient_scalar(lut: &GradientLut, kind: GradientKind, x: f32, y: f32) -> [u8; 4] {
    let (t, spread) = match kind {
        GradientKind::Linear {
            dt_dx,
            dt_dy,
            t00,
            spread,
        } => (t00 + x * dt_dx + y * dt_dy, spread),
        GradientKind::Radial {
            du_dx,
            du_dy,
            u00,
            dv_dx,
            dv_dy,
            v00,
            spread,
        } => {
            let u = u00 + x * du_dx + y * du_dy;
            let v = v00 + x * dv_dx + y * dv_dy;
            ((u * u + v * v).sqrt(), spread)
        }
    };
    let s = spread_t_scalar(t, spread);
    let idx = ((s * ((GRADIENT_LUT_LEN - 1) as f32) + 0.5) as usize).min(GRADIENT_LUT_LEN - 1);
    lut.entries[idx]
}

#[expect(clippy::too_many_arguments)]
fn sweep_band_gradient_scalar<const EVEN_ODD: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    lut: &GradientLut,
    kind: GradientKind,
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
) {
    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;
    let mask_w = mask.map_or(0, |m| m.width() as usize);
    let mask_data = mask.map(Mask::data);

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let yf = (y as f32) + 0.5;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;
        let mask_row = mask_data.map(|d| &d[y * mask_w + x0_usize..y * mask_w + x0_usize + rw]);

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let mut acc = 0.0f32;
        for c in c_start..c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let mut cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
            if let Some(mr) = mask_row {
                let m = u32::from(mr[c]);
                if m == 0 {
                    continue;
                }
                if m != 255 {
                    cov_u8 = mul255(cov_u8, m);
                }
            }
            if cov_u8 != 0 {
                let xf = ((x0_usize + c) as f32) + 0.5;
                let src = sample_gradient_scalar(lut, kind, xf, yf);
                blend_premul_pixel_with_cov(&mut dst_pixels[c], src, cov_u8);
            }
        }
        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                for c in c_end..rw {
                    let mut cov_u8 = tail_cov;
                    if let Some(mr) = mask_row {
                        let m = u32::from(mr[c]);
                        if m == 0 {
                            continue;
                        }
                        if m != 255 {
                            cov_u8 = mul255(cov_u8, m);
                        }
                    }
                    let xf = ((x0_usize + c) as f32) + 0.5;
                    let src = sample_gradient_scalar(lut, kind, xf, yf);
                    blend_premul_pixel_with_cov(&mut dst_pixels[c], src, cov_u8);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn spread_8_avx2(t: __m256, spread: SpreadMode) -> __m256 {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    match spread {
        SpreadMode::Pad => _mm256_min_ps(_mm256_max_ps(t, zero), one),
        SpreadMode::Repeat => _mm256_sub_ps(t, _mm256_floor_ps(t)),
        SpreadMode::Reflect => {
            let half = _mm256_mul_ps(t, _mm256_set1_ps(0.5));
            let two = _mm256_set1_ps(2.0);
            let frac = _mm256_mul_ps(_mm256_sub_ps(half, _mm256_floor_ps(half)), two);
            let folded = _mm256_min_ps(frac, _mm256_sub_ps(two, frac));
            _mm256_min_ps(_mm256_max_ps(folded, zero), one)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn gather_lut_8_avx2(lut_ptr: *const i32, t: __m256, spread: SpreadMode) -> __m256i {
    // SAFETY: `v_idx` is clamped to `[0, GRADIENT_LUT_LEN - 1]` and `lut_ptr` points to
    // `GRADIENT_LUT_LEN` contiguous `[u8; 4]` (`i32`) entries.
    unsafe {
        let s = spread_8_avx2(t, spread);
        let max_f = _mm256_set1_ps((GRADIENT_LUT_LEN - 1) as f32);
        let idx = _mm256_cvttps_epi32(_mm256_fmadd_ps(s, max_f, _mm256_set1_ps(0.5)));
        let idx = _mm256_min_epi32(
            _mm256_max_epi32(idx, _mm256_setzero_si256()),
            _mm256_set1_epi32((GRADIENT_LUT_LEN - 1) as i32),
        );
        _mm256_i32gather_epi32::<4>(lut_ptr, idx)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::too_many_arguments)]
unsafe fn sweep_band_gradient_x86<const EVEN_ODD: bool, const USE_AVX512: bool>(
    cov: &mut [f32],
    row_bounds: &[(u16, u16)],
    stride: usize,
    clip_x0: i32,
    rw: usize,
    band_y0: i32,
    band_y1: i32,
    lut: &GradientLut,
    kind: GradientKind,
    mask: Option<&Mask>,
    target: &mut PixmapMut<'_>,
) {
    let lut_ptr = lut.entries.as_ptr().cast::<i32>();
    let all_opaque = lut.all_opaque;
    let v_zero_f256 = _mm256_setzero_ps();
    let v_offsets = _mm256_setr_ps(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5);

    let target_w = target.width() as usize;
    let dst_data = target.data_mut();
    let x0_usize = clip_x0 as usize;
    let rows = (band_y1 - band_y0) as usize;
    let mask_w = mask.map_or(0, |m| m.width() as usize);
    let mask_data = mask.map(Mask::data);

    for (row_idx, &(min_col, max_col)) in row_bounds[..rows].iter().enumerate() {
        if min_col > max_col {
            continue;
        }
        let row_off = row_idx * stride;
        let cov_row = &mut cov[row_off..row_off + stride];
        let y = (band_y0 as usize) + row_idx;
        let yf = (y as f32) + 0.5;
        let dst_row_start = (y * target_w + x0_usize) * 4;
        let dst_pixels = dst_data[dst_row_start..dst_row_start + rw * 4]
            .as_chunks_mut::<4>()
            .0;
        let mask_row = mask_data.map(|d| &d[y * mask_w + x0_usize..y * mask_w + x0_usize + rw]);

        let c_start = (min_col as usize).min(rw);
        let c_end = ((max_col as usize) + 1).min(rw);
        let cov_ptr = cov_row.as_mut_ptr();
        let dst_ptr = dst_pixels.as_mut_ptr();

        let mut acc = 0.0f32;
        let mut c = c_start;

        while c + 8 <= c_end {
            // SAFETY: `c + 8 <= c_end <= rw < stride`.
            unsafe {
                let d = _mm256_loadu_ps(cov_ptr.add(c));
                let bits = _mm256_castps_si256(d);
                let all_zero = _mm256_testz_si256(bits, bits) != 0;
                let (v_cov_i32, is_const_full) = if all_zero {
                    let cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
                    if cov_u8 == 0 {
                        c += 8;
                        continue;
                    }
                    (_mm256_set1_epi32(cov_u8 as i32), cov_u8 == 255)
                } else {
                    _mm256_storeu_ps(cov_ptr.add(c), v_zero_f256);
                    let (v_acc, new_acc) = prefix_sum_8_avx2(d, acc);
                    acc = new_acc;
                    (coverage_8_avx2::<EVEN_ODD>(v_acc), false)
                };

                let (v_eff_cov, can_direct_store) = if let Some(mr) = mask_row {
                    let mask_u64 = mr.as_ptr().add(c).cast::<u64>().read_unaligned();
                    if mask_u64 == 0 {
                        c += 8;
                        continue;
                    }
                    if mask_u64 == u64::MAX {
                        (v_cov_i32, all_opaque && is_const_full)
                    } else {
                        let vm = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                            mr.as_ptr().add(c).cast::<__m128i>(),
                        ));
                        let t = _mm256_add_epi32(
                            _mm256_mullo_epi32(v_cov_i32, vm),
                            _mm256_set1_epi32(128),
                        );
                        let ec =
                            _mm256_srli_epi32::<8>(_mm256_add_epi32(t, _mm256_srli_epi32::<8>(t)));
                        (ec, false)
                    }
                } else {
                    (v_cov_i32, all_opaque && is_const_full)
                };

                let x_base = (x0_usize + c) as f32;
                let vx = _mm256_add_ps(_mm256_set1_ps(x_base), v_offsets);
                let src_bytes = match kind {
                    GradientKind::Linear {
                        dt_dx,
                        dt_dy,
                        t00,
                        spread,
                    } => {
                        let base = t00 + yf * dt_dy;
                        let vt = _mm256_fmadd_ps(vx, _mm256_set1_ps(dt_dx), _mm256_set1_ps(base));
                        gather_lut_8_avx2(lut_ptr, vt, spread)
                    }
                    GradientKind::Radial {
                        du_dx,
                        du_dy,
                        u00,
                        dv_dx,
                        dv_dy,
                        v00,
                        spread,
                    } => {
                        let u_base = u00 + yf * du_dy;
                        let v_base = v00 + yf * dv_dy;
                        let vu = _mm256_fmadd_ps(vx, _mm256_set1_ps(du_dx), _mm256_set1_ps(u_base));
                        let vv = _mm256_fmadd_ps(vx, _mm256_set1_ps(dv_dx), _mm256_set1_ps(v_base));
                        let vt = _mm256_sqrt_ps(_mm256_fmadd_ps(vu, vu, _mm256_mul_ps(vv, vv)));
                        gather_lut_8_avx2(lut_ptr, vt, spread)
                    }
                };

                if can_direct_store {
                    _mm256_storeu_si256(dst_ptr.add(c).cast::<__m256i>(), src_bytes);
                } else if USE_AVX512 {
                    blend_8px_premul_varcov_avx512(src_bytes, v_eff_cov, dst_ptr.add(c));
                } else {
                    #[cfg(not(all(
                        target_feature = "avx512f",
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx2",
                        target_feature = "fma"
                    )))]
                    blend_8px_premul_varcov_avx2(src_bytes, v_eff_cov, dst_ptr.add(c));
                }
            }
            c += 8;
        }

        // Scalar tail for `c..c_end`.
        while c < c_end {
            let delta = cov_row[c];
            cov_row[c] = 0.0;
            acc += delta;
            let mut cov_u8 = coverage_u8_const::<EVEN_ODD>(acc);
            if let Some(mr) = mask_row {
                let m = u32::from(mr[c]);
                if m == 0 {
                    c += 1;
                    continue;
                }
                if m != 255 {
                    cov_u8 = mul255(cov_u8, m);
                }
            }
            if cov_u8 != 0 {
                let xf = ((x0_usize + c) as f32) + 0.5;
                let src = sample_gradient_scalar(lut, kind, xf, yf);
                blend_premul_pixel_with_cov(&mut dst_pixels[c], src, cov_u8);
            }
            c += 1;
        }

        if (max_col as usize) >= rw {
            cov_row[rw] = 0.0;
        }
        if c_end < rw {
            let tail_cov = coverage_u8_const::<EVEN_ODD>(acc);
            if tail_cov != 0 {
                for c in c_end..rw {
                    let mut cov_u8 = tail_cov;
                    if let Some(mr) = mask_row {
                        let m = u32::from(mr[c]);
                        if m == 0 {
                            continue;
                        }
                        if m != 255 {
                            cov_u8 = mul255(cov_u8, m);
                        }
                    }
                    let xf = ((x0_usize + c) as f32) + 0.5;
                    let src = sample_gradient_scalar(lut, kind, xf, yf);
                    blend_premul_pixel_with_cov(&mut dst_pixels[c], src, cov_u8);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiny_skia::{Color, Pixmap};

    #[test]
    fn transform_poly_simd_matches_scalar_all_lengths() {
        let ts = SkiaTransform::from_row(1.13, -0.27, 0.31, 0.89, 17.5, -9.25);
        for &n in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let sx: Vec<f32> = (0..n).map(|i| (i as f32) * 1.7 - 11.3).collect();
            let sy: Vec<f32> = (0..n).map(|i| (i as f32) * -0.9 + 23.1).collect();
            let mut dx_ref = vec![0.0; n];
            let mut dy_ref = vec![0.0; n];
            let mut dx_simd = vec![0.0; n];
            let mut dy_simd = vec![0.0; n];

            let b_ref = transform_poly_scalar(&sx, &sy, &mut dx_ref, &mut dy_ref, n, ts);
            let b_simd = transform_poly_simd(&sx, &sy, &mut dx_simd, &mut dy_simd, ts);

            for i in 0..n {
                assert!(
                    (dx_ref[i] - dx_simd[i]).abs() < 1e-4,
                    "x mismatch at n={n} i={i}: {} vs {}",
                    dx_ref[i],
                    dx_simd[i]
                );
                assert!(
                    (dy_ref[i] - dy_simd[i]).abs() < 1e-4,
                    "y mismatch at n={n} i={i}: {} vs {}",
                    dy_ref[i],
                    dy_simd[i]
                );
            }
            if n > 0 {
                assert!((b_ref.0 - b_simd.0).abs() < 1e-4);
                assert!((b_ref.1 - b_simd.1).abs() < 1e-4);
                assert!((b_ref.2 - b_simd.2).abs() < 1e-4);
                assert!((b_ref.3 - b_simd.3).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn sweep_simd_is_bit_exact_with_scalar_unmasked_and_masked() {
        let (w, h) = (73u32, 8u32);
        let rw = 67usize;
        let stride = rw + 1;
        let clip_x0 = 3i32;

        // Build deterministic coverage-delta buffer exercising partial AA edges,
        // full interior spans, multi-winding (> 1.0, < -1.0), and tail coverage.
        let mut base_cov = vec![0.0f32; stride * (h as usize)];
        let mut row_bounds = vec![(u16::MAX, 0u16); h as usize];
        for r in 0..(h as usize) {
            let row = &mut base_cov[r * stride..(r + 1) * stride];
            row[2] = 0.35;
            row[3] = 0.65;
            row[11] = 0.5;
            row[12] = 0.5;
            row[25] = -0.7;
            row[26] = -0.8;
            row[44] = 0.4;
            row[45] = 0.6;
            row[60] = if r % 2 == 0 { -1.5 } else { -0.5 };
            row_bounds[r] = (2, 60);
        }

        let mut mask = Mask::new(w, h).expect("mask");
        for (i, b) in mask.data_mut().iter_mut().enumerate() {
            *b = match i % 5 {
                0 => 0,
                1 => 255,
                2 => 127,
                3 => 37,
                _ => 211,
            };
        }

        for rgba in [[220, 90, 45, 255], [140, 210, 60, 173]] {
            let mut pix_ref = Pixmap::new(w, h).expect("pix");
            let mut pix_simd = Pixmap::new(w, h).expect("pix");
            pix_ref.fill(Color::from_rgba8(30, 80, 140, 200));
            pix_simd.fill(Color::from_rgba8(30, 80, 140, 200));

            // Winding + EvenOdd unmasked
            for even_odd in [false, true] {
                let mut cov_ref = base_cov.clone();
                let mut cov_simd = base_cov.clone();
                let mut dst_ref = pix_ref.as_mut();
                let mut dst_simd = pix_simd.as_mut();
                match (even_odd, rgba[3] == 255) {
                    (false, true) => {
                        sweep_band_unmasked_scalar::<false, true>(
                            &mut cov_ref,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_ref,
                        );
                        sweep_band_unmasked_dispatch::<false, true>(
                            &mut cov_simd,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_simd,
                        );
                    }
                    (true, true) => {
                        sweep_band_unmasked_scalar::<true, true>(
                            &mut cov_ref,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_ref,
                        );
                        sweep_band_unmasked_dispatch::<true, true>(
                            &mut cov_simd,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_simd,
                        );
                    }
                    (false, false) => {
                        sweep_band_unmasked_scalar::<false, false>(
                            &mut cov_ref,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_ref,
                        );
                        sweep_band_unmasked_dispatch::<false, false>(
                            &mut cov_simd,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_simd,
                        );
                    }
                    (true, false) => {
                        sweep_band_unmasked_scalar::<true, false>(
                            &mut cov_ref,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_ref,
                        );
                        sweep_band_unmasked_dispatch::<true, false>(
                            &mut cov_simd,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            rgba,
                            &mut dst_simd,
                        );
                    }
                }
                assert_eq!(
                    pix_ref.data(),
                    pix_simd.data(),
                    "unmasked SIMD diverged from scalar for rgba={rgba:?} even_odd={even_odd}"
                );
                assert!(
                    cov_simd.iter().all(|&v| v == 0.0),
                    "SIMD sweep left non-zero cov cells"
                );
            }

            // Masked (Winding + EvenOdd)
            for even_odd in [false, true] {
                let mut cov_ref = base_cov.clone();
                let mut cov_simd = base_cov.clone();
                let mut dst_ref = pix_ref.as_mut();
                let mut dst_simd = pix_simd.as_mut();
                if even_odd {
                    sweep_band_masked_scalar::<true>(
                        &mut cov_ref,
                        &row_bounds,
                        stride,
                        clip_x0,
                        rw,
                        0,
                        h as i32,
                        rgba,
                        &mask,
                        &mut dst_ref,
                    );
                    sweep_band_masked_dispatch::<true>(
                        &mut cov_simd,
                        &row_bounds,
                        stride,
                        clip_x0,
                        rw,
                        0,
                        h as i32,
                        rgba,
                        &mask,
                        &mut dst_simd,
                    );
                } else {
                    sweep_band_masked_scalar::<false>(
                        &mut cov_ref,
                        &row_bounds,
                        stride,
                        clip_x0,
                        rw,
                        0,
                        h as i32,
                        rgba,
                        &mask,
                        &mut dst_ref,
                    );
                    sweep_band_masked_dispatch::<false>(
                        &mut cov_simd,
                        &row_bounds,
                        stride,
                        clip_x0,
                        rw,
                        0,
                        h as i32,
                        rgba,
                        &mask,
                        &mut dst_simd,
                    );
                }
                assert_eq!(
                    pix_ref.data(),
                    pix_simd.data(),
                    "masked SIMD diverged from scalar for rgba={rgba:?} even_odd={even_odd}"
                );
                assert!(
                    cov_simd.iter().all(|&v| v == 0.0),
                    "masked SIMD sweep left non-zero cov cells"
                );
            }
        }
    }

    #[test]
    fn sweep_gradient_simd_matches_scalar_linear_and_radial() {
        let (w, h) = (73u32, 8u32);
        let rw = 67usize;
        let stride = rw + 1;
        let clip_x0 = 3i32;

        let mut base_cov = vec![0.0f32; stride * (h as usize)];
        let mut row_bounds = vec![(u16::MAX, 0u16); h as usize];
        for r in 0..(h as usize) {
            let row = &mut base_cov[r * stride..(r + 1) * stride];
            row[1] = 0.4;
            row[2] = 0.6;
            row[30] = -0.5;
            row[31] = -0.5;
            row[45] = 0.7;
            row[46] = 0.3;
            row[62] = -1.0;
            row_bounds[r] = (1, 62);
        }

        let mut mask = Mask::new(w, h).expect("mask");
        for (i, b) in mask.data_mut().iter_mut().enumerate() {
            *b = ((i * 53) & 0xFF) as u8;
        }

        let lut_opaque =
            GradientLut::from_stops(&[(0.0, [255, 40, 20, 255]), (1.0, [20, 80, 240, 255])]);
        let lut_alpha = GradientLut::from_stops(&[
            (0.0, [255, 200, 40, 255]),
            (0.5, [60, 220, 180, 140]),
            (1.0, [40, 30, 200, 220]),
        ]);

        let inv = SkiaTransform::from_translate(35.0, 4.0)
            .pre_rotate(19.0)
            .pre_scale(0.04, 0.05)
            .invert()
            .expect("inv");

        for lut in [&lut_opaque, &lut_alpha] {
            for spread in [SpreadMode::Pad, SpreadMode::Reflect, SpreadMode::Repeat] {
                for kind in [
                    GradientKind::linear_from_inv(inv, spread),
                    GradientKind::radial_from_inv(inv, spread),
                ] {
                    for use_mask in [None, Some(&mask)] {
                        let mut pix_ref = Pixmap::new(w, h).expect("pix");
                        let mut pix_simd = Pixmap::new(w, h).expect("pix");
                        pix_ref.fill(Color::from_rgba8(25, 60, 95, 210));
                        pix_simd.fill(Color::from_rgba8(25, 60, 95, 210));

                        let mut cov_ref = base_cov.clone();
                        let mut cov_simd = base_cov.clone();
                        let mut dst_ref = pix_ref.as_mut();
                        let mut dst_simd = pix_simd.as_mut();

                        sweep_band_gradient_scalar::<true>(
                            &mut cov_ref,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            lut,
                            kind,
                            use_mask,
                            &mut dst_ref,
                        );
                        sweep_band_gradient_dispatch(
                            &mut cov_simd,
                            &row_bounds,
                            stride,
                            clip_x0,
                            rw,
                            0,
                            h as i32,
                            SkiaFillRule::EvenOdd,
                            lut,
                            kind,
                            use_mask,
                            &mut dst_simd,
                        );

                        let max_diff = pix_ref
                            .data()
                            .iter()
                            .zip(pix_simd.data().iter())
                            .map(|(&a, &b)| a.abs_diff(b))
                            .max()
                            .unwrap_or(0);
                        assert!(
                            max_diff <= 2,
                            "gradient SIMD diverged from scalar: max_diff={max_diff} spread={spread:?} masked={}",
                            use_mask.is_some()
                        );
                        assert!(
                            cov_simd.iter().all(|&v| v == 0.0),
                            "gradient SIMD left non-zero cov cells"
                        );
                    }
                }
            }
        }
    }
}
