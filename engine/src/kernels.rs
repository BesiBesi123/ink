//! CPU kernels: activations quantized to Q8_0 blocks (as ggml does), integer dot products against Q8_0 and NVFP4
//! weight rows with AVX2. The weights are streamed once per matmul; everything else stays in cache.

use std::arch::x86_64::*;
use std::sync::OnceLock;

/// E2M1 values times 2 (the UE4M3 scale carries the 0.5), as ggml's kvalues_fp4.
static KV_FP4_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

pub fn f16_lut() -> &'static [f32] {
    static L: OnceLock<Vec<f32>> = OnceLock::new();
    L.get_or_init(|| (0..=u16::MAX).map(|h| half::f16::from_bits(h).to_f32()).collect())
}

pub fn ue4m3_lut() -> &'static [f32; 256] {
    static L: OnceLock<[f32; 256]> = OnceLock::new();
    L.get_or_init(|| {
        let mut t = [0f32; 256];
        for (x, v) in t.iter_mut().enumerate() {
            let x = x as u8;
            if x == 0 || x == 0x7f {
                continue;
            }
            let e = ((x >> 3) & 0xf) as i32;
            let m = (x & 7) as f32;
            let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            *v = raw * 0.5;
        }
        t
    })
}

/// One token's activation in Q8_0 form: a scale per 32 values and the int8 values.
pub struct Q8 {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

/// ggml's quantize_row_q8_0_ref: scale amax/127 rounded to f16, values rounded to nearest.
pub fn quantize_q8(x: &[f32]) -> Q8 {
    let lut = f16_lut();
    let nb = x.len() / 32;
    let mut d = Vec::with_capacity(nb);
    let mut q = vec![0i8; x.len()];
    for (b, (xb, qb)) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)).enumerate() {
        let _ = b;
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let dd = amax / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        for (o, v) in qb.iter_mut().zip(xb) {
            *o = (v * id).round() as i8;
        }
        d.push(lut[half::f16::from_f32(dd).to_bits() as usize]);
    }
    Q8 { d, q }
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// signed int8 x int8 -> 8 x i32 partial sums (ggml's mul_sum_i8_pairs)
#[inline(always)]
unsafe fn dot_i8(w: __m256i, a: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(w, w);
    let sy = _mm256_sign_epi8(a, w);
    let p16 = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)))
}

/// Q8_0 weight row (34-byte blocks) . Q8_0 activation
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0(w: &[u8], a: &Q8) -> f32 {
    let lut = f16_lut();
    let mut acc = _mm256_setzero_ps();
    let wp = w.as_ptr();
    let ap = a.q.as_ptr();
    for b in 0..a.d.len() {
        let blk = wp.add(b * 34);
        let dw = lut[u16::from_le_bytes([*blk, *blk.add(1)]) as usize];
        let qw = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let qa = _mm256_loadu_si256(ap.add(b * 32) as *const __m256i);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * a.d[b]), dot_i8(qw, qa), acc);
    }
    hsum(acc)
}

/// NVFP4 weight row (36-byte blocks of 64: 4 UE4M3 scales + 32 nibble bytes) . Q8_0 activation
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_nvfp4(w: &[u8], a: &Q8) -> f32 {
    let sc = ue4m3_lut();
    let lut = _mm_loadu_si128(KV_FP4_I8.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let wp = w.as_ptr();
    let ap = a.q.as_ptr();
    for b in 0..a.d.len() / 2 {
        let blk = wp.add(b * 36);
        for h in 0..2 {
            // sub-blocks 2h and 2h+1: 16 bytes, low nibbles = first 8 values, high nibbles = last 8, per 8 bytes
            let bytes = _mm_loadu_si128(blk.add(4 + 16 * h) as *const __m128i);
            let lo = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m4));
            let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m4));
            let qw = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
            let qa = _mm256_loadu_si256(ap.add((2 * b + h) * 32) as *const __m256i);
            let da = a.d[2 * b + h];
            let s = _mm256_set_m128(_mm_set1_ps(sc[*blk.add(2 * h + 1) as usize] * da), _mm_set1_ps(sc[*blk.add(2 * h) as usize] * da));
            acc = _mm256_fmadd_ps(s, dot_i8(qw, qa), acc);
        }
    }
    hsum(acc)
}
