//! Reference dequantisers for the block formats in Qwen4-35B-A3B UD-IQ4_XS (and Q4_0): plain scalar Rust, one row at
//! a time. They define what the fast kernels must reproduce; tests compare them with gguf-py (`tools/dequant_check.py`).
//! Layouts: ggml-common.h (block_q4_0, block_q4_K, block_q5_K, block_q6_K, block_iq4_nl, block_iq4_xs).

use crate::gguf::GType;

#[inline]
fn f16(b: &[u8]) -> f32 {
    crate::model::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// The non-linear 4-bit grid shared by IQ4_NL and IQ4_XS.
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Q4_K / Q5_K: the j-th 6-bit (scale, min) pair packed into 12 bytes.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantise one row (`out.len()` values) of `ty` from its bytes `d`. Panics on a type it does not know.
pub fn dequant_row(ty: GType, d: &[u8], out: &mut [f32]) {
    match ty {
        GType::Q4_0 => {
            for (y, b) in out.chunks_exact_mut(32).zip(d.chunks_exact(18)) {
                let s = f16(b);
                for j in 0..16 {
                    y[j] = s * ((b[2 + j] & 0x0F) as i32 - 8) as f32;
                    y[j + 16] = s * ((b[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        GType::Q8_0 => {
            for (y, b) in out.chunks_exact_mut(32).zip(d.chunks_exact(34)) {
                let s = f16(b);
                for j in 0..32 {
                    y[j] = s * (b[2 + j] as i8) as f32;
                }
            }
        }
        GType::IQ4_NL => {
            for (y, b) in out.chunks_exact_mut(32).zip(d.chunks_exact(18)) {
                let s = f16(b);
                for j in 0..16 {
                    y[j] = s * KVALUES_IQ4NL[(b[2 + j] & 0x0F) as usize] as f32;
                    y[j + 16] = s * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        GType::IQ4_XS => {
            for (y, b) in out.chunks_exact_mut(256).zip(d.chunks_exact(136)) {
                let s = f16(b);
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = s * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let yy = &mut y[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        yy[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32;
                        yy[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        GType::Q4_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(d.chunks_exact(144)) {
                let (dd, dmin) = (f16(&b[0..2]), f16(&b[2..4]));
                let sc = &b[4..16];
                let qs = &b[16..144];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (d1, mm1, d2, mm2) = (dd * s1 as f32, dmin * m1 as f32, dd * s2 as f32, dmin * m2 as f32);
                    let q = &qs[j * 32..j * 32 + 32];
                    let yy = &mut y[j * 64..j * 64 + 64];
                    for l in 0..32 {
                        yy[l] = d1 * (q[l] & 0x0F) as f32 - mm1;
                        yy[l + 32] = d2 * (q[l] >> 4) as f32 - mm2;
                    }
                }
            }
        }
        GType::Q5_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(d.chunks_exact(176)) {
                let (dd, dmin) = (f16(&b[0..2]), f16(&b[2..4]));
                let sc = &b[4..16];
                let qh = &b[16..48];
                let qs = &b[48..176];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let (d1, mm1, d2, mm2) = (dd * s1 as f32, dmin * m1 as f32, dd * s2 as f32, dmin * m2 as f32);
                    let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                    let q = &qs[j * 32..j * 32 + 32];
                    let yy = &mut y[j * 64..j * 64 + 64];
                    for l in 0..32 {
                        let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        yy[l] = d1 * ((q[l] & 0x0F) + h1) as f32 - mm1;
                        yy[l + 32] = d2 * ((q[l] >> 4) + h2) as f32 - mm2;
                    }
                }
            }
        }
        GType::Q6_K => {
            for (y, b) in out.chunks_exact_mut(256).zip(d.chunks_exact(210)) {
                let ql_all = &b[0..128];
                let qh_all = &b[128..192];
                let sc_all = &b[192..208];
                let dd = f16(&b[208..210]);
                for n in 0..2 {
                    let ql = &ql_all[n * 64..n * 64 + 64];
                    let qh = &qh_all[n * 32..n * 32 + 32];
                    let sc = &sc_all[n * 8..n * 8 + 8];
                    let yy = &mut y[n * 128..n * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        let s = |k: usize| dd * (sc[k] as i8) as f32;
                        yy[l] = s(is) * q1 as f32;
                        yy[l + 32] = s(is + 2) * q2 as f32;
                        yy[l + 64] = s(is + 4) * q3 as f32;
                        yy[l + 96] = s(is + 6) * q4 as f32;
                    }
                }
            }
        }
        t => panic!("dequant_row: no dequantiser for {t:?}"),
    }
}
