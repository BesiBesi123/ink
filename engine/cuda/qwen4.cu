// Inkcpp CUDA kernels for Qwen4-35B-A3B (qwen4exp) on the RTX 4060. Activations are f32 [T][n] row-major, weights
// stay in their GGUF formats and are decoded in registers. Every pointer is a raw device address. Same math as
// src/qwen4.rs (the CPU reference).
#include <cuda_fp16.h>
#include <stdint.h>

#define FULL 0xffffffffu
#define MAXT 8

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
    if (w == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }

__constant__ int8_t KV_IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// The same table in registers: 4 lookups per call with byte permutes (a __constant__ table serialises when the lanes
// of a warp read different entries). v: four indices 0..15, one per byte -> four int8 table values, one per byte.
__device__ __forceinline__ uint32_t iq4x4(uint32_t v) {
    const uint32_t T0 = 0xbfad9881u, T1 = 0xf6eaddcfu, T2 = 0x26190d01u, T3 = 0x71594535u;
    const uint32_t x = v & 0x07070707u;
    const uint32_t sel = (x & 0xF) | ((x >> 4) & 0xF0) | ((x >> 8) & 0xF00) | ((x >> 12) & 0xF000);
    const uint32_t lo = __byte_perm(T0, T1, sel), hi = __byte_perm(T2, T3, sel);
    const uint32_t M = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~M) | (hi & M);
}
__device__ __forceinline__ float sb(uint32_t r, int i) { return (float)(int8_t)(r >> (8 * i)); }

// ---------------------------------------------------------------------------------------------------------------
// Weight decoding: 8 consecutive values of a row. `sb` is the row's super-block (256 values) or, for the 32-value
// formats, the block; `e` is the first value's index inside the 256-value group handled by one warp pass.
// fmt: 0 f32, 1 bf16, 2 q8_0, 3 f16, 4 q5_k, 5 q6_k, 6 iq4_xs, 7 q4_k, 8 iq4_nl
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, float& d, float& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int FMT>
__device__ __forceinline__ void dec8(const uint8_t* row, int g, int lane, float* w) {
    // g: index of the 256-value group in the row; lane covers values [lane*8, lane*8+8) of it
    const int e = lane * 8;
    if (FMT == 0) {
        const float4* r = (const float4*)(row + (size_t)(g * 256 + e) * 4);
        float4 a = r[0], b = r[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    } else if (FMT == 1) {
        const uint4 v = *(const uint4*)(row + (size_t)(g * 256 + e) * 2);
        uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[2 * i] = __uint_as_float(p[i] << 16);
            w[2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
        }
    } else if (FMT == 3) {
        const uint4 v = *(const uint4*)(row + (size_t)(g * 256 + e) * 2);
        const __half* h = (const __half*)&v;
#pragma unroll
        for (int i = 0; i < 8; i++) w[i] = __half2float(h[i]);
    } else if (FMT == 2 || FMT == 8) {
        // 32-value blocks: 8 blocks per 256 values, 4 lanes per block
        const int blk = g * 8 + (e >> 5), o = e & 31;
        const uint8_t* b = row + (size_t)blk * (FMT == 2 ? 34 : 18);
        const float d = h2f(ld16(b));
        if (FMT == 2) {
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = d * (float)(int8_t)b[2 + o + i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int j = o + i;
                uint8_t q = b[2 + (j & 15)];
                w[i] = d * (float)KV_IQ4[j < 16 ? (q & 15) : (q >> 4)];
            }
        }
    } else if (FMT == 7 || FMT == 4) {
        const uint8_t* b = row + (size_t)g * (FMT == 7 ? 144 : 176);
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        const int j = e >> 6, hi = (e >> 5) & 1, l = e & 31;
        float sc, mn;
        scale_min_k4(2 * j + hi, b + 4, sc, mn);
        const float d1 = d * sc, m1 = dmin * mn;
        // 8 quant bytes in one 8-byte load (blocks are 16-byte multiples, l is a multiple of 8)
        const uint2 qv = *(const uint2*)(b + (FMT == 7 ? 16 : 48) + j * 32 + l);
        const uint32_t sh = hi ? 4 : 0;
        uint32_t q0 = (qv.x >> sh) & 0x0F0F0F0Fu, q1 = (qv.y >> sh) & 0x0F0F0F0Fu;
        if (FMT == 4) {
            const uint2 hv = *(const uint2*)(b + 16 + l);
            const int bit = 2 * j + hi;
            q0 |= ((hv.x >> bit) & 0x01010101u) << 4;
            q1 |= ((hv.y >> bit) & 0x01010101u) << 4;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[i] = d1 * (float)((q0 >> (8 * i)) & 0xFF) - m1;
            w[4 + i] = d1 * (float)((q1 >> (8 * i)) & 0xFF) - m1;
        }
    } else if (FMT == 5) {
        // 210-byte blocks are only 2-byte aligned: 16-bit loads
        const uint8_t* b = row + (size_t)g * 210;
        const float d = h2f(ld16(b + 208));
        const int n = e >> 7, r = e & 127, quarter = r >> 5, l = r & 31;
        const uint16_t* ql = (const uint16_t*)(b + n * 64 + l + (quarter & 1) * 32);
        const uint16_t* qh = (const uint16_t*)(b + 128 + n * 32 + l);
        const float s = d * (float)(int8_t)b[192 + n * 8 + (l >> 4) + 2 * quarter];
        const int lsh = quarter >= 2 ? 4 : 0, hsh = 2 * quarter;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t a = ql[i], h = qh[i];
            int q0 = (((a >> lsh) & 15) | (((h >> hsh) & 3) << 4)) - 32;
            int q1 = (((a >> (8 + lsh)) & 15) | (((h >> (8 + hsh)) & 3) << 4)) - 32;
            w[2 * i] = s * (float)q0;
            w[2 * i + 1] = s * (float)q1;
        }
    } else if (FMT == 6) {
        const uint8_t* b = row + (size_t)g * 136;
        const float d = h2f(ld16(b));
        const int ib = e >> 5, j = e & 31;
        const int sh = ld16(b + 2);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint2 qv = *(const uint2*)(b + 8 + ib * 16 + (j & 15));
        const uint32_t s4 = j < 16 ? 0 : 4;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            w[i] = dl * (float)KV_IQ4[(qv.x >> (8 * i + s4)) & 15];
            w[4 + i] = dl * (float)KV_IQ4[(qv.y >> (8 * i + s4)) & 15];
        }
    }
}

// y[t][r] (+)= scale * row_r . x[t] for T tokens; one warp per row, 4 warps per block. x: [T][cols] at x + t*xs.
// rows of `row_bytes`; base W. When ids/map are given this is an expert matrix: pair p uses expert ids[p], whose
// GPU slot is map[ids[p]] (-1: not on the GPU, skip); W + slot*exp_bytes; T must be 1 then and p = blockIdx.y.
template <int FMT>
__device__ void mv_body(const uint8_t* W, long long row_bytes, int cols, int rows, const float* x, long long xs,
                        float* y, long long ys, int T, const float* scale, int accumulate) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint8_t* row = W + (size_t)r * row_bytes;
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[t] = 0.f;
    const int ng = cols / 256;
    for (int g = 0; g < ng; g++) {
        float w[8];
        dec8<FMT>(row, g, lane, w);
        const int c = g * 256 + lane * 8;
#pragma unroll
        for (int t = 0; t < MAXT; t++) {
            if (t < T) {
                const float4* xv = (const float4*)(x + t * xs + c);
                float4 a = xv[0], b = xv[1];
                acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z +
                          w[7] * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
        if (t < T) {
            float v = warp_sum(acc[t]);
            if (lane == 0) {
                float s = scale ? scale[0] : 1.f;
                if (accumulate) y[t * ys + r] += s * v;
                else y[t * ys + r] = s * v;
            }
        }
    }
}


// ---------------------------------------------------------------------------------------------------------------
// Repacked GPU formats (made at load time, see q4gpu.rs): 16 values per lane per step with 16-byte loads.
//   10 R8: int8 rows [rows][cols] then f16 scales [rows][cols/32] at W + sofs
//   11 F32, 12 BF16 (as in the file)
//   13 Q4_K (144-byte super-blocks), 14 Q5_K (176), 15 Q6_K padded to 224, 16 IQ4_XS padded to 144
// dec16: values [c, c+16) of row `row` (c multiple of 16).
template <int FMT>
__device__ __forceinline__ void dec16(const uint8_t* row, const uint8_t* srow, int c, float* w) {
    if (FMT == 10) {
        const int4 q = *(const int4*)(row + c);
        const float d = __half2float(*(const __half*)(srow + (c >> 5) * 2));
        const int8_t* qb = (const int8_t*)&q;
#pragma unroll
        for (int i = 0; i < 16; i++) w[i] = d * (float)qb[i];
    } else if (FMT == 11) {
        const float4* r = (const float4*)(row + (size_t)c * 4);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 a = r[i];
            w[4 * i] = a.x; w[4 * i + 1] = a.y; w[4 * i + 2] = a.z; w[4 * i + 3] = a.w;
        }
    } else if (FMT == 12) {
        const uint4* r = (const uint4*)(row + (size_t)c * 2);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            uint4 v = r[h];
            uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                w[8 * h + 2 * i] = __uint_as_float(p[i] << 16);
                w[8 * h + 2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
            }
        }
    } else if (FMT == 13 || FMT == 14) {
        const int g = c >> 8, e = c & 255;
        const uint8_t* b = row + (size_t)g * (FMT == 13 ? 144 : 176);
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        const int j = e >> 6, hi = (e >> 5) & 1, l = e & 31;
        float sc, mn;
        scale_min_k4(2 * j + hi, b + 4, sc, mn);
        const float d1 = d * sc, m1 = dmin * mn;
        const uint4 qv = *(const uint4*)(b + (FMT == 13 ? 16 : 48) + j * 32 + l);
        uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t sh = hi ? 4 : 0;
        uint4 hv;
        if (FMT == 14) hv = *(const uint4*)(b + 16 + l);
        uint32_t hh[4] = {hv.x, hv.y, hv.z, hv.w};
        const int bit = 2 * j + hi;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t v = (q[k] >> sh) & 0x0F0F0F0Fu;
            if (FMT == 14) v |= ((hh[k] >> bit) & 0x01010101u) << 4;
#pragma unroll
            for (int i = 0; i < 4; i++) w[4 * k + i] = d1 * (float)((v >> (8 * i)) & 0xFF) - m1;
        }
    } else if (FMT == 15) {
        const int g = c >> 8, e = c & 255;
        const uint8_t* b = row + (size_t)g * 224;
        const float d = h2f(ld16(b + 208));
        const int n = e >> 7, r = e & 127, quarter = r >> 5, l = r & 31;
        const uint4 qlv = *(const uint4*)(b + n * 64 + l + (quarter & 1) * 32);
        const uint4 qhv = *(const uint4*)(b + 128 + n * 32 + l);
        const float s = d * (float)(int8_t)b[192 + n * 8 + (l >> 4) + 2 * quarter];
        uint32_t ql[4] = {qlv.x, qlv.y, qlv.z, qlv.w}, qh[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
        const int lsh = quarter >= 2 ? 4 : 0, hsh = 2 * quarter;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t lo = (ql[k] >> lsh) & 0x0F0F0F0Fu;
            uint32_t hi = ((qh[k] >> hsh) & 0x03030303u) << 4;
            uint32_t v = lo | hi;
#pragma unroll
            for (int i = 0; i < 4; i++) w[4 * k + i] = s * (float)((int)((v >> (8 * i)) & 0xFF) - 32);
        }
    } else if (FMT == 16) {
        const int g = c >> 8, e = c & 255;
        const uint8_t* b = row + (size_t)g * 144;
        const float d = h2f(ld16(b));
        const int ib = e >> 5, j = e & 31;
        const int sh = ld16(b + 2);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        // the quant bytes start 8 bytes into the super-block: two 8-byte loads
        const uint2 q0 = *(const uint2*)(b + 8 + ib * 16), q1 = *(const uint2*)(b + 16 + ib * 16);
        uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
        const uint32_t s4 = j < 16 ? 0 : 4;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t r = iq4x4((q[k] >> s4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int i = 0; i < 4; i++) w[4 * k + i] = dl * sb(r, i);
        }
    }
}

// y[t][r] = scale * row_r . x[t]. LPR lanes per row (cols/16 capped at 32), 32/LPR rows per warp, 4 warps a block.
template <int FMT>
__device__ void mv16_body(const uint8_t* W, long long row_bytes, long long sofs, int cols, int rows, const float* x,
                          long long xs, float* y, long long ys, int T, const float* scale, int lpr) {
    const int lane = threadIdx.x & 31;
    const int rpw = 32 / lpr;
    const int sub = lane / lpr, sl = lane % lpr;
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * rpw + sub;
    const bool live = r < rows;
    const uint8_t* row = W + (size_t)(live ? r : 0) * row_bytes;
    const uint8_t* srow = W + sofs + (size_t)(live ? r : 0) * (cols / 32) * 2;
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) acc[t] = 0.f;
    if (live) {
        for (int c = sl * 16; c < cols; c += lpr * 16) {
            float w[16];
            dec16<FMT>(row, srow, c, w);
#pragma unroll
            for (int t = 0; t < MAXT; t++) {
                if (t < T) {
                    const float4* xv = (const float4*)(x + t * xs + c);
                    float a = 0.f;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float4 v = xv[i];
                        a += w[4 * i] * v.x + w[4 * i + 1] * v.y + w[4 * i + 2] * v.z + w[4 * i + 3] * v.w;
                    }
                    acc[t] += a;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAXT; t++) {
        if (t < T) {
            float v = acc[t];
            for (int o = lpr / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
            if (live && sl == 0) y[t * ys + r] = (scale ? scale[0] : 1.f) * v;
        }
    }
}
#define MV16(NAME, FMT)                                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, long long row_bytes, long long sofs,     \
                                                           int cols, int rows, const float* x, long long xs, float* y, \
                                                           long long ys, int T, int lpr) {                             \
        mv16_body<FMT>(W, row_bytes, sofs, cols, rows, x, xs, y, ys, T, 0, lpr);                                      \
    }
MV16(m16_r8, 10)
MV16(m16_f32, 11)
MV16(m16_bf16, 12)
MV16(m16_q4_k, 13)
MV16(m16_q5_k, 14)
MV16(m16_q6_k, 15)
MV16(m16_iq4_xs, 16)

// Small batches (2..4 tokens, cols >= 512): like mv16 but each warp does RR rows and the 16 activations per token
// are loaded once into registers for all of them (mv16 re-reads them per row: at T=4 that, not the weights, bound it).
template <int FMT, int RR>
__device__ void mv16b_body(const uint8_t* W, long long row_bytes, long long sofs, int cols, int rows, const float* x,
                           long long xs, float* y, long long ys, int T) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RR;
    float acc[RR][4];
#pragma unroll
    for (int j = 0; j < RR; j++)
#pragma unroll
        for (int t = 0; t < 4; t++) acc[j][t] = 0.f;
    for (int c = lane * 16; c < cols; c += 512) {
        float xr[4][16];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < T) {
                const float4* xv = (const float4*)(x + t * xs + c);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float4 v = xv[i];
                    xr[t][4 * i] = v.x; xr[t][4 * i + 1] = v.y; xr[t][4 * i + 2] = v.z; xr[t][4 * i + 3] = v.w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < RR; j++) {
            const int r = r0 + j;
            if (r < rows) {
                float w[16];
                dec16<FMT>(W + (size_t)r * row_bytes, W + sofs + (size_t)r * (cols / 32) * 2, c, w);
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    if (t < T) {
                        float a = 0.f;
#pragma unroll
                        for (int i = 0; i < 16; i++) a += w[i] * xr[t][i];
                        acc[j][t] += a;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < RR; j++) {
#pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < T) {
                float v = acc[j][t];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
                if (lane == 0 && r0 + j < rows) y[t * ys + r0 + j] = v;
            }
        }
    }
}
#define MV16B(NAME, FMT)                                                                                                   extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, long long row_bytes, long long sofs,                                                                int cols, int rows, const float* x, long long xs, float* y,                                                            long long ys, int T) {                                             mv16b_body<FMT, 4>(W, row_bytes, sofs, cols, rows, x, xs, y, ys, T);                                              }                                                                                                                      extern "C" __global__ void __launch_bounds__(128) NAME##_2(const uint8_t* W, long long row_bytes, long long sofs,                                                                int cols, int rows, const float* x, long long xs,                                                                     float* y, long long ys, int T) {                               mv16b_body<FMT, 2>(W, row_bytes, sofs, cols, rows, x, xs, y, ys, T);                                              }
MV16B(m16b_r8, 10)
MV16B(m16b_f32, 11)
MV16B(m16b_bf16, 12)
MV16B(m16b_q4_k, 13)
MV16B(m16b_q5_k, 14)
MV16B(m16b_q6_k, 15)
MV16B(m16b_iq4_xs, 16)

#define MV(NAME, FMT)                                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const uint8_t* W, long long row_bytes, int cols, int rows, \
                                                           const float* x, long long xs, float* y, long long ys, int T) { \
        mv_body<FMT>(W, row_bytes, cols, rows, x, xs, y, ys, T, 0, 0);                                                \
    }
MV(mv_f32, 0)
MV(mv_bf16, 1)
MV(mv_q8_0, 2)
MV(mv_f16, 3)
MV(mv_q5_k, 4)
MV(mv_q6_k, 5)
MV(mv_iq4_xs, 6)
MV(mv_q4_k, 7)

// GPU-resident experts. Pair p (blockIdx.y) = (token p / k, slot p % k): expert ids[p], GPU slot map[ids[p]].
// gate|up: y[p][0..ff) = gate . x[t], y[p][ff..2ff) = up . x[t]  (W points at the layer's packed slots:
// slot s at W + s*exp_bytes holds gate rows then up rows; rows = 2*ff here)
template <int FMT>
__device__ void mvx_body(const uint8_t* W, long long exp_bytes, long long row_bytes, int cols, int rows,
                         const int* ids, const int* map, int k, const float* x, long long xs, float* y, long long ys,
                         const float* wts) {
    const int p = blockIdx.y;
    const int slot = map[ids[p]];
    if (slot < 0) return;
    const float* xp = x + (long long)(xs == 0 ? 0 : (p / k)) * xs;
    // xs == -1 means x is per pair: x + p*cols
    if (xs < 0) xp = x + (long long)p * cols;
    mv_body<FMT>(W + (size_t)slot * exp_bytes, row_bytes, cols, rows, xp, 0, y + (long long)p * ys, 0, 1,
                 wts ? wts + p : 0, 0);
}
#define MVX(NAME, FMT)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(128)                                                                 \
        NAME(const uint8_t* W, long long exp_bytes, long long row_bytes, int cols, int rows, const int* ids,          \
             const int* map, int k, const float* x, long long xs, float* y, long long ys, const float* wts) {          \
        mvx_body<FMT>(W, exp_bytes, row_bytes, cols, rows, ids, map, k, x, xs, y, ys, wts);                           \
    }
MVX(mvx_iq4_xs, 6)
MVX(mvx_q4_k, 7)
MVX(mvx_q5_k, 4)

// h[p][i] = silu(gu[p][i]) * gu[p][ff+i] for GPU pairs; zero for CPU pairs
extern "C" __global__ void swiglu_pairs(const float* gu, float* h, int ff, const int* ids, const int* map) {
    const int p = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ff) return;
    const bool on = map ? map[ids[p]] >= 0 : true;
    h[(long long)p * ff + i] = on ? siluf(gu[(long long)p * 2 * ff + i]) * gu[(long long)p * 2 * ff + ff + i] : 0.f;
}

// out[t][r] = sum over the k pairs of token t on the GPU of yd[p][r] (already weighted) + extra[t][r] (CPU part)
extern "C" __global__ void moe_sum(const float* yd, const int* ids, const int* map, int k, const float* extra,
                                   float* out, int n, int T) {
    const int t = blockIdx.y, r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n || t >= T) return;
    float s = extra ? extra[(long long)t * n + r] : 0.f;
    for (int j = 0; j < k; j++) {
        int p = t * k + j;
        if (map[ids[p]] >= 0) s += yd[(long long)p * n + r];
    }
    out[(long long)t * n + r] = s;
}

// ---------------------------------------------------------------------------------------------------------------
// y = x / rms(x) * w over groups of n (w has n values, or one per element when wn == total). One block per group.
extern "C" __global__ void rms_groups(const float* x, const float* w, float* y, int n, int wper_group, float eps) {
    const float* xg = x + (long long)blockIdx.x * n;
    float* yg = y + (long long)blockIdx.x * n;
    const float* wg = w ? w + (wper_group ? (long long)blockIdx.x * n : 0) : 0;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    s = block_sum(s);
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * r * (wg ? wg[i] : 1.f);
}
// hyper-connection norm: x [T][hc][n] -> y, gammas w [hc][n]. One block per (stream, token).
// (same as rms_groups with groups = T*hc and gamma index = group % hc)
extern "C" __global__ void hc_norm(const float* x, const float* w, float* y, int n, int hc, float eps) {
    const long long gidx = blockIdx.x;
    const float* xg = x + gidx * n;
    float* yg = y + gidx * n;
    const float* wg = w + (long long)(gidx % hc) * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    s = block_sum(s);
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * r * wg[i];
}
// lo_inject [T][lr+ninj]: lo = silu(v/hc) (in place), inject = v/hc
extern "C" __global__ void hc_lo(float* li, int lr, int ninj, int hc, int T) {
    const int t = blockIdx.x;
    float* p = li + (long long)t * (lr + ninj);
    const float inv = 1.f / hc;
    for (int i = threadIdx.x; i < lr + ninj; i += blockDim.x) p[i] = i < lr ? siluf(p[i] * inv) : p[i] * inv;
}
// mixed[t][i] = 1/hc sum_s xn[t][s][i] * sigmoid(gate[t][s][i])
extern "C" __global__ void hc_pre(const float* xn, const float* gate, float* out, int n, int hc, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < hc; k++) {
        long long o = ((long long)t * hc + k) * n + i;
        s += xn[o] * sigm(gate[o]);
    }
    out[(long long)t * n + i] = s / hc;
}
// res[t][s][i] += out[t][i] * 2*sigmoid(inject[t][s]); inject at li + t*ls + lr
extern "C" __global__ void hc_post(float* res, const float* out, const float* li, int ls, int lr, int n, int hc, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    const float o = out[(long long)t * n + i];
    for (int k = 0; k < hc; k++) res[((long long)t * hc + k) * n + i] += o * 2.f * sigm(li[(long long)t * ls + lr + k]);
}
// res[t][s][:] = e[t][:] for every stream
extern "C" __global__ void hc_init(const float* e, float* res, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    for (int k = 0; k < hc; k++) res[((long long)t * hc + k) * n + i] = e[(long long)t * n + i];
}
extern "C" __global__ void copy_f32(const float* a, float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
extern "C" __global__ void add_f32(float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// ---------------------------------------------------------------------------------------------------------------
// MoE router for T tokens: softmax over E logits, top K (ties: lower index), weights renormalised.
// One block of E threads (E = 256) per token. Also the shared-expert gate sigmoid(dot(sg, x)) -> sgate[t].
extern "C" __global__ void router(const float* logits, int E, int K, int* ids, float* wts) {
    const int t = blockIdx.x, e = threadIdx.x;
    __shared__ float p[256];
    __shared__ int taken[256];
    const float l = logits[(long long)t * E + e];
    const float mx = block_max(l);
    p[e] = expf(l - mx);
    taken[e] = 0;
    __syncthreads();
    __shared__ float best_v[8];
    __shared__ int best_i[8];
    float tot = 0.f;
    for (int k = 0; k < K; k++) {
        // argmax over the untaken (warp reduce of (value, -index))
        float v = taken[e] ? -1.f : p[e];
        int idx = e;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(FULL, v, o);
            int i2 = __shfl_xor_sync(FULL, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
        }
        if ((e & 31) == 0) { best_v[e >> 5] = v; best_i[e >> 5] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = -2.f;
            int bi = 0;
            for (int w = 0; w < (E >> 5); w++)
                if (best_v[w] > bv || (best_v[w] == bv && best_i[w] < bi)) { bv = best_v[w]; bi = best_i[w]; }
            taken[bi] = 1;
            ids[t * K + k] = bi;
            wts[t * K + k] = bv;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int k = 0; k < K; k++) tot += wts[t * K + k];
        tot = fmaxf(tot, 6.103515625e-5f);
        for (int k = 0; k < K; k++) wts[t * K + k] /= tot;
    }
}
// shared expert: out[t][r] += sigmoid(dot(gw, x[t])) * sh[t][r]; one block per token
extern "C" __global__ void shared_add(const float* gw, const float* x, const float* sh, float* out, int n) {
    const int t = blockIdx.x;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += gw[i] * x[(long long)t * n + i];
    s = block_sum(s);
    const float g = sigm(s);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(long long)t * n + i] += g * sh[(long long)t * n + i];
}
// a[t][i] = silu(gu[t][i]) * gu2[t][i], separate gate and up buffers of [T][ff]
extern "C" __global__ void swiglu(const float* g, const float* u, float* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = siluf(g[i]) * u[i];
}

// ---------------------------------------------------------------------------------------------------------------
// Gated DeltaNet, one token at a time (decode). qkvz [T][ch + nvh*ds] (qkv then z), ba [T][2*nvh] (beta | alpha).
// conv: c[j] = silu(sum_k w[j][k] * window_k), window = [hist(3) oldest first, x]; hist advanced in place.
extern "C" __global__ void gdn_conv(const float* qkv, long long qs, const float* w, float* hist, float* c, int ch) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ch) return;
    const float x = qkv[j];
    const float h0 = hist[j], h1 = hist[ch + j], h2 = hist[2 * ch + j];
    const float s = w[j * 4] * h0 + w[j * 4 + 1] * h1 + w[j * 4 + 2] * h2 + w[j * 4 + 3] * x;
    hist[j] = h1;
    hist[ch + j] = h2;
    hist[2 * ch + j] = x;
    c[j] = siluf(s);
}
// The recurrence for one token: one block per value head (nvh blocks), 8 warps, a warp per state row j (16 rows each).
// S stored as M[h][j][i] = S[i][j]. q/k are L2-normalised here (per k-head, tiled across value heads).
extern "C" __global__ void __launch_bounds__(256) gdn_step(const float* c, const float* ba, const float* dt,
                                                           const float* a, float* M, float* o, int nkh, int nvh, int ds,
                                                           float eps) {
    const int hv = blockIdx.x, hk = hv % nkh;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    __shared__ float qn[128], kn[128];
    const float* q = c + hk * ds;
    const float* k = c + nkh * ds + hk * ds;
    const float* v = c + 2 * nkh * ds + hv * ds;
    // L2 norms of q and k (ds = 128)
    if (threadIdx.x < 128) {
        qn[threadIdx.x] = q[threadIdx.x];
        kn[threadIdx.x] = k[threadIdx.x];
    }
    __syncthreads();
    if (wp == 0) {
        float sq = 0.f, sk = 0.f;
        for (int i = lane; i < ds; i += 32) { sq += qn[i] * qn[i]; sk += kn[i] * kn[i]; }
        sq = warp_sum(sq);
        sk = warp_sum(sk);
        const float rq = rsqrtf(sq + eps), rk = rsqrtf(sk + eps);
        for (int i = lane; i < ds; i += 32) { qn[i] *= rq; kn[i] *= rk; }
    }
    __syncthreads();
    const float beta = sigm(ba[hv]);
    const float al = ba[nvh + hv] + dt[hv];
    const float sp = al > 20.f ? al : log1pf(expf(al));
    const float decay = expf(sp * a[hv]);
    const float scale = rsqrtf((float)ds);
    float* Mh = M + (long long)hv * ds * ds;
    float kr[4], qr[4];
#pragma unroll
    for (int u = 0; u < 4; u++) { kr[u] = kn[lane + 32 * u]; qr[u] = qn[lane + 32 * u]; }
    for (int j = wp; j < ds; j += 8) {
        float* row = Mh + (long long)j * ds;
        float m[4];
        float dk = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) { m[u] = row[lane + 32 * u] * decay; dk += m[u] * kr[u]; }
        dk = warp_sum(dk);
        const float d = (v[j] - dk) * beta;
        float dq = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) { m[u] += d * kr[u]; row[lane + 32 * u] = m[u]; dq += m[u] * qr[u]; }
        dq = warp_sum(dq);
        if (lane == 0) o[hv * ds + j] = dq * scale;
    }
}
// gated RMSNorm per value head: o = rms(o)*w * sigmoid(z). One block per head.
extern "C" __global__ void gdn_out(float* o, const float* z, const float* w, int ds, float eps) {
    float* oh = o + (long long)blockIdx.x * ds;
    const float* zh = z + (long long)blockIdx.x * ds;
    float s = 0.f;
    for (int i = threadIdx.x; i < ds; i += blockDim.x) s += oh[i] * oh[i];
    s = block_sum(s);
    const float r = rsqrtf(s / ds + eps);
    for (int i = threadIdx.x; i < ds; i += blockDim.x) oh[i] = oh[i] * r * w[i] * sigm(zh[i]);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention (QSA layers). q_full [nh][2*hd] (q | gate per head). Prepare: q normed + roped into q [nh][hd], gate
// kept; k normed + roped and v stored at cache entry `slot` (f16) of kc/vc [cap][nkv][hd]. pos from device.
__device__ void rope_vec(float* x, int nd, float pos, float base) {
    // neox pairs (i, i+nd/2) over the first nd dims; x in shared/global, called by the first nd/2 threads
    int i = threadIdx.x;
    if (i < nd / 2) {
        float theta = pos * powf(base, -2.f * i / nd);
        float s, c;
        sincosf(theta, &s, &c);
        float a = x[i], b = x[i + nd / 2];
        x[i] = a * c - b * s;
        x[i + nd / 2] = a * s + b * c;
    }
}
// q8 KV cache: int8 values [entry][nkv][hd] and an f16 scale per 32 values [entry][nkv][hd/32]. Called by all hd
// threads of a block (a warp = one 32-value group).
__device__ __forceinline__ void kv_put(float x, int8_t* q, __half* sc, long long o, long long so) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    q[o] = (int8_t)(d > 0.f ? rintf(x / d) : 0.f);
    if ((threadIdx.x & 31) == 0) sc[so] = __float2half(d);
}
// one block (hd threads) per q head and per kv head: blockIdx.x < nh -> q head, else kv head
extern "C" __global__ void attn_prep(const float* qf, const float* kraw, const float* vraw, const float* qnw,
                                     const float* knw, float* q, float* gate, int8_t* kc, int8_t* vc, __half* ks,
                                     __half* vs, const int* posp,
                                     const int* slotp, int nh, int nkv, int hd, int nrope, float base, float eps) {
    __shared__ float buf[256];
    const int h = blockIdx.x, i = threadIdx.x;
    const float pos = (float)posp[0];
    const bool isq = h < nh;
    const int kh = h - nh;
    const float* src = isq ? qf + (long long)h * 2 * hd : kraw + (long long)kh * hd;
    buf[i] = src[i];
    __syncthreads();
    float s = block_sum(buf[i] * buf[i]);
    const float r = rsqrtf(s / hd + eps);
    buf[i] = buf[i] * r * (isq ? qnw[i] : knw[i]);
    __syncthreads();
    rope_vec(buf, nrope, pos, base);
    __syncthreads();
    if (isq) {
        q[h * hd + i] = buf[i];
        gate[h * hd + i] = qf[(long long)h * 2 * hd + hd + i];
    } else {
        const long long o = ((long long)slotp[0] * nkv + kh) * hd + i;
        const long long so = ((long long)slotp[0] * nkv + kh) * (hd / 32) + i / 32;
        kv_put(buf[i], kc, ks, o, so);
        kv_put(vraw[kh * hd + i], vc, vs, o, so);
    }
}
// split-K decode attention. keys: entries keep[0..nk) of the cache (keep == 0: entries 0..nk). Block (head, chunk of
// CH keys), 4 warps: scores by warp-per-key, then values with lane = 8 dims. Partials: m, l, acc[hd].
#define CH 128
extern "C" __global__ void __launch_bounds__(128) attn_part(const float* q, const int8_t* kc, const int8_t* vc,
                                                            const __half* ks, const __half* vs,
                                                            const int* keep, const int* nkp, int nkv, int hd,
                                                            int grp, float scale, float* pm, float* pl, float* pacc,
                                                            int nchunks) {
    const int h = blockIdx.x, ck = blockIdx.y;
    const int nk = nkp[0];
    const int k0 = ck * CH;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    __shared__ float qs[256];
    __shared__ float sc[CH];
    const int g = h / grp;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[h * hd + i];
    __syncthreads();
    const long long po = (long long)h * nchunks + ck;
    if (k0 >= nk) {
        if (threadIdx.x == 0) { pm[po] = -INFINITY; pl[po] = 0.f; }
        for (int i = threadIdx.x; i < hd; i += blockDim.x) pacc[po * hd + i] = 0.f;
        return;
    }
    const int n = min(CH, nk - k0);
    for (int j = wp; j < n; j += 4) {
        const int e = keep ? keep[k0 + j] : k0 + j;
        // hd = 256: lane covers 8 dims
        const long long eo = ((long long)e * nkv + g);
        const int2 kq = *(const int2*)(kc + eo * hd + lane * 8);
        const float kd = __half2float(ks[eo * (hd / 32) + lane / 4]);
        const int8_t* kb = (const int8_t*)&kq;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += (float)kb[i] * qs[lane * 8 + i];
        // each lane's 8 values belong to its own 32-value group: scale before the warp sum
        s = warp_sum(s * kd);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_max(m);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float p = expf(sc[j] - m);
        sc[j] = p;
        l += p;
    }
    l = block_sum(l);
    // values: thread i handles dims i, i+128 (hd = 256)
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; j++) {
            const int e = keep ? keep[k0 + j] : k0 + j;
            const long long eo = ((long long)e * nkv + g);
            acc += sc[j] * (float)vc[eo * hd + i] * __half2float(vs[eo * (hd / 32) + i / 32]);
        }
        pacc[po * hd + i] = acc;
    }
    if (threadIdx.x == 0) { pm[po] = m; pl[po] = l; }
}
// combine the chunks, times sigmoid(gate). One block (hd threads) per head.
extern "C" __global__ void attn_reduce(const float* pm, const float* pl, const float* pacc, const float* gate,
                                       float* out, int hd, int nchunks, const int* nkp) {
    const int h = blockIdx.x, i = threadIdx.x;
    const int used = min(nchunks, (nkp[0] + CH - 1) / CH);
    float m = -INFINITY;
    for (int c = 0; c < used; c++) m = fmaxf(m, pm[(long long)h * nchunks + c]);
    float l = 0.f, acc = 0.f;
    for (int c = 0; c < used; c++) {
        long long po = (long long)h * nchunks + c;
        float f = expf(pm[po] - m);
        l += pl[po] * f;
        acc += pacc[po * hd + i] * f;
    }
    out[h * hd + i] = acc / l * sigm(gate[h * hd + i]);
}

// ---------------------------------------------------------------------------------------------------------------
// QSA indexer. Store the raw key of this token at entry `slot` of kraw [cap][d]; when the entry completes a block
// of kp, pool it (mean, RMSNorm, rope at the block's first position) into pool [cap/kp][d]. One block of d threads.
extern "C" __global__ void idx_store(const float* k, __half* kraw, __half* pool, const float* knw, const int* slotp,
                                     const int* kposp, int d, int kp, int nrope, float base, float eps) {
    __shared__ float buf[128];
    const int slot = slotp[0], i = threadIdx.x;
    kraw[(long long)slot * d + i] = __float2half(k[i]);
    if ((slot + 1) % kp != 0) return;
    __syncthreads();
    const int b0 = slot + 1 - kp;
    float s = 0.f;
    for (int t = b0; t <= slot; t++) s += (t == slot ? k[i] : __half2float(kraw[(long long)t * d + i]));
    s /= kp;
    buf[i] = s;
    __syncthreads();
    float ss = block_sum(s * s);
    buf[i] = buf[i] * rsqrtf(ss / d + eps) * knw[i];
    __syncthreads();
    rope_vec(buf, nrope, (float)kposp[b0], base);
    __syncthreads();
    pool[(long long)(b0 / kp) * d + i] = __float2half(buf[i]);
}
// query: [nih][d] raw -> normed + roped in place. One block per head (d threads).
extern "C" __global__ void idx_q(float* q, const float* qnw, const int* posp, int d, int nrope, float base, float eps) {
    __shared__ float buf[128];
    float* qh = q + (long long)blockIdx.x * d;
    const int i = threadIdx.x;
    buf[i] = qh[i];
    __syncthreads();
    float ss = block_sum(buf[i] * buf[i]);
    buf[i] = buf[i] * rsqrtf(ss / d + eps) * qnw[i];
    __syncthreads();
    rope_vec(buf, nrope, (float)posp[0], base);
    __syncthreads();
    qh[i] = buf[i];
}
// score[b] = sum_h relu(q_h . pool_b) / sqrt(d) for visible blocks b < nv; one warp per block.
extern "C" __global__ void idx_score(const float* q, const __half* pool, const int* nvp, int nih, int d, float* score) {
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nvp[0]) return;
    float tot = 0.f;
    for (int h = 0; h < nih; h++) {
        float s = 0.f;
        for (int i = lane; i < d; i += 32) s += q[h * d + i] * __half2float(pool[(long long)b * d + i]);
        s = warp_sum(s);
        tot += fmaxf(s, 0.f);
    }
    if (lane == 0) score[b] = tot * rsqrtf((float)d);
}
// Selection: the top ntop of nv scores (ties: lower block first) plus the tail -> keep list of cache entries and
// its length. One block of 1024 threads: binary search on the score threshold by counting.
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// block-wide exclusive prefix sum of one int per thread (blockDim a multiple of 32, <= 1024)
__device__ int block_exscan(int v) {
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(FULL, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        const int nw = blockDim.x >> 5;
        int t = lane < nw ? ws[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(FULL, t, o);
            if (lane >= o) t += y;
        }
        ws[lane] = t;
    }
    __syncthreads();
    const int r = (w > 0 ? ws[w - 1] : 0) + x - v;
    __syncthreads();
    return r;
}
// The top ntop of st[0..nv) (nv > ntop; ties: lower block first) as cache entries (kp per block, block order), then
// the tail entries nv*kp..rank. Whole block: a 4-pass 8-bit radix select finds the threshold, then a scan compacts.
__device__ int select_top(const float* st, int nv, int ntop, int kp, int rank, int* kt) {
    __shared__ int hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_gt;
    const int tid = threadIdx.x, nt = blockDim.x;
    uint32_t prefix = 0, mask = 0;
    int gt = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < nv; b += nt) {
            const uint32_t k = fkey(st[b]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            const int need = ntop - gt;
            int c = 0, bin = 255;
            for (; bin > 0; bin--) {
                if (c + hist[bin] >= need) break;
                c += hist[bin];
            }
            s_prefix = prefix | ((uint32_t)bin << shift);
            s_gt = gt + c;
        }
        __syncthreads();
        prefix = s_prefix;
        gt = s_gt;
        mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t T = prefix;
    const int need = ntop - gt;  // ties to take, in block order
    const int per = (nv + nt - 1) / nt;
    const int b0 = min(nv, tid * per), b1 = min(nv, b0 + per);
    int g = 0, e = 0;
    for (int b = b0; b < b1; b++) {
        const uint32_t k = fkey(st[b]);
        g += k > T;
        e += k == T;
    }
    const int eb = block_exscan(e);
    const int take = max(0, min(e, need - eb));
    int w = block_exscan(g + take);
    int left = take;
    for (int b = b0; b < b1; b++) {
        const uint32_t k = fkey(st[b]);
        if (k > T || (k == T && left > 0)) {
            if (k == T) left--;
            for (int j = 0; j < kp; j++) kt[w * kp + j] = b * kp + j;
            w++;
        }
    }
    for (int en = nv * kp + tid; en <= rank; en += nt) kt[ntop * kp + (en - nv * kp)] = en;
    return ntop * kp + (rank - nv * kp + 1);
}
extern "C" __global__ void __launch_bounds__(1024) idx_select(const float* score, const int* nvp, const int* slotp,
                                                             int ntop, int kp, int* keep, int* nkeep) {
    const int nv = nvp[0];
    const int rank = slotp[0];  // this token's cache entry
    __shared__ int cnt;
    __shared__ int pos;
    if (nv <= ntop) {
        // every complete block plus the tail = entries 0..rank
        for (int e = threadIdx.x; e <= rank; e += blockDim.x) keep[e] = e;
        if (threadIdx.x == 0) nkeep[0] = rank + 1;
        return;
    }
    const int w = select_top(score, nv, ntop, kp, rank, keep);
    if (threadIdx.x == 0) nkeep[0] = w;
}

// ---------------------------------------------------------------------------------------------------------------
// PLE (layer 1). key [T][hc*n] (normed per stream with nk), query = res normed with nq, value [T][n].
// gated[t][s][i] = value[i] * gate_s; gate_s = sigmoid(sgn(s)*sqrt(max(|s|,1e-6))), s = key_s.query_s / sqrt(n).
// One block per (stream, token): writes gated and the per-stream gate.
extern "C" __global__ void ple_gate(const float* key, const float* query, const float* value, float* gated, int n, int hc) {
    const int s = blockIdx.x, t = blockIdx.y;
    const long long o = ((long long)t * hc + s) * n;
    float d = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d += key[o + i] * query[o + i];
    d = block_sum(d) * rsqrtf((float)n);
    const float g = sigm(d == 0.f ? 0.f : copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
    for (int i = threadIdx.x; i < n; i += blockDim.x) gated[o + i] = value[(long long)t * n + i] * g;
}
// res += gated + silu(conv), conv over normed (dilated causal, kern taps, history hist [(kern-1)*dil][C] oldest first,
// advanced in place). One thread per channel, one token.
extern "C" __global__ void ple_conv(float* res, const float* gated, const float* normed, const float* w, float* hist,
                                    int C, int kern, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int H = (kern - 1) * dil;
    float acc = 0.f;
    for (int k = 0; k < kern; k++) {
        int back = (kern - 1 - k) * dil;
        float x = back == 0 ? normed[c] : hist[(long long)(H - back) * C + c];
        acc += w[c * kern + k] * x;
    }
    res[c] += gated[c] + siluf(acc);
    for (int r = 0; r < H - 1; r++) hist[(long long)r * C + c] = hist[(long long)(r + 1) * C + c];
    hist[(long long)(H - 1) * C + c] = normed[c];
}

// ---------------------------------------------------------------------------------------------------------------
// logits: top-K (K <= 64) per call for sampling on the host; one block of 1024 threads, two passes.
extern "C" __global__ void __launch_bounds__(1024) topk_logits(const float* x, int n, int K, float* vals, int* idx) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    __shared__ int taken[64];
    for (int k = 0; k < K; k++) {
        float v = -INFINITY;
        int vi = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            bool skip = false;
            for (int j = 0; j < k; j++) skip |= taken[j] == i;
            if (!skip && (x[i] > v || (x[i] == v && i < vi))) { v = x[i]; vi = i; }
        }
        bv[threadIdx.x] = v;
        bi[threadIdx.x] = vi;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                float v2 = bv[threadIdx.x + s];
                int i2 = bi[threadIdx.x + s];
                if (v2 > bv[threadIdx.x] || (v2 == bv[threadIdx.x] && i2 < bi[threadIdx.x])) {
                    bv[threadIdx.x] = v2;
                    bi[threadIdx.x] = i2;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            vals[k] = bv[0];
            idx[k] = bi[0];
            taken[k] = bi[0];
        }
        __syncthreads();
    }
}

// ===============================================================================================================
// Prefill (T tokens at once)
// ===============================================================================================================
// natural IQ4_XS (136-byte super-blocks, 8-byte aligned): FMT 17 for dec16
template <>
__device__ __forceinline__ void dec16<17>(const uint8_t* row, const uint8_t* srow, int c, float* w) {
    const int g = c >> 8, e = c & 255;
    const uint8_t* b = row + (size_t)g * 136;
    const float d = h2f(ld16(b));
    const int ib = e >> 5, j = e & 31;
    const int sh = ld16(b + 2);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (float)(ls - 32);
    const uint2 q0 = *(const uint2*)(b + 8 + ib * 16), q1 = *(const uint2*)(b + 16 + ib * 16);
    uint32_t q[4] = {q0.x, q0.y, q1.x, q1.y};
    const uint32_t s4 = j < 16 ? 0 : 4;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint32_t r = iq4x4((q[k] >> s4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int i = 0; i < 4; i++) w[4 * k + i] = dl * sb(r, i);
    }
}

// Tiled GEMM: Y[t][r] = W_r . X[t] for a 64-row x 64-token tile per block (256 threads, 4x4 outputs each).
// W rows decoded 16 values at a time into shared memory. `rowp` gives the row pointer (dense or expert layouts).
struct DenseRows {
    const uint8_t* W;
    long long rb;
    __device__ const uint8_t* row(int r) const { return W + (size_t)r * rb; }
};
template <int FMT, class RowsT>
__device__ void gemm_tile(RowsT rp, const uint8_t* Wscale, int cols, int rows, int r0, int ntok,
                          const float* const* xrow, float acc[4][4]) {
    __shared__ float Ws[64][33];
    __shared__ float Xs[64][33];
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += 32) {
        if (tid < 128) {
            const int r = tid >> 1, half = tid & 1;
            float w[16];
            if (r0 + r < rows) {
                dec16<FMT>(rp.row(r0 + r), Wscale ? Wscale + (size_t)(r0 + r) * (cols / 32) * 2 : 0, k0 + 16 * half, w);
            } else {
#pragma unroll
                for (int i = 0; i < 16; i++) w[i] = 0.f;
            }
#pragma unroll
            for (int i = 0; i < 16; i++) Ws[r][16 * half + i] = w[i];
        }
        {
            const int t = tid >> 2, part = tid & 3;
            if (t < ntok) {
                const float4* xp = (const float4*)(xrow[t] + k0 + part * 8);
                float4 a = xp[0], b = xp[1];
                Xs[t][part * 8 + 0] = a.x; Xs[t][part * 8 + 1] = a.y; Xs[t][part * 8 + 2] = a.z; Xs[t][part * 8 + 3] = a.w;
                Xs[t][part * 8 + 4] = b.x; Xs[t][part * 8 + 5] = b.y; Xs[t][part * 8 + 6] = b.z; Xs[t][part * 8 + 7] = b.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) Xs[t][part * 8 + i] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float wv[4], xv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = Ws[ty * 4 + i][k];
#pragma unroll
            for (int j = 0; j < 4; j++) xv[j] = Xs[tx * 4 + j][k];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += wv[i] * xv[j];
        }
        __syncthreads();
    }
}

template <int FMT>
__device__ void gemm_dense(const uint8_t* W, long long rb, long long sofs, int cols, int rows, const float* X,
                           long long xs, float* Y, long long ys, int T) {
    __shared__ const float* xr[64];
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const int ntok = min(64, T - t0);
    if (threadIdx.x < 64) xr[threadIdx.x] = X + (long long)(t0 + min((int)threadIdx.x, ntok - 1)) * xs;
    __syncthreads();
    float acc[4][4];
    DenseRows rp{W, rb};
    gemm_tile<FMT>(rp, FMT == 10 ? W + sofs : (const uint8_t*)0, cols, rows, r0, ntok, xr, acc);
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int r = r0 + ty * 4 + i, t = tx * 4 + j;
            if (r < rows && t < ntok) Y[(long long)(t0 + t) * ys + r] = acc[i][j];
        }
}
#define GEMM(NAME, FMT)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(const uint8_t* W, long long rb, long long sofs, int cols,  \
                                                           int rows, const float* X, long long xs, float* Y,          \
                                                           long long ys, int T) {                                      \
        gemm_dense<FMT>(W, rb, sofs, cols, rows, X, xs, Y, ys, T);                                                    \
    }
GEMM(g_r8, 10)
GEMM(g_f32, 11)
GEMM(g_bf16, 12)
GEMM(g_q4_k, 13)
GEMM(g_q5_k, 14)
GEMM(g_q6_k, 15)
GEMM(g_iq4_xs, 16)

// ---- routed experts in prefill. Pairs p = (token p/k, slot p%k) sorted by expert: offs[E+1], order[P].
// Weights: one layer in the CPU engine's packed layout (unit (slot, sl) of `unit` bytes: 256 gate rows, 256 up rows
// of `gr` bytes, then n_embd down super-blocks of `dsb` bytes); `slot_of[e]` maps an expert to its slot in it.
extern "C" __global__ void pair_sort(const int* ids, int P, int E, int* offs, int* order) {
    __shared__ int cnt[256];
    __shared__ int pos[256];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        for (int e = 0; e < E; e++) { offs[e] = s; pos[e] = s; s += cnt[e]; }
        offs[E] = s;
    }
    __syncthreads();
    // stable within an expert: one thread walks the pairs in order
    if (threadIdx.x == 0)
        for (int p = 0; p < P; p++) order[pos[ids[p]]++] = p;
}
struct GuRows {
    const uint8_t* base;
    long long unit, gr;
    int slot;
    __device__ const uint8_t* row(int r) const {
        // r in [0, 2*ff): gate rows then up rows; ff = 512 = 2 slices of 256
        const int up = r >= 512, rr = r & 511, sl = rr >> 8, ri = rr & 255;
        return base + ((long long)slot * 2 + sl) * unit + (long long)(up * 256 + ri) * gr;
    }
};
struct DnRows {
    const uint8_t* base;
    long long unit, gr, dsb;
    int slot;
    __device__ const uint8_t* row(int r) const {
        // super-block g of row r lives in unit (slot, g); dec16 adds g*dsb, so hand it a pointer offset back by that
        return base + (long long)slot * 2 * unit + 512 * gr + (long long)r * dsb;
    }
};
// For the down rows the super-blocks of one row are `unit` bytes apart, not `dsb`: decode through this adapter.
template <int FMT>
__device__ __forceinline__ void dec16_dn(const DnRows& d, int r, int c, float* w) {
    const int g = c >> 8;
    const uint8_t* sb = d.base + ((long long)d.slot * 2 + g) * d.unit + 512 * d.gr + (long long)r * d.dsb;
    dec16<FMT>(sb - (long long)g * (FMT == 13 ? 144 : 176), 0, c, w);  // dec16 indexes super-block g at g*size
}

template <int FMT>
__device__ void xgu_body(const uint8_t* base, long long unit, long long gr, const int* slot_of, const int* offs,
                         const int* order, int k, const float* X, long long xs, float* GU) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 64;
    if (t0 >= cnt || slot_of[e] < 0) return;
    __shared__ const float* xr[64];
    const int ntok = min(64, cnt - t0);
    if (threadIdx.x < 64) {
        const int p = order[offs[e] + t0 + min((int)threadIdx.x, ntok - 1)];
        xr[threadIdx.x] = X + (long long)(p / k) * xs;
    }
    __syncthreads();
    GuRows rp{base, unit, gr, slot_of[e]};
    float acc[4][4];
    const int r0 = blockIdx.x * 64;
    gemm_tile<FMT>(rp, 0, 2048, 1024, r0, ntok, xr, acc);
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int r = r0 + ty * 4 + i, t = tx * 4 + j;
            if (t < ntok) GU[(long long)(offs[e] + t0 + t) * 1024 + r] = acc[i][j];
        }
}
extern "C" __global__ void __launch_bounds__(256) xgu_iq4_xs(const uint8_t* base, long long unit, long long gr,
                                                            const int* slot_of, const int* offs, const int* order,
                                                            int k, const float* X, long long xs, float* GU) {
    xgu_body<17>(base, unit, gr, slot_of, offs, order, k, X, xs, GU);
}
extern "C" __global__ void __launch_bounds__(256) xgu_q5_k(const uint8_t* base, long long unit, long long gr,
                                                          const int* slot_of, const int* offs, const int* order, int k,
                                                          const float* X, long long xs, float* GU) {
    xgu_body<14>(base, unit, gr, slot_of, offs, order, k, X, xs, GU);
}
// h[q][i] = silu(gu[q][i]) * gu[q][512+i] for the sorted pairs
extern "C" __global__ void xswiglu(const float* gu, float* h, int P) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)P * 512) return;
    const long long q = i / 512, c = i % 512;
    h[i] = siluf(gu[q * 1024 + c]) * gu[q * 1024 + 512 + c];
}
// down: out[token][r] += w[p] * down_e[r] . h[q]  (atomic: a token's k experts land on the same row)
template <int FMT>
__device__ void xdn_body(const uint8_t* base, long long unit, long long gr, long long dsb, const int* slot_of,
                         const int* offs, const int* order, int k, const float* H, const float* wts, float* out,
                         int n) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 64;
    if (t0 >= cnt || slot_of[e] < 0) return;
    __shared__ const float* xr[64];
    const int ntok = min(64, cnt - t0);
    if (threadIdx.x < 64) xr[threadIdx.x] = H + (long long)(offs[e] + t0 + min((int)threadIdx.x, ntok - 1)) * 512;
    __syncthreads();
    // gemm_tile decodes rows through rp.row(r) + g*144; for the down layout we pass an adapter via a lambda-free path:
    __shared__ float Ws[64][33];
    __shared__ float Xs[64][33];
    DnRows dr{base, unit, gr, dsb, slot_of[e]};
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int r0 = blockIdx.x * 64;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < 512; k0 += 32) {
        if (tid < 128) {
            const int r = tid >> 1, half = tid & 1;
            float w[16];
            dec16_dn<FMT>(dr, r0 + r, k0 + 16 * half, w);
#pragma unroll
            for (int i = 0; i < 16; i++) Ws[r][16 * half + i] = w[i];
        }
        {
            const int t = tid >> 2, part = tid & 3;
            if (t < ntok) {
                const float4* xp = (const float4*)(xr[t] + k0 + part * 8);
                float4 a = xp[0], b = xp[1];
                Xs[t][part * 8 + 0] = a.x; Xs[t][part * 8 + 1] = a.y; Xs[t][part * 8 + 2] = a.z; Xs[t][part * 8 + 3] = a.w;
                Xs[t][part * 8 + 4] = b.x; Xs[t][part * 8 + 5] = b.y; Xs[t][part * 8 + 6] = b.z; Xs[t][part * 8 + 7] = b.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) Xs[t][part * 8 + i] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; kk++) {
            float wv[4], xv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = Ws[ty * 4 + i][kk];
#pragma unroll
            for (int j = 0; j < 4; j++) xv[j] = Xs[tx * 4 + j][kk];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += wv[i] * xv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int t = tx * 4 + j;
        if (t >= ntok) continue;
        const int p = order[offs[e] + t0 + t];
        const float wt = wts[p];
        float* o = out + (long long)(p / k) * n;
#pragma unroll
        for (int i = 0; i < 4; i++) atomicAdd(o + r0 + ty * 4 + i, wt * acc[i][j]);
    }
}
extern "C" __global__ void __launch_bounds__(256) xdn_q4_k(const uint8_t* base, long long unit, long long gr,
                                                          long long dsb, const int* slot_of, const int* offs,
                                                          const int* order, int k, const float* H, const float* wts,
                                                          float* out, int n) {
    xdn_body<13>(base, unit, gr, dsb, slot_of, offs, order, k, H, wts, out, n);
}
extern "C" __global__ void __launch_bounds__(256) xdn_q5_k(const uint8_t* base, long long unit, long long gr,
                                                          long long dsb, const int* slot_of, const int* offs,
                                                          const int* order, int k, const float* H, const float* wts,
                                                          float* out, int n) {
    xdn_body<14>(base, unit, gr, dsb, slot_of, offs, order, k, H, wts, out, n);
}

// ---- recurrent layers, T tokens in order
// conv: per channel, the T tokens in sequence with the 3-tap history (in place). qkv rows of `qs` floats.
extern "C" __global__ void gdn_conv_seq(const float* qkv, long long qs, const float* w, float* hist, float* c, int ch, int T,
                                        float* snap, int nsnap) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ch) return;
    float h0 = hist[j], h1 = hist[ch + j], h2 = hist[2 * ch + j];
    const float w0 = w[j * 4], w1 = w[j * 4 + 1], w2 = w[j * 4 + 2], w3 = w[j * 4 + 3];
    for (int t = 0; t < T; t++) {
        const float x = qkv[(long long)t * qs + j];
        c[(long long)t * ch + j] = siluf(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (snap && t < nsnap) {  // history after token t (rollback of speculative tokens)
            float* sp = snap + (long long)t * 3 * ch;
            sp[j] = h0;
            sp[ch + j] = h1;
            sp[2 * ch + j] = h2;
        }
    }
    hist[j] = h0;
    hist[ch + j] = h1;
    hist[2 * ch + j] = h2;
}
// recurrence over T tokens with the head's state in registers (8 warps x 16 rows x 4 per lane).
// c [T][ch], ba rows of `bas` floats, o [T][nvh*ds]
extern "C" __global__ void __launch_bounds__(256) gdn_step_seq(const float* c, int ch, const float* ba, long long bas,
                                                               const float* dt, const float* a, float* M, float* o,
                                                               int nkh, int nvh, int ds, float eps, int T, float* snap,
                                                               int nsnap) {
    const int hv = blockIdx.x, hk = hv % nkh;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    __shared__ float qn[128], kn[128];
    float* Mh = M + (long long)hv * ds * ds;
    float m[16][4];
#pragma unroll
    for (int jj = 0; jj < 16; jj++)
#pragma unroll
        for (int u = 0; u < 4; u++) m[jj][u] = Mh[(long long)(wp + 8 * jj) * ds + lane + 32 * u];
    const float scale = rsqrtf((float)ds);
    for (int t = 0; t < T; t++) {
        const float* ct = c + (long long)t * ch;
        if (threadIdx.x < 128) {
            qn[threadIdx.x] = ct[hk * ds + threadIdx.x];
            kn[threadIdx.x] = ct[nkh * ds + hk * ds + threadIdx.x];
        }
        __syncthreads();
        if (wp == 0) {
            float sq = 0.f, sk = 0.f;
            for (int i = lane; i < ds; i += 32) { sq += qn[i] * qn[i]; sk += kn[i] * kn[i]; }
            sq = warp_sum(sq);
            sk = warp_sum(sk);
            const float rq = rsqrtf(sq + eps), rk = rsqrtf(sk + eps);
            for (int i = lane; i < ds; i += 32) { qn[i] *= rq; kn[i] *= rk; }
        }
        __syncthreads();
        const float* bat = ba + (long long)t * bas;
        const float beta = sigm(bat[hv]);
        const float al = bat[nvh + hv] + dt[hv];
        const float sp = al > 20.f ? al : log1pf(expf(al));
        const float decay = expf(sp * a[hv]);
        const float* v = ct + 2 * nkh * ds + hv * ds;
        float kr[4], qr[4];
#pragma unroll
        for (int u = 0; u < 4; u++) { kr[u] = kn[lane + 32 * u]; qr[u] = qn[lane + 32 * u]; }
#pragma unroll
        for (int jj = 0; jj < 16; jj++) {
            const int j = wp + 8 * jj;
            float dk = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++) { m[jj][u] *= decay; dk += m[jj][u] * kr[u]; }
            dk = warp_sum(dk);
            const float d = (v[j] - dk) * beta;
            float dq = 0.f;
#pragma unroll
            for (int u = 0; u < 4; u++) { m[jj][u] += d * kr[u]; dq += m[jj][u] * qr[u]; }
            dq = warp_sum(dq);
            if (lane == 0) o[(long long)t * nvh * ds + hv * ds + j] = dq * scale;
        }
        if (snap && t < nsnap) {  // state after token t (the last one is the live state)
            float* sp = snap + ((long long)t * nvh + hv) * ds * ds;
#pragma unroll
            for (int jj = 0; jj < 16; jj++)
#pragma unroll
                for (int u = 0; u < 4; u++) sp[(long long)(wp + 8 * jj) * ds + lane + 32 * u] = m[jj][u];
        }
        __syncthreads();
    }
#pragma unroll
    for (int jj = 0; jj < 16; jj++)
#pragma unroll
        for (int u = 0; u < 4; u++) Mh[(long long)(wp + 8 * jj) * ds + lane + 32 * u] = m[jj][u];
}
// gated norm for T tokens: blocks (head, token); z rows of `zs` floats
extern "C" __global__ void gdn_out_seq(float* o, const float* z, long long zs, const float* w, int ds, int nvh, float eps) {
    const int h = blockIdx.x, t = blockIdx.y;
    float* oh = o + ((long long)t * nvh + h) * ds;
    const float* zh = z + (long long)t * zs + h * ds;
    float s = 0.f;
    for (int i = threadIdx.x; i < ds; i += blockDim.x) s += oh[i] * oh[i];
    s = block_sum(s);
    const float r = rsqrtf(s / ds + eps);
    for (int i = threadIdx.x; i < ds; i += blockDim.x) oh[i] = oh[i] * r * w[i] * sigm(zh[i]);
}

// ---- attention, T tokens at positions pos0.. (cache entries slot0..)
// prep: blocks (q heads + kv heads, token)
extern "C" __global__ void attn_prep_seq(const float* qf, const float* kraw, const float* vraw, const float* qnw,
                                         const float* knw, float* q, float* gate, int8_t* kc, int8_t* vc, __half* ks,
                                         __half* vs, const int* ps, int nh, int nkv, int hd, int nrope, float base,
                                         float eps) {
    const int pos0 = ps[0], slot0 = ps[1];
    __shared__ float buf[256];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float pos = (float)(pos0 + t);
    const bool isq = h < nh;
    const int kh = h - nh;
    const float* src = isq ? qf + ((long long)t * nh + h) * 2 * hd : kraw + ((long long)t * nkv + kh) * hd;
    buf[i] = src[i];
    __syncthreads();
    float s = block_sum(buf[i] * buf[i]);
    const float r = rsqrtf(s / hd + eps);
    buf[i] = buf[i] * r * (isq ? qnw[i] : knw[i]);
    __syncthreads();
    rope_vec(buf, nrope, pos, base);
    __syncthreads();
    if (isq) {
        q[((long long)t * nh + h) * hd + i] = buf[i];
        gate[((long long)t * nh + h) * hd + i] = qf[((long long)t * nh + h) * 2 * hd + hd + i];
    } else {
        const long long o = ((long long)(slot0 + t) * nkv + kh) * hd + i;
        const long long so = ((long long)(slot0 + t) * nkv + kh) * (hd / 32) + i / 32;
        kv_put(buf[i], kc, ks, o, so);
        kv_put(vraw[((long long)t * nkv + kh) * hd + i], vc, vs, o, so);
    }
}
// indexer keys for T tokens in order (pooling can need keys of the same batch): one block of d threads.
extern "C" __global__ void idx_store_seq(const float* k, __half* kraw, __half* pool, const float* knw, const int* kpos,
                                         const int* ps, int T, int d, int kp, int nrope, float base, float eps) {
    const int slot0 = ps[1];
    __shared__ float buf[128];
    const int i = threadIdx.x;
    for (int t = 0; t < T; t++) {
        const int slot = slot0 + t;
        kraw[(long long)slot * d + i] = __float2half(k[(long long)t * d + i]);
        __syncthreads();
        if ((slot + 1) % kp == 0) {
            const int b0 = slot + 1 - kp;
            float s = 0.f;
            for (int u = b0; u <= slot; u++) s += __half2float(kraw[(long long)u * d + i]);
            s /= kp;
            buf[i] = s;
            __syncthreads();
            float ss = block_sum(s * s);
            buf[i] = buf[i] * rsqrtf(ss / d + eps) * knw[i];
            __syncthreads();
            rope_vec(buf, nrope, (float)kpos[b0], base);
            __syncthreads();
            pool[(long long)(b0 / kp) * d + i] = __float2half(buf[i]);
            __syncthreads();
        }
    }
}
// queries of the indexer for T tokens: blocks (head, token), in place
extern "C" __global__ void idx_q_seq(float* q, const float* qnw, const int* ps, int nih, int d, int nrope, float base, float eps) {
    const int pos0 = ps[0];
    __shared__ float buf[128];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* qh = q + ((long long)t * nih + h) * d;
    buf[i] = qh[i];
    __syncthreads();
    float ss = block_sum(buf[i] * buf[i]);
    buf[i] = buf[i] * rsqrtf(ss / d + eps) * qnw[i];
    __syncthreads();
    rope_vec(buf, nrope, (float)(pos0 + t), base);
    __syncthreads();
    qh[i] = buf[i];
}
// scores of token t against its visible blocks: grid (block tiles, token); score [T][nbmax]
extern "C" __global__ void idx_score_seq(const float* q, const __half* pool, const int* ps, int kp, int nih, int d,
                                         float* score, int nbmax) {
    const int slot0 = ps[1];
    const int t = blockIdx.y;
    const int nv = (slot0 + t + 1) / kp;
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nv) return;
    const float* qt = q + (long long)t * nih * d;
    float tot = 0.f;
    for (int h = 0; h < nih; h++) {
        float s = 0.f;
        for (int i = lane; i < d; i += 32) s += qt[h * d + i] * __half2float(pool[(long long)b * d + i]);
        s = warp_sum(s);
        tot += fmaxf(s, 0.f);
    }
    if (lane == 0) score[(long long)t * nbmax + b] = tot * rsqrtf((float)d);
}
// per-token selection (one block per token): keep [T][kmax] entries, nkeep [T]. Dense when nv <= ntop.
extern "C" __global__ void __launch_bounds__(1024) idx_select_seq(const float* score, int nbmax, const int* ps, int ntop,
                                                                 int kp, int* keep, int kmax, int* nkeep) {
    const int slot0 = ps[1];
    const int t = blockIdx.x;
    const int rank = slot0 + t, nv = (rank + 1) / kp;
    int* kt = keep + (long long)t * kmax;
    const float* st = score + (long long)t * nbmax;
    __shared__ int cnt;
    if (nv <= ntop) {
        if (threadIdx.x == 0) nkeep[t] = -1;  // dense: entries 0..rank
        return;
    }
    const int w = select_top(st, nv, ntop, kp, rank, kt);
    if (threadIdx.x == 0) nkeep[t] = w;
}
// prefill attention: block per (token, kv head); 8 warps = the 8 q heads of the group. Keys: dense 0..rank or the
// token's keep list. K/V tiles of 32 keys staged in shared memory (f16 -> f32), online softmax per warp.
extern "C" __global__ void __launch_bounds__(256) attn_seq(const float* q, const float* gate, const int8_t* kc,
                                                           const int8_t* vc, const __half* ksc, const __half* vsc,
                                                           const int* keep, int kmax,
                                                           const int* nkeep, const int* ps, int nh, int nkv, int hd,
                                                           float scale, float* out) {
    const int slot0 = ps[1];
    const int t = blockIdx.x, g = blockIdx.y;
    const int grp = nh / nkv;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int h = g * grp + wp;
    const int rank = slot0 + t;
    const int nk = nkeep[t] < 0 ? rank + 1 : nkeep[t];
    const int* kt = nkeep[t] < 0 ? 0 : keep + (long long)t * kmax;
    __shared__ __half Ks[32][256 + 8];
    __shared__ __half Vs[32][256 + 8];
    float qv[8];
    const float* qh = q + ((long long)t * nh + h) * hd;
#pragma unroll
    for (int i = 0; i < 8; i++) qv[i] = qh[lane * 8 + i];
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int j0 = 0; j0 < nk; j0 += 32) {
        const int n = min(32, nk - j0);
        // stage: 32 keys x 256 dims x 2 (K, V) halves = 256 threads x 64 values
        for (int idx = threadIdx.x; idx < 32 * 32; idx += 256) {
            const int j = idx >> 5, part = idx & 31;  // part: 8 halves
            if (j < n) {
                const int e = kt ? kt[j0 + j] : j0 + j;
                const long long eo = (long long)e * nkv + g;
                const int2 kq = *(const int2*)(kc + eo * hd + part * 8);
                const int2 vq = *(const int2*)(vc + eo * hd + part * 8);
                const float kd = __half2float(ksc[eo * (hd / 32) + part / 4]);
                const float vd = __half2float(vsc[eo * (hd / 32) + part / 4]);
                const int8_t* kb = (const int8_t*)&kq;
                const int8_t* vb = (const int8_t*)&vq;
#pragma unroll
                for (int u = 0; u < 8; u++) {
                    Ks[j][part * 8 + u] = __float2half((float)kb[u] * kd);
                    Vs[j][part * 8 + u] = __float2half((float)vb[u] * vd);
                }
            }
        }
        __syncthreads();
        // scores: lane = key
        float sc = -INFINITY;
        if (lane < n) {
            float s = 0.f;
            for (int i = 0; i < 256; i += 2) {
                // each lane reads the whole key row; q broadcast from the warp via shuffles would be slower, use qh
                float2 kv = __half22float2(*(const __half2*)&Ks[lane][i]);
                s += kv.x * qh[i] + kv.y * qh[i + 1];
            }
            sc = s * scale;
        }
        const float mt = warp_max(sc);
        const float mn = fmaxf(m, mt);
        const float p = lane < n ? expf(sc - mn) : 0.f;
        const float corr = expf(m - mn);
        l = l * corr + warp_sum(p);
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] *= corr;
        for (int j = 0; j < n; j++) {
            const float pj = __shfl_sync(FULL, p, j);
            const __half2* vr = (const __half2*)&Vs[j][lane * 8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 vv = __half22float2(vr[i]);
                acc[2 * i] += pj * vv.x;
                acc[2 * i + 1] += pj * vv.y;
            }
        }
        m = mn;
        __syncthreads();
    }
    const float* gh = gate + ((long long)t * nh + h) * hd;
    float* oh = out + ((long long)t * nh + h) * hd;
#pragma unroll
    for (int i = 0; i < 8; i++) oh[lane * 8 + i] = acc[i] / l * sigm(gh[lane * 8 + i]);
}

// ---- PLE for T tokens: dilated causal conv over the tokens in order, per channel
extern "C" __global__ void ple_conv_seq(float* res, const float* gated, const float* normed, const float* w,
                                        float* hist, int C, int kern, int dil, int T, float* snap, int nsnap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int H = (kern - 1) * dil;  // <= 16
    float hb[16];
    for (int r = 0; r < H; r++) hb[r] = hist[(long long)r * C + c];
    for (int t = 0; t < T; t++) {
        const float x = normed[(long long)t * C + c];
        float acc = 0.f;
        for (int k = 0; k < kern; k++) {
            const int back = (kern - 1 - k) * dil;
            acc += w[c * kern + k] * (back == 0 ? x : hb[H - back]);
        }
        res[(long long)t * C + c] += gated[(long long)t * C + c] + siluf(acc);
        for (int r = 0; r < H - 1; r++) hb[r] = hb[r + 1];
        hb[H - 1] = x;
        if (snap && t < nsnap)
            for (int r = 0; r < H; r++) snap[((long long)t * H + r) * C + c] = hb[r];
    }
    for (int r = 0; r < H; r++) hist[(long long)r * C + c] = hb[r];
}

// ---- expert GEMM tiles for prefill: 128 weight rows x 32 tokens per block (256 threads, 4x4 outputs each).
// Rows come through an adapter with dec<FMT>(r, c, w).
struct GuDec {
    const uint8_t* base;
    long long unit, gr;
    int slot;
    template <int FMT>
    __device__ void dec(int r, int c, float* w) const {
        const int up = r >= 512, rr = r & 511, sl = rr >> 8, ri = rr & 255;
        dec16<FMT>(base + ((long long)slot * 2 + sl) * unit + (long long)(up * 256 + ri) * gr, 0, c, w);
    }
};
struct DnDec {
    const uint8_t* base;
    long long unit, gr, dsb;
    int slot;
    template <int FMT>
    __device__ void dec(int r, int c, float* w) const {
        const int g = c >> 8;
        const uint8_t* sb = base + ((long long)slot * 2 + g) * unit + 512 * gr + (long long)r * dsb;
        dec16<FMT>(sb - (long long)g * (FMT == 13 ? 144 : 176), 0, c, w);
    }
};
template <int FMT, class Dec>
__device__ void etile(const Dec& d, int cols, int r0, int ntok, const float* const* xrow, float acc[4][4]) {
    __shared__ float Ws[128][33];
    __shared__ float Xs[32][33];
    const int tid = threadIdx.x;
    const int ty = tid >> 3, tx = tid & 7;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += 32) {
        {
            const int r = tid >> 1, half = tid & 1;
            float w[16];
            d.template dec<FMT>(r0 + r, k0 + 16 * half, w);
#pragma unroll
            for (int i = 0; i < 16; i++) Ws[r][16 * half + i] = w[i];
        }
        {
            const int t = tid >> 3, part = tid & 7;
            if (t < ntok) {
                const float4 a = *(const float4*)(xrow[t] + k0 + part * 4);
                Xs[t][part * 4] = a.x; Xs[t][part * 4 + 1] = a.y; Xs[t][part * 4 + 2] = a.z; Xs[t][part * 4 + 3] = a.w;
            } else {
                Xs[t][part * 4] = Xs[t][part * 4 + 1] = Xs[t][part * 4 + 2] = Xs[t][part * 4 + 3] = 0.f;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float wv[4], xv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = Ws[ty * 4 + i][k];
#pragma unroll
            for (int j = 0; j < 4; j++) xv[j] = Xs[tx * 4 + j][k];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += wv[i] * xv[j];
        }
        __syncthreads();
    }
}
// grid (1024/128, token tiles of 32, E)
template <int FMT>
__device__ void egu(const uint8_t* base, long long unit, long long gr, const int* slot_of, const int* offs,
                    const int* order, int k, const float* X, long long xs, float* GU) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 32;
    if (t0 >= cnt || slot_of[e] < 0) return;
    __shared__ const float* xr[32];
    const int ntok = min(32, cnt - t0);
    if (threadIdx.x < 32) {
        const int p = order[offs[e] + t0 + min((int)threadIdx.x, ntok - 1)];
        xr[threadIdx.x] = X + (long long)(p / k) * xs;
    }
    __syncthreads();
    GuDec d{base, unit, gr, slot_of[e]};
    float acc[4][4];
    const int r0 = blockIdx.x * 128;
    etile<FMT>(d, 2048, r0, ntok, xr, acc);
    const int ty = threadIdx.x >> 3, tx = threadIdx.x & 7;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = tx * 4 + j;
            if (t < ntok) GU[(long long)(offs[e] + t0 + t) * 1024 + r0 + ty * 4 + i] = acc[i][j];
        }
}
// grid (n/128, token tiles of 32, E)
template <int FMT>
__device__ void edn(const uint8_t* base, long long unit, long long gr, long long dsb, const int* slot_of,
                    const int* offs, const int* order, int k, const float* H, const float* wts, float* out, int n) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 32;
    if (t0 >= cnt || slot_of[e] < 0) return;
    __shared__ const float* xr[32];
    const int ntok = min(32, cnt - t0);
    if (threadIdx.x < 32) xr[threadIdx.x] = H + (long long)(offs[e] + t0 + min((int)threadIdx.x, ntok - 1)) * 512;
    __syncthreads();
    DnDec d{base, unit, gr, dsb, slot_of[e]};
    float acc[4][4];
    const int r0 = blockIdx.x * 128;
    etile<FMT>(d, 512, r0, ntok, xr, acc);
    const int ty = threadIdx.x >> 3, tx = threadIdx.x & 7;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int t = tx * 4 + j;
        if (t >= ntok) continue;
        const int p = order[offs[e] + t0 + t];
        const float wt = wts[p];
        float* o = out + (long long)(p / k) * n + r0 + ty * 4;
#pragma unroll
        for (int i = 0; i < 4; i++) atomicAdd(o + i, wt * acc[i][j]);
    }
}
extern "C" __global__ void __launch_bounds__(256) egu_iq4_xs(const uint8_t* base, long long unit, long long gr, const int* slot_of, const int* offs, const int* order, int k, const float* X, long long xs, float* GU) { egu<17>(base, unit, gr, slot_of, offs, order, k, X, xs, GU); }
extern "C" __global__ void __launch_bounds__(256) egu_q5_k(const uint8_t* base, long long unit, long long gr, const int* slot_of, const int* offs, const int* order, int k, const float* X, long long xs, float* GU) { egu<14>(base, unit, gr, slot_of, offs, order, k, X, xs, GU); }
extern "C" __global__ void __launch_bounds__(256) edn_q4_k(const uint8_t* base, long long unit, long long gr, long long dsb, const int* slot_of, const int* offs, const int* order, int k, const float* H, const float* wts, float* out, int n) { edn<13>(base, unit, gr, dsb, slot_of, offs, order, k, H, wts, out, n); }
extern "C" __global__ void __launch_bounds__(256) edn_q5_k(const uint8_t* base, long long unit, long long gr, long long dsb, const int* slot_of, const int* offs, const int* order, int k, const float* H, const float* wts, float* out, int n) { edn<14>(base, unit, gr, dsb, slot_of, offs, order, k, H, wts, out, n); }

// ---- GPU-resident (hot) experts in decode: pair p = blockIdx.y (token p / k), GPU slot map[ids[p]] (-1: on the CPU,
// skipped). Slot s of W at W + s*exp_bytes, rows of row_bytes in the repacked formats. x: per token (xs = n) or
// per pair (xs < 0: x + p*cols). y[p][rows], times wts[p] when given.
template <int FMT>
__device__ void m16x_body(const uint8_t* W, long long exp_bytes, long long row_bytes, int cols, int rows, const int* ids,
                          const int* map, int k, const float* x, long long xs, float* y, const float* wts, int lpr) {
    const int p = blockIdx.y;
    const int slot = map[ids[p]];
    if (slot < 0) return;
    const float* xp = xs < 0 ? x + (long long)p * cols : x + (long long)(p / k) * xs;
    mv16_body<FMT>(W + (size_t)slot * exp_bytes, row_bytes, 0, cols, rows, xp, 0, y + (long long)p * rows, 0, 1,
                   wts ? wts + p : 0, lpr);
}
extern "C" __global__ void __launch_bounds__(128) m16x_iq4_xs(const uint8_t* W, long long eb, long long rb, int cols, int rows, const int* ids, const int* map, int k, const float* x, long long xs, float* y, const float* wts, int lpr) { m16x_body<16>(W, eb, rb, cols, rows, ids, map, k, x, xs, y, wts, lpr); }
extern "C" __global__ void __launch_bounds__(128) m16x_q4_k(const uint8_t* W, long long eb, long long rb, int cols, int rows, const int* ids, const int* map, int k, const float* x, long long xs, float* y, const float* wts, int lpr) { m16x_body<13>(W, eb, rb, cols, rows, ids, map, k, x, xs, y, wts, lpr); }
extern "C" __global__ void __launch_bounds__(128) m16x_q5_k(const uint8_t* W, long long eb, long long rb, int cols, int rows, const int* ids, const int* map, int k, const float* x, long long xs, float* y, const float* wts, int lpr) { m16x_body<14>(W, eb, rb, cols, rows, ids, map, k, x, xs, y, wts, lpr); }

// ---- decode matvec through a row decoder (expert slots in the CPU engine's packed layout)
template <int FMT, class Dec>
__device__ void mvd_body(const Dec& d, int cols, int rows, const float* x, float* y, const float* scale, int lpr) {
    const int lane = threadIdx.x & 31;
    const int rpw = 32 / lpr;
    const int sub = lane / lpr, sl = lane % lpr;
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * rpw + sub;
    const bool live = r < rows;
    float acc = 0.f;
    if (live) {
        for (int c = sl * 16; c < cols; c += lpr * 16) {
            float w[16];
            d.template dec<FMT>(r, c, w);
            const float4* xv = (const float4*)(x + c);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 v = xv[i];
                acc += w[4 * i] * v.x + w[4 * i + 1] * v.y + w[4 * i + 2] * v.z + w[4 * i + 3] * v.w;
            }
        }
    }
    for (int o = lpr / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
    if (live && sl == 0) y[r] = (scale ? scale[0] : 1.f) * acc;
}
// gate|up of the GPU-cached experts: pair p = blockIdx.y, slot = map[ids[p]] (-1: CPU). y[p][1024].
template <int FMT>
__device__ void mxgu(const uint8_t* base, long long unit, long long gr, const int* ids, const int* map, int k,
                     const float* x, long long xs, float* y) {
    const int p = blockIdx.y;
    const int slot = map[ids[p]];
    if (slot < 0) return;
    GuDec d{base, unit, gr, slot};
    mvd_body<FMT>(d, 2048, 1024, x + (long long)(p / k) * xs, y + (long long)p * 1024, 0, 32);
}
template <int FMT>
__device__ void mxdn(const uint8_t* base, long long unit, long long gr, long long dsb, const int* ids, const int* map,
                     const float* h, float* y, const float* wts, int n) {
    const int p = blockIdx.y;
    const int slot = map[ids[p]];
    if (slot < 0) return;
    DnDec d{base, unit, gr, dsb, slot};
    mvd_body<FMT>(d, 512, n, h + (long long)p * 512, y + (long long)p * n, wts + p, 32);
}
extern "C" __global__ void __launch_bounds__(128) mxgu_iq4_xs(const uint8_t* base, long long unit, long long gr, const int* ids, const int* map, int k, const float* x, long long xs, float* y) { mxgu<17>(base, unit, gr, ids, map, k, x, xs, y); }
extern "C" __global__ void __launch_bounds__(128) mxgu_q5_k(const uint8_t* base, long long unit, long long gr, const int* ids, const int* map, int k, const float* x, long long xs, float* y) { mxgu<14>(base, unit, gr, ids, map, k, x, xs, y); }
extern "C" __global__ void __launch_bounds__(128) mxdn_q4_k(const uint8_t* base, long long unit, long long gr, long long dsb, const int* ids, const int* map, const float* h, float* y, const float* wts, int n) { mxdn<13>(base, unit, gr, dsb, ids, map, h, y, wts, n); }
extern "C" __global__ void __launch_bounds__(128) mxdn_q5_k(const uint8_t* base, long long unit, long long gr, long long dsb, const int* ids, const int* map, const float* h, float* y, const float* wts, int n) { mxdn<14>(base, unit, gr, dsb, ids, map, h, y, wts, n); }

// hand-off to the CPU through mapped host memory: x [n] | ids [k] (bits) | wts [k]
extern "C" __global__ void stage_out(const float* x, const int* ids, const float* wts, float* dst, int n, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = x[i];
    else if (i < n + k) dst[i] = __int_as_float(ids[i - n]);
    else if (i < n + 2 * k) dst[i] = wts[i - n - k];
}

// top-K logits in two stages: 128 blocks each keep the top K of their slice, then one block picks the top K of those.
// stage 1: candidates [128][K] values + ids
extern "C" __global__ void __launch_bounds__(256) topk1(const float* x, int n, int K, float* cv, int* ci) {
    __shared__ float v[4096];
    __shared__ int id[4096];
    __shared__ float bv[256];
    __shared__ int bi[256];
    const int per = (n + gridDim.x - 1) / gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n, lo + per);
    const int m = hi - lo;  // <= 4096 (n <= 128 * 4096)
    for (int i = threadIdx.x; i < m; i += blockDim.x) { v[i] = x[lo + i]; id[i] = lo + i; }
    __syncthreads();
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int bix = -1;
        for (int i = threadIdx.x; i < m; i += blockDim.x)
            if (v[i] > best || (v[i] == best && bix >= 0 && id[i] < id[bix])) { best = v[i]; bix = i; }
        bv[threadIdx.x] = best;
        bi[threadIdx.x] = bix;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                const float a = bv[threadIdx.x], b = bv[threadIdx.x + s];
                const int ia = bi[threadIdx.x], ib = bi[threadIdx.x + s];
                if (ib >= 0 && (ia < 0 || b > a || (b == a && id[ib] < id[ia]))) { bv[threadIdx.x] = b; bi[threadIdx.x] = ib; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int w = bi[0];
            cv[blockIdx.x * K + k] = w >= 0 ? v[w] : -INFINITY;
            ci[blockIdx.x * K + k] = w >= 0 ? id[w] : 0;
            if (w >= 0) v[w] = -INFINITY;
        }
        __syncthreads();
    }
}
// stage 2: the top K of the nc candidates, sorted descending
extern "C" __global__ void __launch_bounds__(1024) topk2(float* cv, const int* ci, int nc, int K, float* vals, int* idx) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int bix = -1;
        for (int i = threadIdx.x; i < nc; i += blockDim.x)
            if (cv[i] > best || (cv[i] == best && bix >= 0 && ci[i] < ci[bix])) { best = cv[i]; bix = i; }
        bv[threadIdx.x] = best;
        bi[threadIdx.x] = bix;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                const float a = bv[threadIdx.x], b = bv[threadIdx.x + s];
                const int ia = bi[threadIdx.x], ib = bi[threadIdx.x + s];
                if (ib >= 0 && (ia < 0 || b > a || (b == a && ci[ib] < ci[ia]))) { bv[threadIdx.x] = b; bi[threadIdx.x] = ib; }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int w = bi[0];
            vals[k] = w >= 0 ? cv[w] : -INFINITY;
            idx[k] = w >= 0 ? ci[w] : 0;
            if (w >= 0) cv[w] = -INFINITY;
        }
        __syncthreads();
    }
}

// MTP input: cat[(t*hc + s)][0..n) = e[t], [n..2n) = h[t][s]  (both already normed)
extern "C" __global__ void mtp_cat(const float* e, const float* h, float* cat, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ts = blockIdx.y;
    if (i >= n) return;
    const int t = ts / hc;
    cat[(long long)ts * 2 * n + i] = e[(long long)t * n + i];
    cat[(long long)ts * 2 * n + n + i] = h[(long long)ts * n + i];
}

// verify-batch attention, split-K like the decode kernel but for row `trow` of a small batch: keys are the row's
// keep list, or (nkeep < 0: dense) entries 0 .. ps[1] + trow.
extern "C" __global__ void __launch_bounds__(128) attn_part_v(const float* q, const int8_t* kc, const int8_t* vc,
                                                              const __half* ks, const __half* vs, const int* keep, int kmax,
                                                              const int* nkeep, const int* ps, int trow, int nh, int nkv,
                                                              int hd, int grp, float scale, float* pm, float* pl,
                                                              float* pacc, int nchunks) {
    const int h = blockIdx.x, ck = blockIdx.y;
    const int nk0 = nkeep[trow];
    const int nk = nk0 < 0 ? ps[1] + trow + 1 : nk0;
    const int* kt = nk0 < 0 ? 0 : keep + (long long)trow * kmax;
    const int k0 = ck * CH;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    __shared__ float qs[256];
    __shared__ float sc[CH];
    const int g = h / grp;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = q[((long long)trow * nh + h) * hd + i];
    __syncthreads();
    const long long po = (long long)h * nchunks + ck;
    if (k0 >= nk) {
        if (threadIdx.x == 0) { pm[po] = -INFINITY; pl[po] = 0.f; }
        for (int i = threadIdx.x; i < hd; i += blockDim.x) pacc[po * hd + i] = 0.f;
        return;
    }
    const int n = min(CH, nk - k0);
    for (int j = wp; j < n; j += 4) {
        const int e = kt ? kt[k0 + j] : k0 + j;
        const long long eo = ((long long)e * nkv + g);
        const int2 kq = *(const int2*)(kc + eo * hd + lane * 8);
        const float kd = __half2float(ks[eo * (hd / 32) + lane / 4]);
        const int8_t* kb = (const int8_t*)&kq;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += (float)kb[i] * qs[lane * 8 + i];
        s = warp_sum(s * kd);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_max(m);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float p = expf(sc[j] - m);
        sc[j] = p;
        l += p;
    }
    l = block_sum(l);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; j++) {
            const int e = kt ? kt[k0 + j] : k0 + j;
            const long long eo = ((long long)e * nkv + g);
            acc += sc[j] * (float)vc[eo * hd + i] * __half2float(vs[eo * (hd / 32) + i / 32]);
        }
        pacc[po * hd + i] = acc;
    }
    if (threadIdx.x == 0) { pm[po] = m; pl[po] = l; }
}
extern "C" __global__ void attn_reduce_v(const float* pm, const float* pl, const float* pacc, const float* gate,
                                         float* out, int hd, int nh, int nchunks, const int* nkeep, const int* ps, int trow) {
    const int h = blockIdx.x, i = threadIdx.x;
    const int nk0 = nkeep[trow];
    const int nk = nk0 < 0 ? ps[1] + trow + 1 : nk0;
    const int used = min(nchunks, (nk + CH - 1) / CH);
    float m = -INFINITY;
    for (int c = 0; c < used; c++) m = fmaxf(m, pm[(long long)h * nchunks + c]);
    float l = 0.f, acc = 0.f;
    for (int c = 0; c < used; c++) {
        long long po = (long long)h * nchunks + c;
        float f = expf(pm[po] - m);
        l += pl[po] * f;
        acc += pacc[po * hd + i] * f;
    }
    const long long o = ((long long)trow * nh + h) * hd + i;
    out[o] = acc / l * sigm(gate[o]);
}

// ---------------------------------------------------------------------------------------------------------------
// Decode / verify attention over a key list, tiled: block (kv group, chunk of CK keys), one warp per q head of the
// group (8). The chunk's int8 K/V rows and scales are staged in shared memory once with wide independent loads and
// shared by the group's heads (latency-bound otherwise). hd = 256. Partials m, l, acc[hd] per (head, chunk).
#define CK 32
__device__ __forceinline__ void attn_tile(const float* q, const int8_t* kc, const int8_t* vc, const __half* ks,
                                          const __half* vs, const int* kt, int nk, int nkv, float scale, float* pm,
                                          float* pl, float* pacc, int nchunks) {
    const int g = blockIdx.x, ck = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int grp = blockDim.x >> 5;
    const int h = g * grp + wp;
    const int hd = 256;
    const long long po = (long long)h * nchunks + ck;
    const int k0 = ck * CK;
    if (k0 >= nk) {
        if (lane == 0) { pm[po] = -INFINITY; pl[po] = 0.f; }
        for (int i = lane; i < hd; i += 32) pacc[po * hd + i] = 0.f;
        return;
    }
    const int n = min(CK, nk - k0);
    __shared__ __align__(16) int8_t Ks[CK][256];
    __shared__ __align__(16) int8_t Vs[CK][256];
    __shared__ float Kd[CK][8];
    __shared__ float Vd[CK][8];
    __shared__ int es[CK];
    for (int j = threadIdx.x; j < n; j += blockDim.x) es[j] = kt ? kt[k0 + j] : k0 + j;
    __syncthreads();
    for (int x = threadIdx.x; x < n * 16; x += blockDim.x) {
        const int j = x >> 4, c = x & 15;
        const long long eo = (long long)es[j] * nkv + g;
        *(uint4*)&Ks[j][c * 16] = *(const uint4*)(kc + eo * hd + c * 16);
        *(uint4*)&Vs[j][c * 16] = *(const uint4*)(vc + eo * hd + c * 16);
    }
    for (int x = threadIdx.x; x < n * 8; x += blockDim.x) {
        const int j = x >> 3, c = x & 7;
        const long long eo = (long long)es[j] * nkv + g;
        Kd[j][c] = __half2float(ks[eo * 8 + c]);
        Vd[j][c] = __half2float(vs[eo * 8 + c]);
    }
    float qv[8];
    {
        const float4* qp = (const float4*)(q + (long long)h * hd + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w; qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
    }
    __syncthreads();
    float my = -INFINITY;
    for (int j = 0; j < n; j++) {
        const int2 kq = *(const int2*)&Ks[j][lane * 8];
        const int8_t* kb = (const int8_t*)&kq;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += (float)kb[i] * qv[i];
        // each lane's 8 values belong to its own 32-value group: scale before the warp sum
        s = warp_sum(s * Kd[j][lane >> 2]);
        if (lane == j) my = s * scale;
    }
    const float m = warp_max(my);
    const float p = lane < n ? expf(my - m) : 0.f;
    const float l = warp_sum(p);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; j++) {
        const float pj = __shfl_sync(FULL, p, j) * Vd[j][lane >> 2];
        const int2 vq = *(const int2*)&Vs[j][lane * 8];
        const int8_t* vb = (const int8_t*)&vq;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] += pj * (float)vb[i];
    }
    float4* op = (float4*)(pacc + po * hd + lane * 8);
    op[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    op[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) { pm[po] = m; pl[po] = l; }
}
// decode: keys keep[0..nk) (nk from the device)
extern "C" __global__ void __launch_bounds__(256) attn_tile_d(const float* q, const int8_t* kc, const int8_t* vc,
                                                              const __half* ks, const __half* vs, const int* keep,
                                                              const int* nkp, int nkv, float scale, float* pm, float* pl,
                                                              float* pacc, int nchunks) {
    attn_tile(q, kc, vc, ks, vs, keep, nkp[0], nkv, scale, pm, pl, pacc, nchunks);
}
// verify row trow: its keep list (or dense 0..rank when nkeep < 0)
extern "C" __global__ void __launch_bounds__(256) attn_tile_v(const float* q, const int8_t* kc, const int8_t* vc,
                                                              const __half* ks, const __half* vs, const int* keep, int kmax,
                                                              const int* nkeep, const int* ps, int trow, int nh, int nkv,
                                                              float scale, float* pm, float* pl, float* pacc, int nchunks) {
    const int nk0 = nkeep[trow];
    const int nk = nk0 < 0 ? ps[1] + trow + 1 : nk0;
    const int* kt = nk0 < 0 ? 0 : keep + (long long)trow * kmax;
    attn_tile(q + (long long)trow * nh * 256, kc, vc, ks, vs, kt, nk, nkv, scale, pm, pl, pacc, nchunks);
}
__device__ __forceinline__ void attn_comb(const float* pm, const float* pl, const float* pacc, int hd, int nchunks,
                                          int nk, int h, int i, float& acc, float& l) {
    const int used = min(nchunks, (nk + CK - 1) / CK);
    float m = -INFINITY;
    for (int c = 0; c < used; c++) m = fmaxf(m, pm[(long long)h * nchunks + c]);
    l = 0.f;
    acc = 0.f;
    for (int c = 0; c < used; c++) {
        const long long po = (long long)h * nchunks + c;
        const float f = expf(pm[po] - m);
        l += pl[po] * f;
        acc += pacc[po * hd + i] * f;
    }
}
extern "C" __global__ void attn_reduce_t(const float* pm, const float* pl, const float* pacc, const float* gate,
                                         float* out, int hd, int nchunks, const int* nkp) {
    const int h = blockIdx.x, i = threadIdx.x;
    float acc, l;
    attn_comb(pm, pl, pacc, hd, nchunks, nkp[0], h, i, acc, l);
    out[h * hd + i] = acc / l * sigm(gate[h * hd + i]);
}
extern "C" __global__ void attn_reduce_tv(const float* pm, const float* pl, const float* pacc, const float* gate,
                                          float* out, int hd, int nh, int nchunks, const int* nkeep, const int* ps, int trow) {
    const int h = blockIdx.x, i = threadIdx.x;
    const int nk0 = nkeep[trow];
    const int nk = nk0 < 0 ? ps[1] + trow + 1 : nk0;
    float acc, l;
    attn_comb(pm, pl, pacc, hd, nchunks, nk, h, i, acc, l);
    const long long o = ((long long)trow * nh + h) * hd + i;
    out[o] = acc / l * sigm(gate[o]);
}

// ===============================================================================================================
// Tensor-core prefill GEMMs: weights decoded to f16 and activations rounded to f16 (scaled by 2^-8 so that no
// activation can overflow; the sums are scaled back) in shared memory, mma.sync m16n8k16 with f32 accumulation
// (f16 keeps 11 bits: bf16 operands were ~8x further from the f32 kernels). A block is 128 weight rows x NT tokens (256 threads, 8 warps as 4 x 2: 32 rows x
// NT/2 tokens each), k in steps of 32 with a double-buffered tile (one barrier per step).
// ===============================================================================================================
__device__ __forceinline__ uint32_t pk_bf16(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *(uint32_t*)&v;
}
#define XSCALE 0.00390625f
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#define TLD 40  // shared row stride in bf16 (80 bytes: 16-byte aligned rows, ldmatrix without bank conflicts)

// Rows r0..r0+127 of the decoder `d` (cols multiple of 32) times the NT token rows xrow[] (ntok live); epi(r, t, v)
// for each live output.
template <int FMT, int NT, class Dec, class Epi>
__device__ __forceinline__ void tc_tile(const Dec& d, int cols, int rows, int r0, int ntok, const float* const* xrow,
                                        Epi epi) {
    __shared__ __align__(16) __half Ws[2][128 * TLD];
    __shared__ __align__(16) __half Xs[2][NT * TLD];
    constexpr int NTW = NT / 16;  // n8 tiles per warp
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;
    float acc[2][NTW][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NTW; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    const int dr = tid >> 1, dh = tid & 1;
    const bool rlive = r0 + dr < rows;
    constexpr int XPT = NT * 32 / 256;  // activations per thread per step
    constexpr int TPR = 32 / XPT;
    const int xt = tid / TPR, xk = (tid % TPR) * XPT;
    const float* xp = xrow[xt];
    const bool xlive = xt < ntok;
    int buf = 0;
    for (int k0 = 0; k0 < cols; k0 += 32, buf ^= 1) {
        {
            float w[16];
            if (rlive) {
                d.template dec<FMT>(r0 + dr, k0 + 16 * dh, w);
            } else {
#pragma unroll
                for (int i = 0; i < 16; i++) w[i] = 0.f;
            }
            uint4* dst = (uint4*)&Ws[buf][dr * TLD + 16 * dh];
            dst[0] = make_uint4(pk_bf16(w[0], w[1]), pk_bf16(w[2], w[3]), pk_bf16(w[4], w[5]), pk_bf16(w[6], w[7]));
            dst[1] = make_uint4(pk_bf16(w[8], w[9]), pk_bf16(w[10], w[11]), pk_bf16(w[12], w[13]), pk_bf16(w[14], w[15]));
        }
        {
            uint32_t pk[XPT / 2];
            if (xlive) {
                const float4* s = (const float4*)(xp + k0 + xk);
#pragma unroll
                for (int i = 0; i < XPT / 4; i++) {
                    const float4 a = s[i];
                    pk[2 * i] = pk_bf16(a.x * XSCALE, a.y * XSCALE);
                    pk[2 * i + 1] = pk_bf16(a.z * XSCALE, a.w * XSCALE);
                }
            } else {
#pragma unroll
                for (int i = 0; i < XPT / 2; i++) pk[i] = 0;
            }
            uint4* dst = (uint4*)&Xs[buf][xt * TLD + xk];
#pragma unroll
            for (int j = 0; j < XPT / 8; j++) dst[j] = make_uint4(pk[4 * j], pk[4 * j + 1], pk[4 * j + 2], pk[4 * j + 3]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int row = wm * 32 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldsm4(a[mi], &Ws[buf][row * TLD + kk + (lane >> 4) * 8]);
            }
#pragma unroll
            for (int nj = 0; nj < NTW / 2; nj++) {
                const int tok = wn * (NT / 2) + nj * 16 + (lane & 7) + (lane >> 4) * 8;
                uint32_t b[4];
                ldsm4(b, &Xs[buf][tok * TLD + kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    mma16816(acc[mi][2 * nj], a[mi], b[0], b[1]);
                    mma16816(acc[mi][2 * nj + 1], a[mi], b[2], b[3]);
                }
            }
        }
    }
    const int g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int nj = 0; nj < NTW; nj++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int r = r0 + wm * 32 + mi * 16 + g + h * 8;
                    const int t = wn * (NT / 2) + nj * 8 + tq * 2 + e;
                    if (r < rows && t < ntok) epi(r, t, acc[mi][nj][h * 2 + e] * (1.f / XSCALE));
                }
}

struct DenseDec {
    const uint8_t* W;
    long long rb;
    const uint8_t* S;
    int cols;
    template <int FMT>
    __device__ __forceinline__ void dec(int r, int c, float* w) const {
        dec16<FMT>(W + (size_t)r * rb, S ? S + (size_t)r * (cols / 32) * 2 : (const uint8_t*)0, c, w);
    }
};
// Y[t][r] = W_r . X[t]: grid (rows/128, T/NT)
template <int FMT, int NT>
__device__ void tg_dense(const uint8_t* W, long long rb, long long sofs, int cols, int rows, const float* X,
                         long long xs, float* Y, long long ys, int T) {
    __shared__ const float* xr[NT];
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * NT;
    const int ntok = min(NT, T - t0);
    for (int i = threadIdx.x; i < NT; i += blockDim.x) xr[i] = X + (long long)(t0 + min(i, ntok - 1)) * xs;
    __syncthreads();
    DenseDec d{W, rb, FMT == 10 ? W + sofs : (const uint8_t*)0, cols};
    tc_tile<FMT, NT>(d, cols, rows, r0, ntok, xr, [&](int r, int t, float v) { Y[(long long)(t0 + t) * ys + r] = v; });
}
#define TGEMM(NAME, FMT)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256) tg128_##NAME(const uint8_t* W, long long rb, long long sofs,      \
                                                                   int cols, int rows, const float* X, long long xs,  \
                                                                   float* Y, long long ys, int T) {                    \
        tg_dense<FMT, 128>(W, rb, sofs, cols, rows, X, xs, Y, ys, T);                                                  \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) tg64_##NAME(const uint8_t* W, long long rb, long long sofs,       \
                                                                  int cols, int rows, const float* X, long long xs,   \
                                                                  float* Y, long long ys, int T) {                     \
        tg_dense<FMT, 64>(W, rb, sofs, cols, rows, X, xs, Y, ys, T);                                                   \
    }
TGEMM(r8, 10)
TGEMM(bf16, 12)
TGEMM(q4_k, 13)
TGEMM(q5_k, 14)
TGEMM(q6_k, 15)
TGEMM(iq4_xs, 16)

// routed experts (grid (rows/128, token tiles of 64, E)), as egu/edn but each expert's packed units found through
// eptr[e] (0: the expert does not run here). exp_ptrs builds it: a GPU-cached expert (map[e] >= 0) from the cache,
// else from the stage (when there is one).
extern "C" __global__ void exp_ptrs(const int* map, int E, unsigned long long cache, unsigned long long stage,
                                    long long esz, unsigned long long* eptr, const int* sel) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int s = map ? map[e] : -1;
    // sel (a split prefill): which experts the stage holds; the others run on the CPU
    eptr[e] = s >= 0 ? cache + (unsigned long long)s * esz : (stage && (!sel || sel[e]) ? stage + (unsigned long long)e * esz : 0ull);
}
template <int FMT>
__device__ void tgu(const unsigned long long* eptr, long long unit, long long gr, const int* offs, const int* order,
                    int k, const float* X, long long xs, float* GU) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 64;
    const uint8_t* base = (const uint8_t*)eptr[e];
    if (t0 >= cnt || !base) return;
    __shared__ const float* xr[64];
    const int ntok = min(64, cnt - t0);
    if (threadIdx.x < 64) {
        const int p = order[offs[e] + t0 + min((int)threadIdx.x, ntok - 1)];
        xr[threadIdx.x] = X + (long long)(p / k) * xs;
    }
    __syncthreads();
    GuDec d{base, unit, gr, 0};
    const long long ob = (long long)(offs[e] + t0) * 1024;
    tc_tile<FMT, 64>(d, 2048, 1024, blockIdx.x * 128, ntok, xr, [&](int r, int t, float v) { GU[ob + (long long)t * 1024 + r] = v; });
}
template <int FMT>
__device__ void tdn(const unsigned long long* eptr, long long unit, long long gr, long long dsb, const int* offs,
                    const int* order, int k, const float* H, const float* wts, float* out, int n) {
    const int e = blockIdx.z;
    const int cnt = offs[e + 1] - offs[e];
    const int t0 = blockIdx.y * 64;
    const uint8_t* base = (const uint8_t*)eptr[e];
    if (t0 >= cnt || !base) return;
    __shared__ const float* xr[64];
    __shared__ float* orow[64];
    __shared__ float ow[64];
    const int ntok = min(64, cnt - t0);
    if (threadIdx.x < 64) {
        const int i = offs[e] + t0 + min((int)threadIdx.x, ntok - 1);
        xr[threadIdx.x] = H + (long long)i * 512;
        const int p = order[i];
        orow[threadIdx.x] = out + (long long)(p / k) * n;
        ow[threadIdx.x] = wts[p];
    }
    __syncthreads();
    DnDec d{base, unit, gr, dsb, 0};
    tc_tile<FMT, 64>(d, 512, n, blockIdx.x * 128, ntok, xr, [&](int r, int t, float v) { atomicAdd(orow[t] + r, ow[t] * v); });
}
extern "C" __global__ void __launch_bounds__(256) tgu_iq4_xs(const unsigned long long* eptr, long long unit, long long gr, const int* offs, const int* order, int k, const float* X, long long xs, float* GU) { tgu<17>(eptr, unit, gr, offs, order, k, X, xs, GU); }
extern "C" __global__ void __launch_bounds__(256) tgu_q5_k(const unsigned long long* eptr, long long unit, long long gr, const int* offs, const int* order, int k, const float* X, long long xs, float* GU) { tgu<14>(eptr, unit, gr, offs, order, k, X, xs, GU); }
extern "C" __global__ void __launch_bounds__(256) tdn_q4_k(const unsigned long long* eptr, long long unit, long long gr, long long dsb, const int* offs, const int* order, int k, const float* H, const float* wts, float* out, int n) { tdn<13>(eptr, unit, gr, dsb, offs, order, k, H, wts, out, n); }
extern "C" __global__ void __launch_bounds__(256) tdn_q5_k(const unsigned long long* eptr, long long unit, long long gr, long long dsb, const int* offs, const int* order, int k, const float* H, const float* wts, float* out, int n) { tdn<14>(eptr, unit, gr, dsb, offs, order, k, H, wts, out, n); }

// ---- GDN recurrence for T tokens, parallel over state rows.
// gdn_prep: l2-normalize each head's q and k in place (c rows of ch floats: q heads then k heads, ds each), q also
// times ds^-1/2 (the output scale); block 0 turns ba's (b, a) into (beta, decay) in place. grid (2*nkh, T), block ds.
extern "C" __global__ void gdn_prep(float* c, int ch, float* ba, long long bas, const float* dt, const float* a,
                                    int nkh, int nvh, int ds, float eps) {
    const int t = blockIdx.y, w = blockIdx.x;
    float* p = c + (long long)t * ch + (long long)w * ds;
    const float x = threadIdx.x < ds ? p[threadIdx.x] : 0.f;
    const float s = block_sum(x * x);
    float r = rsqrtf(s + eps);
    if (w < nkh) r *= rsqrtf((float)ds);
    if (threadIdx.x < ds) p[threadIdx.x] = x * r;
    if (w == 0)
        for (int h = threadIdx.x; h < nvh; h += blockDim.x) {
            float* bt = ba + (long long)t * bas;
            const float al = bt[nvh + h] + dt[h];
            const float sp = al > 20.f ? al : log1pf(expf(al));
            bt[h] = sigm(bt[h]);
            bt[nvh + h] = expf(sp * a[h]);
        }
}
// gdn_scan<R>: R rows j of value head hv's state (M [nvh][ds (j)][ds (i)]) per 8-lane group, 16 values of each per
// lane; 4 groups per warp, grid nvh*ds/(32R). No barriers: rows are independent, the next token's inputs are loaded
// a step ahead, and the R rows share the q, k loads.
template <int R>
__device__ void gdn_scan_body(const float* c, int ch, const float* ba, long long bas, float* M, float* o, int nkh,
                              int nvh, int ds, int T, float* snap) {
    const int bph = ds / (32 * R);
    const int hv = blockIdx.x / bph, hk = hv % nkh;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int j0 = ((blockIdx.x % bph) * 32 + wp * 4 + (lane >> 3)) * R;
    const int i0 = (lane & 7) * 16;
    float m[R][16];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float4 v4 = ((const float4*)(M + ((long long)hv * ds + j0 + r) * ds + i0))[u];
            m[r][4 * u] = v4.x; m[r][4 * u + 1] = v4.y; m[r][4 * u + 2] = v4.z; m[r][4 * u + 3] = v4.w;
        }
    const long long qo = (long long)hk * ds + i0, ko = (long long)nkh * ds + hk * ds + i0, vo = 2LL * nkh * ds + (long long)hv * ds + j0;
    float4 kq[8];
    float vj[R], b0 = 0.f, b1 = 0.f;
    auto load = [&](int t) {
        const float* ct = c + (long long)t * ch;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            kq[u] = ((const float4*)(ct + ko))[u];
            kq[4 + u] = ((const float4*)(ct + qo))[u];
        }
#pragma unroll
        for (int r = 0; r < R; r++) vj[r] = ct[vo + r];
        b0 = ba[(long long)t * bas + hv];
        b1 = ba[(long long)t * bas + nvh + hv];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; t++) {
        float k[16], q[16], v[R];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            k[4 * u] = kq[u].x; k[4 * u + 1] = kq[u].y; k[4 * u + 2] = kq[u].z; k[4 * u + 3] = kq[u].w;
            q[4 * u] = kq[4 + u].x; q[4 * u + 1] = kq[4 + u].y; q[4 * u + 2] = kq[4 + u].z; q[4 * u + 3] = kq[4 + u].w;
        }
#pragma unroll
        for (int r = 0; r < R; r++) v[r] = vj[r];
        const float beta = b0, decay = b1;
        if (t + 1 < T) load(t + 1);
        float dk[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i += 2) { d0 += m[r][i] * k[i]; d1 += m[r][i + 1] * k[i + 1]; }
            dk[r] = d0 + d1;
        }
#pragma unroll
        for (int o2 = 4; o2 > 0; o2 >>= 1)
#pragma unroll
            for (int r = 0; r < R; r++) dk[r] += __shfl_xor_sync(FULL, dk[r], o2);
        float dq[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const float d = (v[r] - decay * dk[r]) * beta;
            float e0 = 0.f, e1 = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                m[r][i] = m[r][i] * decay + d * k[i];
                m[r][i + 1] = m[r][i + 1] * decay + d * k[i + 1];
                e0 += m[r][i] * q[i];
                e1 += m[r][i + 1] * q[i + 1];
            }
            dq[r] = e0 + e1;
        }
#pragma unroll
        for (int o2 = 4; o2 > 0; o2 >>= 1)
#pragma unroll
            for (int r = 0; r < R; r++) dq[r] += __shfl_xor_sync(FULL, dq[r], o2);
        if ((lane & 7) < R) {
            float val = dq[0];
#pragma unroll
            for (int r = 1; r < R; r++) if ((lane & 7) == r) val = dq[r];
            o[(long long)t * nvh * ds + (long long)hv * ds + j0 + (lane & 7)] = val;
        }
        if (snap && t < T - 1)
#pragma unroll
            for (int r = 0; r < R; r++) {
                float4* sp4 = (float4*)(snap + (((long long)t * nvh + hv) * ds + j0 + r) * ds + i0);
#pragma unroll
                for (int u = 0; u < 4; u++) sp4[u] = make_float4(m[r][4 * u], m[r][4 * u + 1], m[r][4 * u + 2], m[r][4 * u + 3]);
            }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int u = 0; u < 4; u++)
            ((float4*)(M + ((long long)hv * ds + j0 + r) * ds + i0))[u] = make_float4(m[r][4 * u], m[r][4 * u + 1], m[r][4 * u + 2], m[r][4 * u + 3]);
}
extern "C" __global__ void __launch_bounds__(256) gdn_scan1(const float* c, int ch, const float* ba, long long bas, float* M, float* o, int nkh, int nvh, int ds, int T, float* snap) { gdn_scan_body<1>(c, ch, ba, bas, M, o, nkh, nvh, ds, T, snap); }
extern "C" __global__ void __launch_bounds__(256) gdn_scan2(const float* c, int ch, const float* ba, long long bas, float* M, float* o, int nkh, int nvh, int ds, int T, float* snap) { gdn_scan_body<2>(c, ch, ba, bas, M, o, nkh, nvh, ds, T, snap); }
extern "C" __global__ void __launch_bounds__(256) gdn_scan4(const float* c, int ch, const float* ba, long long bas, float* M, float* o, int nkh, int nvh, int ds, int T, float* snap) { gdn_scan_body<4>(c, ch, ba, bas, M, o, nkh, nvh, ds, T, snap); }

// gdn_scan_s: as gdn_scan2 (2 rows per 8-lane group, 64 rows per block, ds = 128), with the block's inputs for 16
// tokens at a time staged in shared memory by cp.async a chunk ahead (DRAM latency off the token loop).
__device__ __forceinline__ void cpa16(void* d, const void* s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s));
}
__device__ __forceinline__ void cpa4(void* d, const void* s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s));
}
extern "C" __global__ void __launch_bounds__(256) gdn_scan_s(const float* c, int ch, const float* ba, long long bas,
                                                             float* M, float* o, int nkh, int nvh, int T) {
    constexpr int R = 2, DS = 128, TT = 16, BR = 32 * R;
    __shared__ __align__(16) float skq[2][TT][2 * DS];
    __shared__ __align__(16) float sv[2][TT][BR];
    __shared__ float sg[2][TT][2];
    const int bph = DS / BR;
    const int hv = blockIdx.x / bph, hk = hv % nkh;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int jb = (blockIdx.x % bph) * BR;
    const int jl = (wp * 4 + (lane >> 3)) * R;
    const int j0 = jb + jl;
    const int i0 = (lane & 7) * 16;
    float m[R][16];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float4 v4 = ((const float4*)(M + ((long long)hv * DS + j0 + r) * DS + i0))[u];
            m[r][4 * u] = v4.x; m[r][4 * u + 1] = v4.y; m[r][4 * u + 2] = v4.z; m[r][4 * u + 3] = v4.w;
        }
    const long long ko = (long long)nkh * DS + hk * DS, qo = (long long)hk * DS, vo = 2LL * nkh * DS + (long long)hv * DS + jb;
    auto stage = [&](int c0, int b) {
        for (int idx = tid; idx < TT * 64; idx += 256) {
            const int tt = idx >> 6, f = idx & 63, t = c0 + tt;
            if (t < T) {
                const float* ct = c + (long long)t * ch;
                cpa16(&skq[b][tt][f * 4], ct + (f < 32 ? ko + f * 4 : qo + (f - 32) * 4));
            }
        }
        for (int idx = tid; idx < TT * BR / 4; idx += 256) {
            const int tt = idx / (BR / 4), f = idx % (BR / 4), t = c0 + tt;
            if (t < T) cpa16(&sv[b][tt][f * 4], c + (long long)t * ch + vo + f * 4);
        }
        if (tid < TT * 2) {
            const int tt = tid >> 1, g = tid & 1, t = c0 + tt;
            if (t < T) cpa4(&sg[b][tt][g], ba + (long long)t * bas + g * nvh + hv);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    stage(0, 0);
    int b = 0;
    for (int c0 = 0; c0 < T; c0 += TT, b ^= 1) {
        stage(c0 + TT, b ^ 1);  // empty when past the end (still a group, so the wait count holds)
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const int n = min(TT, T - c0);
        for (int tt = 0; tt < n; tt++) {
            const float4* kp = (const float4*)&skq[b][tt][i0];
            const float4* qp = (const float4*)&skq[b][tt][DS + i0];
            float k[16], q[16];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float4 a = kp[u], e = qp[u];
                k[4 * u] = a.x; k[4 * u + 1] = a.y; k[4 * u + 2] = a.z; k[4 * u + 3] = a.w;
                q[4 * u] = e.x; q[4 * u + 1] = e.y; q[4 * u + 2] = e.z; q[4 * u + 3] = e.w;
            }
            const float beta = sg[b][tt][0], decay = sg[b][tt][1];
            float dk[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float d0 = 0.f, d1 = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i += 2) { d0 += m[r][i] * k[i]; d1 += m[r][i + 1] * k[i + 1]; }
                dk[r] = d0 + d1;
            }
#pragma unroll
            for (int o2 = 4; o2 > 0; o2 >>= 1)
#pragma unroll
                for (int r = 0; r < R; r++) dk[r] += __shfl_xor_sync(FULL, dk[r], o2);
            float dq[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float d = (sv[b][tt][jl + r] - decay * dk[r]) * beta;
                float e0 = 0.f, e1 = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i += 2) {
                    m[r][i] = m[r][i] * decay + d * k[i];
                    m[r][i + 1] = m[r][i + 1] * decay + d * k[i + 1];
                    e0 += m[r][i] * q[i];
                    e1 += m[r][i + 1] * q[i + 1];
                }
                dq[r] = e0 + e1;
            }
#pragma unroll
            for (int o2 = 4; o2 > 0; o2 >>= 1)
#pragma unroll
                for (int r = 0; r < R; r++) dq[r] += __shfl_xor_sync(FULL, dq[r], o2);
            if ((lane & 7) < R) o[(long long)(c0 + tt) * nvh * DS + (long long)hv * DS + j0 + (lane & 7)] = (lane & 1) ? dq[1] : dq[0];
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int u = 0; u < 4; u++)
            ((float4*)(M + ((long long)hv * DS + j0 + r) * DS + i0))[u] = make_float4(m[r][4 * u], m[r][4 * u + 1], m[r][4 * u + 2], m[r][4 * u + 3]);
}

// ---- tensor-core prefill attention (8 q heads per kv head, hd 256): block per (token, kv head), tiles of 32 keys.
// S^T = K Q^T (keys x heads, mma M = keys, N = the 8 heads; the 4 quarters of hd on 4 warp pairs, summed in shared
// memory), online softmax with a warp per head and a lane per key, then O^T += V^T P^T (M = hd: 2 m-tiles per warp).
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__(256) attn_tc(const float* q, const float* gate, const int8_t* kc,
                                                          const int8_t* vc, const __half* ksc, const __half* vsc,
                                                          const int* keep, int kmax, const int* nkeep, const int* ps,
                                                          int nh, int nkv, int hd, float scale, float* out) {
    const int slot0 = ps[1];
    const int t = blockIdx.x, kvh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int rank = slot0 + t;
    const int nk = nkeep[t] < 0 ? rank + 1 : nkeep[t];
    const int* kt = nkeep[t] < 0 ? 0 : keep + (long long)t * kmax;
    __shared__ __align__(16) __half Ks[32][264];
    __shared__ __align__(16) __half Vs[32][264];
    __shared__ __align__(16) __half Qs[8][264];
    __shared__ __align__(16) __half Ps[8][40];
    __shared__ float Sp[4][8][33];
    __shared__ float cs[8], ls[8];
    for (int idx = tid; idx < 8 * 256; idx += 256) {
        const int h = idx >> 8, i = idx & 255;
        Qs[h][i] = __float2half(q[((long long)t * nh + kvh * 8 + h) * 256 + i]);
    }
    float mr = -INFINITY, lr = 0.f;
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][e] = 0.f;
    for (int j0 = 0; j0 < nk; j0 += 32) {
        const int n = min(32, nk - j0);
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int j = idx >> 5, part = idx & 31;
            uint4 ko = make_uint4(0, 0, 0, 0), vo = make_uint4(0, 0, 0, 0);
            if (j < n) {
                const int e = kt ? kt[j0 + j] : j0 + j;
                const long long eo = (long long)e * nkv + kvh;
                const int2 kq = *(const int2*)(kc + eo * 256 + part * 8);
                const int2 vq = *(const int2*)(vc + eo * 256 + part * 8);
                const float kd = __half2float(ksc[eo * 8 + part / 4]);
                const float vd = __half2float(vsc[eo * 8 + part / 4]);
                const int8_t* kb = (const int8_t*)&kq;
                const int8_t* vb = (const int8_t*)&vq;
                __half2 kh[4], vh[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    kh[u] = __floats2half2_rn((float)kb[2 * u] * kd, (float)kb[2 * u + 1] * kd);
                    vh[u] = __floats2half2_rn((float)vb[2 * u] * vd, (float)vb[2 * u + 1] * vd);
                }
                ko = *(uint4*)kh;
                vo = *(uint4*)vh;
            }
            *(uint4*)&Ks[j][part * 8] = ko;
            *(uint4*)&Vs[j][part * 8] = vo;
        }
        __syncthreads();
        {
            const int mt = wp & 1, kq = wp >> 1;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int kb = kq * 64 + ks * 16;
                uint32_t a[4], b[2];
                ldsm4(a, &Ks[mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][kb + (lane >> 4) * 8]);
                ldsm2(b, &Qs[lane & 7][kb + ((lane >> 3) & 1) * 8]);
                mma16816h(c, a, b[0], b[1]);
            }
            Sp[kq][2 * tq][mt * 16 + gq] = c[0];
            Sp[kq][2 * tq + 1][mt * 16 + gq] = c[1];
            Sp[kq][2 * tq][mt * 16 + gq + 8] = c[2];
            Sp[kq][2 * tq + 1][mt * 16 + gq + 8] = c[3];
        }
        __syncthreads();
        {
            float s = (Sp[0][wp][lane] + Sp[1][wp][lane]) + (Sp[2][wp][lane] + Sp[3][wp][lane]);
            s = lane < n ? s * scale : -INFINITY;
            const float mn = fmaxf(mr, warp_max(s));
            const float p = lane < n ? expf(s - mn) : 0.f;
            const float cr = expf(mr - mn);
            lr = lr * cr + warp_sum(p);
            mr = mn;
            Ps[wp][lane] = __float2half(p);
            if (lane == 0) cs[wp] = cr;
        }
        __syncthreads();
        {
            const float c0 = cs[2 * tq], c1 = cs[2 * tq + 1];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                acc[mi][0] *= c0; acc[mi][1] *= c1; acc[mi][2] *= c0; acc[mi][3] *= c1;
            }
            uint32_t b[4];
            ldsm4(b, &Ps[lane & 7][(lane >> 3) * 8]);
#pragma unroll
            for (int ks = 0; ks < 2; ks++)
#pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    uint32_t a[4];
                    ldsm4t(a, &Vs[ks * 16 + (lane & 7) + (lane >> 4) * 8][(2 * wp + mi) * 16 + ((lane >> 3) & 1) * 8]);
                    mma16816h(acc[mi], a, b[2 * ks], b[2 * ks + 1]);
                }
        }
        __syncthreads();
    }
    if (lane == 0) ls[wp] = lr;
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int d = (2 * wp + mi) * 16 + gq + (e >> 1) * 8;
            const int hh = 2 * tq + (e & 1);
            const long long oi = ((long long)t * nh + kvh * 8 + hh) * 256 + d;
            out[oi] = acc[mi][e] / ls[hh] * sigm(gate[oi]);
        }
}

// out[rows[j]][i] += src[j][i] for the nu rows the CPU experts produced (compact), grid (n/256, nu)
extern "C" __global__ void add_rows(float* out, const float* src, const int* rows, int n) {
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(long long)rows[j] * n + i] += src[(long long)j * n + i];
}
