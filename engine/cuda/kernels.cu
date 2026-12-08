// Inkcpp CUDA kernels for Inkling 2 Mini. Activations are f32 [T][n] row-major; weights stay in their GGUF formats.
// Every pointer parameter is a raw device address (the Rust side passes u64).
#include <cuda_fp16.h>
#include <stdint.h>

#define FULL 0xffffffffu

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}
// block-wide sum for blockDim.x multiple of 32 (<= 1024)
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
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.f;
    int e = (x >> 3) & 15, m = x & 7;
    float raw = e == 0 ? m * 0.001953125f : (1.f + m * 0.125f) * exp2f((float)(e - 7));
    return raw * 0.5f;
}

// ---------------------------------------------------------------------------------------------------------------
// matrix x vector. One warp per (row, token[, expert slot]). Optional expert indirection:
//   ids == 0: plain matrix, y[t][r];  ids != 0: y[(t*n_used + s)][r] with expert ids[t*n_used + s]
//   x for (t, s) at x + t*xs_t + s*xs_s; scales (per expert) multiply the result when given.
// fmt: 0 f32, 1 bf16, 2 q8_0, 3 nvfp4
template <int FMT>
__device__ float row_dot(const uint8_t* row, const float* x, int cols, int lane, const float* fp4) {
    float acc = 0.f;
    if (FMT == 0) {
        const float4* r = (const float4*)row;
        const float4* xv = (const float4*)x;
        for (int i = lane; i < cols / 4; i += 32) {
            float4 a = r[i], b = xv[i];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else if (FMT == 1) {
        const uint32_t* r = (const uint32_t*)row;
        for (int i = lane; i < cols / 2; i += 32) {
            uint32_t p = r[i];
            acc += __uint_as_float(p << 16) * x[2 * i] + __uint_as_float(p & 0xffff0000u) * x[2 * i + 1];
        }
    } else if (FMT == 2) {
        // half-blocks of 16 values as work units
        int nu = cols / 16;
        for (int u = lane; u < nu; u += 32) {
            const uint8_t* blk = row + (u >> 1) * 34;
            float d = h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const int8_t* q = (const int8_t*)(blk + 2 + (u & 1) * 16);
            const float* xb = x + u * 16;
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 16; k++) s += q[k] * xb[k];
            acc += d * s;
        }
    } else {
        // NVFP4 sub-blocks of 16 values: 1 scale byte + 8 nibble bytes
        int nu = cols / 16;
        for (int u = lane; u < nu; u += 32) {
            const uint8_t* blk = row + (u >> 2) * 36;
            int s4 = u & 3;
            float d = ue4m3(blk[s4]);
            const uint8_t* q = blk + 4 + s4 * 8;
            const float* xb = x + u * 16;
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                uint8_t b = q[j];
                s += fp4[b & 15] * xb[j] + fp4[b >> 4] * xb[j + 8];
            }
            acc += d * s;
        }
    }
    return warp_sum(acc);
}

template <int FMT>
__device__ void mv_impl(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* ids, int n_used,
                        const float* x, long long xs_t, long long xs_s, float* y, int rows, int cols, const float* scales) {
    __shared__ float fp4[16];
    if (threadIdx.x < 16 && threadIdx.y == 0) {
        const float t[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        fp4[threadIdx.x] = t[threadIdx.x];
    }
    __syncthreads();
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int ts = blockIdx.y;  // t*n_used + s
    int t = ts / n_used, s = ts % n_used;
    int e = ids ? ids[ts] : 0;
    const uint8_t* row = W + e * expert_bytes + r * row_bytes;
    float v = row_dot<FMT>(row, x + t * xs_t + s * xs_s, cols, threadIdx.x, fp4);
    if (threadIdx.x == 0) y[(long long)ts * rows + r] = scales ? v * scales[e] : v;
}

#define MV(NAME, FMT)                                                                                              \
    extern "C" __global__ void NAME(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* ids,  \
                                    int n_used, const float* x, long long xs_t, long long xs_s, float* y, int rows, \
                                    int cols, const float* scales) {                                               \
        mv_impl<FMT>(W, row_bytes, expert_bytes, ids, n_used, x, xs_t, xs_s, y, rows, cols, scales);               \
    }
MV(mv_f32, 0)
MV(mv_bf16, 1)
MV(mv_q8_0, 2)
MV(mv_nvfp4, 3)

// ---------------------------------------------------------------------------------------------------------------
// int8 path: activations quantized per 32 values (scale amax/127), then dp4a against Q8_0 / NVFP4 rows.
extern "C" __global__ void quant_q8(const float* x, int8_t* q, float* d, long long nblocks) {
    long long b = (long long)blockIdx.x * blockDim.y + threadIdx.y;  // one warp per 32-value block
    if (b >= nblocks) return;
    float v = x[b * 32 + threadIdx.x];
    float amax = warp_max(fabsf(v));
    float dd = amax / 127.f;
    q[b * 32 + threadIdx.x] = (int8_t)(dd != 0.f ? rintf(v / dd) : 0.f);
    if (threadIdx.x == 0) d[b] = dd;
}

// 4 E2M1 nibbles (one per byte, 0..15) -> 4 int8 of the doubled E2M1 table
__device__ __forceinline__ int dec4(uint32_t x) {
    uint32_t idx = x & 0x07070707u;
    uint32_t t = idx | (idx >> 4);
    uint32_t sel = (t & 0xFFu) | ((t >> 8) & 0xFF00u);
    uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    uint32_t m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return (int)((mag & ~m) | (__vneg4(mag) & m));
}

template <int FMT>
__device__ __forceinline__ float row_dot_i8(const uint8_t* row, const int8_t* xq, const float* xd, int cols, int lane) {
    float acc = 0.f;
    int nb = cols / 32;  // one 32-value activation block per unit
    for (int u = lane; u < nb; u += 32) {
        const int4* ap = (const int4*)(xq + u * 32);
        int4 a0 = ap[0], a1 = ap[1];
        if (FMT == 2) {
            const uint8_t* blk = row + u * 34;
            const uint16_t* w16 = (const uint16_t*)blk;
            float dw = h2f(w16[0]);
            int s = 0;
            int w[8];
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = (int)(w16[1 + 2 * i] | ((uint32_t)w16[2 + 2 * i] << 16));
            s = __dp4a(w[0], a0.x, s); s = __dp4a(w[1], a0.y, s); s = __dp4a(w[2], a0.z, s); s = __dp4a(w[3], a0.w, s);
            s = __dp4a(w[4], a1.x, s); s = __dp4a(w[5], a1.y, s); s = __dp4a(w[6], a1.z, s); s = __dp4a(w[7], a1.w, s);
            acc += dw * xd[u] * (float)s;
        } else {
            // half of a 64-value NVFP4 block: sub-blocks A, B of 16 (scale byte + 8 nibble bytes each)
            const uint8_t* blk = row + (u >> 1) * 36;
            int h = u & 1;
            const uint32_t* nb4 = (const uint32_t*)(blk + 4 + 16 * h);
            uint32_t n0 = nb4[0], n1 = nb4[1], n2 = nb4[2], n3 = nb4[3];
            int sa = 0, sb = 0;
            sa = __dp4a(dec4(n0 & 0x0F0F0F0Fu), a0.x, sa);
            sa = __dp4a(dec4(n1 & 0x0F0F0F0Fu), a0.y, sa);
            sa = __dp4a(dec4((n0 >> 4) & 0x0F0F0F0Fu), a0.z, sa);
            sa = __dp4a(dec4((n1 >> 4) & 0x0F0F0F0Fu), a0.w, sa);
            sb = __dp4a(dec4(n2 & 0x0F0F0F0Fu), a1.x, sb);
            sb = __dp4a(dec4(n3 & 0x0F0F0F0Fu), a1.y, sb);
            sb = __dp4a(dec4((n2 >> 4) & 0x0F0F0F0Fu), a1.z, sb);
            sb = __dp4a(dec4((n3 >> 4) & 0x0F0F0F0Fu), a1.w, sb);
            acc += xd[u] * (ue4m3(blk[2 * h]) * (float)sa + ue4m3(blk[2 * h + 1]) * (float)sb);
        }
    }
    return warp_sum(acc);
}

// like mv_*, with the activation pre-quantized: x(t, s) at xq + t*xs_t + s*xs_s (values), scales at /32
template <int FMT>
__device__ void mvq_impl(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* ids, int n_used,
                         const int8_t* xq, const float* xd, long long xs_t, long long xs_s, float* y, int rows, int cols,
                         const float* scales) {
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int ts = blockIdx.y;
    int t = ts / n_used, s = ts % n_used;
    int e = ids ? ids[ts] : 0;
    const uint8_t* row = W + e * expert_bytes + r * row_bytes;
    long long xo = t * xs_t + s * xs_s;
    float v = row_dot_i8<FMT>(row, xq + xo, xd + xo / 32, cols, threadIdx.x);
    if (threadIdx.x == 0) y[(long long)ts * rows + r] = scales ? v * scales[e] : v;
}
#define MVQ(NAME, FMT)                                                                                              \
    extern "C" __global__ void NAME(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* ids,  \
                                    int n_used, const int8_t* xq, const float* xd, long long xs_t, long long xs_s,  \
                                    float* y, int rows, int cols, const float* scales) {                           \
        mvq_impl<FMT>(W, row_bytes, expert_bytes, ids, n_used, xq, xd, xs_t, xs_s, y, rows, cols, scales);         \
    }
MVQ(mvq_q8_0, 2)
MVQ(mvq_nvfp4, 3)

// ---------------------------------------------------------------------------------------------------------------
// y = x / rms(x) [* w], one block per row of n
extern "C" __global__ void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
    const float* xr = x + (long long)blockIdx.x * n;
    float* yr = y + (long long)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    float f = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * f * (w ? w[i] : 1.f);
}

extern "C" __global__ void add(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
extern "C" __global__ void mul_sigmoid(float* a, const float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= sigm(g[i]);
}
extern "C" __global__ void softcap(float* a, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = cap * tanhf(a[i] / cap);
}

// rows of n values: times per-channel scale (repeating every scale_len), L2-clipped to thr, times tau[token]
// (rows_per_token rows per token) when tau is given. One warp per row.
extern "C" __global__ void clip_rows(float* x, const float* scale, int scale_len, int n, int rows, float thr,
                                     const float* tau, int rows_per_token) {
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    float* xr = x + (long long)r * n;
    int off = (int)(((long long)r * n) % (scale_len ? scale_len : 1));
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 32) {
        float v = xr[i] * (scale ? scale[off + i] : 1.f);
        xr[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    float f = thr / fmaxf(sqrtf(ss), thr);
    if (tau) f *= tau[r / rows_per_token];
    for (int i = threadIdx.x; i < n; i += 32) xr[i] *= f;
}

// causal short conv (4 taps) with residual and the per-sequence history hist [3][C] (oldest first), advanced in place.
// dyn [T][heads*4] (lag 0 = current) adds input-dependent taps per head. One thread per channel.
extern "C" __global__ void conv(const float* x, const float* w, const float* dyn, int heads, float* hist, float* y,
                                int C, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float p0 = hist[c], p1 = hist[C + c], p2 = hist[2 * C + c];  // x[t-3], x[t-2], x[t-1]
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    int hh = dyn ? c / (C / heads) : 0;
    float norm = rsqrtf((dyn ? 8.f : 4.f) + 1.f);
    for (int t = 0; t < T; t++) {
        float cur = x[(long long)t * C + c];
        float o = w0 * p0 + w1 * p1 + w2 * p2 + w3 * cur;
        if (dyn) {
            const float* d = dyn + (long long)t * heads * 4 + hh * 4;
            o += cur * d[0] + p2 * d[1] + p1 * d[2] + p0 * d[3];
        }
        y[(long long)t * C + c] = (cur + o) * norm;
        p0 = p1; p1 = p2; p2 = cur;
    }
    hist[c] = p0; hist[C + c] = p1; hist[2 * C + c] = p2;
}

// K/V rows of T tokens into a half-precision cache ring of `cap` positions, starting at absolute position pos0
extern "C" __global__ void kv_store(const float* k, const float* v, __half* kc, __half* vc, int kvd, int T,
                                    const int* pos0p, int cap) {
    int pos0 = *pos0p;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * kvd) return;
    int t = (int)(i / kvd), c = (int)(i % kvd);
    long long dst = (long long)((pos0 + t) % cap) * kvd + c;
    kc[dst] = __float2half(k[i]);
    vc[dst] = __float2half(v[i]);
}

// Attention with relative-position bias and per-query sink. One block (4 warps) per (token, head).
// score(j) = scale * q.k_j + bias(dist) - sink, bias(d) = rel_bias[d] . r  (0 past extent); a zero logit for the sink.
// Keys are positions max(0, pi-window+1) .. pi, read from the ring of `cap` positions.
extern "C" __global__ void attention(const float* q, const __half* kc, const __half* vc, int cap, const float* r,
                                     const float* sinks, const float* rel_bias, int extent, int rel_len, float* out,
                                     const int* pos0p, int H, int G, int window, float scale) {
    int pos0 = *pos0p;
    extern __shared__ float table[];  // [extent]
    __shared__ float wm[4], wl[4], wacc[4][128];
    int t = blockIdx.x / H, h = blockIdx.x % H;
    int g = h / (H / G);
    int pi = pos0 + t;
    const float* rr = r + ((long long)t * H + h) * rel_len;
    float sink = sinks[(long long)t * H + h];
    for (int d = threadIdx.x; d < extent; d += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < rel_len; k++) s += rel_bias[d * rel_len + k] * rr[k];
        table[d] = s;
    }
    __syncthreads();
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float* qh = q + ((long long)t * H + h) * 128;
    float q0 = qh[lane * 4], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];
    int lo = window > 0 ? max(0, pi - window + 1) : 0;
    float m = -INFINITY, l = 0.f, a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int kvd = G * 128;
    for (int j = lo + w; j <= pi; j += 4) {
        long long base = (long long)(j % cap) * kvd + g * 128 + lane * 4;
        const __half2* kp = (const __half2*)(kc + base);
        float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
        float s = warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y) * scale;
        int d = pi - j;
        s += (d < extent ? table[d] : 0.f) - sink;
        float mn = fmaxf(m, s);
        float c = __expf(m - mn), p = __expf(s - mn);
        const __half2* vp = (const __half2*)(vc + base);
        float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
        l = l * c + p;
        a0 = a0 * c + p * v01.x; a1 = a1 * c + p * v01.y; a2 = a2 * c + p * v23.x; a3 = a3 * c + p * v23.y;
        m = mn;
    }
    if (lane == 0) { wm[w] = m; wl[w] = l; }
    wacc[w][lane * 4] = a0; wacc[w][lane * 4 + 1] = a1; wacc[w][lane * 4 + 2] = a2; wacc[w][lane * 4 + 3] = a3;
    __syncthreads();
    if (w == 0) {
        float M = 0.f;  // the sink's zero logit
        for (int i = 0; i < 4; i++) M = fmaxf(M, wm[i]);
        float L = __expf(-M);
        float o[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            if (wm[i] == -INFINITY) continue;
            float c = __expf(wm[i] - M);
            L += wl[i] * c;
            for (int k = 0; k < 4; k++) o[k] += wacc[i][lane * 4 + k] * c;
        }
        float* oh = out + ((long long)t * H + h) * 128 + lane * 4;
        for (int k = 0; k < 4; k++) oh[k] = o[k] / L;
    }
}

// Depth mixing: for token t and query qi: softmax_s(norm(state_s) . query / sqrt(n)) . norm(state_s).
// states: up to 8 [T][n] buffers; out [Q][T][n]. One block per (token, query).
struct Ptrs8 { const float* p[8]; };
extern "C" __global__ void mix(Ptrs8 st, int S, const float* query, int Q, float* out, int n, int T) {
    __shared__ float f[8], sc[8];
    int t = blockIdx.x / Q, qi = blockIdx.x % Q;
    const float* qv = query + (long long)qi * n;
    for (int s = 0; s < S; s++) {
        const float* x = st.p[s] + (long long)t * n;
        float ss = 0.f, dq = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) { ss += x[i] * x[i]; dq += x[i] * qv[i]; }
        ss = block_sum(ss);
        dq = block_sum(dq);
        if (threadIdx.x == 0) { f[s] = rsqrtf(ss / n + 1e-6f); sc[s] = dq * f[s] * rsqrtf((float)n); }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY, z = 0.f;
        for (int s = 0; s < S; s++) m = fmaxf(m, sc[s]);
        for (int s = 0; s < S; s++) { sc[s] = __expf(sc[s] - m); z += sc[s]; }
        for (int s = 0; s < S; s++) sc[s] = sc[s] / z * f[s];
    }
    __syncthreads();
    float* o = out + ((long long)qi * T + t) * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = 0.f;
        for (int s = 0; s < S; s++) v += sc[s] * st.p[s][(long long)t * n + i];
        o[i] = v;
    }
}

// [norm(cur); norm(msg)] per token -> [T][2n]
extern "C" __global__ void concat_norm2(const float* cur, const float* msg, float* out, int n) {
    int t = blockIdx.x;
    const float* srcs[2] = {cur + (long long)t * n, msg + (long long)t * n};
    for (int k = 0; k < 2; k++) {
        const float* x = srcs[k];
        float ss = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss);
        float f = rsqrtf(ss / n + 1e-6f);
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[(long long)t * 2 * n + k * n + i] = x[i] * f;
    }
}
extern "C" __global__ void control_combine(const float* cur, const float* msg, const float* gain, const float* forget,
                                           float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = cur[i] - tanhf(forget[i]) * cur[i] + tanhf(gain[i]) * msg[i];
}

// sigmoid router: top-k of sigmoid(logit)+bias, weights = sigmoid / sum * wscale. One block (E threads) per token.
extern "C" __global__ void topk(const float* logits, const float* bias, int* ids, float* wts, int E, int K,
                                float wscale) {
    __shared__ float p[256], sel[256];
    int t = blockIdx.x;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        p[e] = sigm(logits[(long long)t * E + e]);
        sel[e] = p[e] + (bias ? bias[e] : 0.f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
        int chosen[16];
        for (int k = 0; k < K; k++) {
            int best = 0;
            float bv = -INFINITY;
            for (int e = 0; e < E; e++) if (sel[e] > bv) { bv = sel[e]; best = e; }
            sel[best] = -INFINITY;
            chosen[k] = best;
            sum += p[best];
        }
        sum += 1e-20f;
        for (int k = 0; k < K; k++) { ids[t * K + k] = chosen[k]; wts[t * K + k] = p[chosen[k]] / sum * wscale; }
    }
}

// SiTU on [R][2ff] (gate | up) -> [R][ff]
extern "C" __global__ void situ(const float* h, float* act, int ff, int R, float beta, float lb) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)R * ff) return;
    long long row = i / ff;
    int j = (int)(i % ff);
    float g = h[row * 2 * ff + j], u = h[row * 2 * ff + ff + j];
    float a = beta * tanhf(g / beta) * sigm(g);
    if (lb > 0.f) u = lb * tanhf(u / lb);
    act[i] = a * u;
}

// out[t][c] = sum_k w[t][k] * y[t][k][c]
extern "C" __global__ void moe_combine(const float* y, const float* w, float* out, int n, int K, int T) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * n) return;
    int t = (int)(i / n), c = (int)(i % n);
    float s = 0.f;
    for (int k = 0; k < K; k++) s += w[t * K + k] * y[((long long)t * K + k) * n + c];
    out[i] = s;
}

// ---------------------------------------------------------------------------------------------------------------
// Batched MoE: group the (token, slot) pairs by expert, then one block per (expert, 4 rows): each warp decodes its
// weight row into registers once and reuses it for every pair routed to that expert.
// group: counts per expert -> offsets[E+1], order[P] = pair indices sorted by expert. One block, P <= 8192.
extern "C" __global__ void moe_group(const int* ids, int P, int E, int* offsets, int* order) {
    __shared__ int cnt[256], cur[256];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < E; e++) { offsets[e] = acc; cur[e] = acc; acc += cnt[e]; }
        offsets[E] = acc;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) order[atomicAdd(&cur[ids[p]], 1)] = p;
}

#define MAXU 3  // 32-value units per lane: cols <= 3072
template <int FMT>
__device__ void mvg_impl(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* offsets,
                         const int* order, int n_used, const int8_t* xq, const float* xd, long long xs_t, long long xs_s,
                         float* y, int rows, int cols, const float* scales) {
    int e = blockIdx.y;
    int p0 = offsets[e], p1 = offsets[e + 1];
    if (p0 == p1) return;
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int lane = threadIdx.x;
    const uint8_t* row = W + e * expert_bytes + r * row_bytes;
    int nb = cols / 32;
    int wq[MAXU][8];
    float ws[MAXU][2];
#pragma unroll
    for (int i = 0; i < MAXU; i++) {
        int u = lane + 32 * i;
        if (u >= nb) break;
        if (FMT == 2) {
            const uint16_t* w16 = (const uint16_t*)(row + u * 34);
            ws[i][0] = h2f(w16[0]);
#pragma unroll
            for (int j = 0; j < 8; j++) wq[i][j] = (int)(w16[1 + 2 * j] | ((uint32_t)w16[2 + 2 * j] << 16));
        } else {
            const uint8_t* blk = row + (u >> 1) * 36;
            int h = u & 1;
            const uint32_t* nb4 = (const uint32_t*)(blk + 4 + 16 * h);
            uint32_t n0 = nb4[0], n1 = nb4[1], n2 = nb4[2], n3 = nb4[3];
            wq[i][0] = dec4(n0 & 0x0F0F0F0Fu); wq[i][1] = dec4(n1 & 0x0F0F0F0Fu);
            wq[i][2] = dec4((n0 >> 4) & 0x0F0F0F0Fu); wq[i][3] = dec4((n1 >> 4) & 0x0F0F0F0Fu);
            wq[i][4] = dec4(n2 & 0x0F0F0F0Fu); wq[i][5] = dec4(n3 & 0x0F0F0F0Fu);
            wq[i][6] = dec4((n2 >> 4) & 0x0F0F0F0Fu); wq[i][7] = dec4((n3 >> 4) & 0x0F0F0F0Fu);
            ws[i][0] = ue4m3(blk[2 * h]); ws[i][1] = ue4m3(blk[2 * h + 1]);
        }
    }
    float sc = scales ? scales[e] : 1.f;
    for (int pi = p0; pi < p1; pi++) {
        int pair = order[pi];
        int t = pair / n_used, s = pair % n_used;
        long long xo = t * xs_t + s * xs_s;
        const int8_t* xp = xq + xo;
        const float* dp = xd + xo / 32;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < MAXU; i++) {
            int u = lane + 32 * i;
            if (u >= nb) break;
            const int4* ap = (const int4*)(xp + u * 32);
            int4 a0 = ap[0], a1 = ap[1];
            if (FMT == 2) {
                int s8 = 0;
                s8 = __dp4a(wq[i][0], a0.x, s8); s8 = __dp4a(wq[i][1], a0.y, s8); s8 = __dp4a(wq[i][2], a0.z, s8); s8 = __dp4a(wq[i][3], a0.w, s8);
                s8 = __dp4a(wq[i][4], a1.x, s8); s8 = __dp4a(wq[i][5], a1.y, s8); s8 = __dp4a(wq[i][6], a1.z, s8); s8 = __dp4a(wq[i][7], a1.w, s8);
                acc += ws[i][0] * dp[u] * (float)s8;
            } else {
                int sa = 0, sb = 0;
                sa = __dp4a(wq[i][0], a0.x, sa); sa = __dp4a(wq[i][1], a0.y, sa); sa = __dp4a(wq[i][2], a0.z, sa); sa = __dp4a(wq[i][3], a0.w, sa);
                sb = __dp4a(wq[i][4], a1.x, sb); sb = __dp4a(wq[i][5], a1.y, sb); sb = __dp4a(wq[i][6], a1.z, sb); sb = __dp4a(wq[i][7], a1.w, sb);
                acc += dp[u] * (ws[i][0] * (float)sa + ws[i][1] * (float)sb);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(long long)pair * rows + r] = acc * sc;
    }
}
#define MVG(NAME, FMT)                                                                                             \
    extern "C" __global__ void NAME(const uint8_t* W, long long row_bytes, long long expert_bytes, const int* offsets, \
                                    const int* order, int n_used, const int8_t* xq, const float* xd, long long xs_t,  \
                                    long long xs_s, float* y, int rows, int cols, const float* scales) {             \
        mvg_impl<FMT>(W, row_bytes, expert_bytes, offsets, order, n_used, xq, xd, xs_t, xs_s, y, rows, cols, scales); \
    }
MVG(mvg_q8_0, 2)
MVG(mvg_nvfp4, 3)

// Prefill attention: one block per (32 consecutive query tokens, head). K/V tiles of 32 keys are staged in shared
// memory once and reused by all 32 queries; lane = key for the scores, lane = 4 output dims for the values.
// Same math as `attention` (relative bias from r . rel_bias, sink subtracted, zero-logit sink, sliding window).
extern "C" __global__ void __launch_bounds__(256) attn_tile(const float* q, const __half* kc, const __half* vc, int cap,
        const float* r, const float* sinks, const float* rel_bias, int extent, int rel_len, float* out,
        const int* pos0p, int H, int G, int window, float scale, int T) {
    __shared__ float Qs[32][128];
    __shared__ float Rs[32][16];
    __shared__ float Ks[32][129];
    __shared__ __half Vs[32][128];
    int pos0 = *pos0p;
    int t0 = blockIdx.x * 32, h = blockIdx.y;
    int g = h / (H / G);
    int nq = min(32, T - t0);
    int kvd = G * 128;
    for (int i = threadIdx.x; i < 32 * 128; i += 256) {
        int qi = i / 128, d = i % 128;
        Qs[qi][d] = qi < nq ? q[((long long)(t0 + qi) * H + h) * 128 + d] : 0.f;
    }
    for (int i = threadIdx.x; i < 32 * 16; i += 256) {
        int qi = i / 16, k = i % 16;
        Rs[qi][k] = (qi < nq && k < rel_len) ? r[((long long)(t0 + qi) * H + h) * rel_len + k] : 0.f;
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float m[4], l[4], acc[4][4], sk[4];
    int pq[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int qi = w * 4 + i;
        m[i] = -INFINITY; l[i] = 0.f;
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        pq[i] = pos0 + t0 + qi;
        sk[i] = qi < nq ? sinks[(long long)(t0 + qi) * H + h] : 0.f;
    }
    int hi = pos0 + t0 + nq - 1;
    int lo = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;
    __syncthreads();
    for (int kb = lo; kb <= hi; kb += 32) {
        for (int i = threadIdx.x; i < 32 * 64; i += 256) {  // 32 keys x 64 half2
            int kk = i / 64, d2 = i % 64;
            int j = kb + kk;
            float2 kf = make_float2(0.f, 0.f);
            __half2 vh = __float2half2_rn(0.f);
            if (j <= hi) {
                long long base = (long long)(j % cap) * kvd + g * 128 + d2 * 2;
                kf = __half22float2(*(const __half2*)(kc + base));
                vh = *(const __half2*)(vc + base);
            }
            Ks[kk][d2 * 2] = kf.x; Ks[kk][d2 * 2 + 1] = kf.y;
            *(__half2*)&Vs[kk][d2 * 2] = vh;
        }
        __syncthreads();
        int j = kb + lane;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int qi = w * 4 + i;
            if (qi >= nq) break;
            int pi = pq[i];
            int qlo = window > 0 ? max(0, pi - window + 1) : 0;
            if (kb > pi || kb + 31 < qlo) continue;
            float s = -INFINITY;
            if (j <= pi && j >= qlo) {
                float d0 = 0.f, d1 = 0.f;
#pragma unroll 16
                for (int d = 0; d < 128; d += 2) { d0 += Qs[qi][d] * Ks[lane][d]; d1 += Qs[qi][d + 1] * Ks[lane][d + 1]; }
                s = (d0 + d1) * scale;
                int dist = pi - j;
                if (dist < extent) {
                    const float* rb = rel_bias + (long long)dist * rel_len;
                    float b = 0.f;
                    for (int k = 0; k < rel_len; k++) b += rb[k] * Rs[qi][k];
                    s += b;
                }
                s -= sk[i];
            }
            float tm = warp_max(s);
            if (tm == -INFINITY) continue;
            float mn = fmaxf(m[i], tm);
            float c = __expf(m[i] - mn);
            float p = s == -INFINITY ? 0.f : __expf(s - mn);
            l[i] = l[i] * c + warp_sum(p);
            float a0 = acc[i][0] * c, a1 = acc[i][1] * c, a2 = acc[i][2] * c, a3 = acc[i][3] * c;
#pragma unroll 8
            for (int jj = 0; jj < 32; jj++) {
                float pj = __shfl_sync(0xffffffffu, p, jj);
                float2 v01 = __half22float2(*(const __half2*)&Vs[jj][lane * 4]);
                float2 v23 = __half22float2(*(const __half2*)&Vs[jj][lane * 4 + 2]);
                a0 += pj * v01.x; a1 += pj * v01.y; a2 += pj * v23.x; a3 += pj * v23.y;
            }
            acc[i][0] = a0; acc[i][1] = a1; acc[i][2] = a2; acc[i][3] = a3;
            m[i] = mn;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int qi = w * 4 + i;
        if (qi >= nq) break;
        float M = fmaxf(m[i], 0.f);
        float c = m[i] == -INFINITY ? 0.f : __expf(m[i] - M);
        float L = l[i] * c + __expf(-M);
        float* oh = out + ((long long)(t0 + qi) * H + h) * 128 + lane * 4;
        oh[0] = acc[i][0] * c / L; oh[1] = acc[i][1] * c / L; oh[2] = acc[i][2] * c / L; oh[3] = acc[i][3] * c / L;
    }
}
