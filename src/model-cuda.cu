#include "model.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                             \
    do {                                                                                             \
        const cudaError_t err = (call);                                                              \
        if (err != cudaSuccess) {                                                                    \
            fprintf(stderr, "%s:%d: CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                 \
        }                                                                                            \
    } while (0)

float * device_alloc_cuda(size_t n) {
    float * ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(float)));
    return ptr;
}

void device_free_cuda(float * ptr) {
    CUDA_CHECK(cudaFree(ptr));
}

void device_copy_to_cuda(float * dst, const float * src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
}

void device_copy_from_cuda(float * dst, const float * src, size_t n) {
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
}

// device to device, queued on the default stream like the kernels
static void device_copy_async_cuda(float * dst, const float * src, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice));
}

static constexpr int warp_size  = 32;
static constexpr int block_size = 256;

// every thread of the block gets the sum (or max) of v over the block, blockDim.x must be a multiple of 32
static __device__ float block_reduce(float v, bool is_max) {
    __shared__ float partial[32];
    __shared__ float result;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        const float other = __shfl_down_sync(0xffffffff, v, offset);
        v = is_max ? fmaxf(v, other) : v + other;
    }
    if (lane == 0) {
        partial[warp] = v;
    }
    __syncthreads();

    if (warp == 0) {
        const int n_warps = blockDim.x / warp_size;
        v = lane < n_warps ? partial[lane] : (is_max ? -INFINITY : 0.0f);
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            const float other = __shfl_down_sync(0xffffffff, v, offset);
            v = is_max ? fmaxf(v, other) : v + other;
        }
        if (lane == 0) {
            result = v;
        }
    }
    __syncthreads();
    v = result;
    // partial and result are reused by the next call
    __syncthreads();
    return v;
}

// one block; o may alias x, each element is read and written by the same thread
static __global__ void rmsnorm_kernel(float * o, const float * x, const float * w, int n) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        ss += x[i] * x[i];
    }
    ss = block_reduce(ss, false);
    const float rms = 1.0f / sqrtf(ss / static_cast<float>(n) + 1e-5f);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        o[i] = x[i] * w[i] * rms;
    }
}

void rmsnorm_cuda(std::span<float> o, std::span<const float> x, std::span<const float> weights) {
    rmsnorm_kernel<<<1, block_size>>>(o.data(), x.data(), weights.data(), static_cast<int>(x.size()));
    CUDA_CHECK(cudaGetLastError());
}

// one thread per (even, odd) pair of q, and of row *pos_ptr of the key cache
static __global__ void rope_kernel(float * q, float * key, const int * pos_ptr, int head_dim, int q_dim, int kv_dim) {
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= q_dim) {
        return;
    }
    const int pos = *pos_ptr;
    float *   k   = key + static_cast<size_t>(pos) * kv_dim;
    const int   head_pos = i % head_dim;
    const float freq     = 1.0f / powf(10000.0f, head_pos / static_cast<float>(head_dim));
    const float theta    = pos * freq;
    const float fcr      = cosf(theta);
    const float fci      = sinf(theta);

    const float q0 = q[i];
    const float q1 = q[i + 1];
    q[i]     = q0 * fcr - q1 * fci;
    q[i + 1] = q0 * fci + q1 * fcr;
    // under GQA k is shorter than q, so past kv_dim only q is rotated
    if (i < kv_dim) {
        const float k0 = k[i];
        const float k1 = k[i + 1];
        k[i]     = k0 * fcr - k1 * fci;
        k[i + 1] = k0 * fci + k1 * fcr;
    }
}

void rope_cuda(std::span<float> q, std::span<float> key, const int * pos, int head_dim, int kv_dim) {
    const int q_dim    = static_cast<int>(q.size());
    const int n_blocks = (q_dim / 2 + block_size - 1) / block_size;
    rope_kernel<<<n_blocks, block_size>>>(q.data(), key.data(), pos, head_dim, q_dim, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void swiglu_kernel(float * gate, const float * up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float silu = gate[i] / (1.0f + expf(-gate[i]));
        gate[i] = silu * up[i];
    }
}

void swiglu_cuda(std::span<float> gate, std::span<const float> up) {
    const int n = static_cast<int>(gate.size());
    swiglu_kernel<<<(n + block_size - 1) / block_size, block_size>>>(gate.data(), up.data(), n);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void add_kernel(float * x, const float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i];
    }
}

void add_cuda(std::span<float> x, std::span<const float> y) {
    const int n = static_cast<int>(x.size());
    add_kernel<<<(n + block_size - 1) / block_size, block_size>>>(x.data(), y.data(), n);
    CUDA_CHECK(cudaGetLastError());
}

// one block per head: threads split the positions 0..*pos_ptr for the scores, then split head_dim for the weighted sum
static __global__ void attention_kernel(float * xb, float * att, const float * q, const float * key, const float * value, const int * pos_ptr, int head_dim, int kv_dim, int kv_mul, int seq_len) {
    const int pos = *pos_ptr;
    const int     h                 = blockIdx.x;
    const float * q_h               = q + h * head_dim;
    float *       att_h             = att + static_cast<size_t>(h) * seq_len;
    const int     kv_head_offset    = (h / kv_mul) * head_dim;
    const float   inv_sqrt_head_dim = 1.0f / sqrtf(static_cast<float>(head_dim));

    float score_max = -INFINITY;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        const float * k_t = key + static_cast<size_t>(t) * kv_dim + kv_head_offset;
        float score = 0.0f;
        for (int i = 0; i < head_dim; i++) {
            score += q_h[i] * k_t[i];
        }
        score *= inv_sqrt_head_dim;
        att_h[t]  = score;
        score_max = fmaxf(score_max, score);
    }
    score_max = block_reduce(score_max, true);

    float denom = 0.0f;
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        const float e = expf(att_h[t] - score_max);
        att_h[t] = e;
        denom += e;
    }
    // the barrier inside block_reduce also makes every att_h write visible to the loop below
    denom = block_reduce(denom, false);
    const float inv_denom = 1.0f / denom;

    // att_h holds unnormalized weights, so scale once per output instead of once per score
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float out = 0.0f;
        for (int t = 0; t <= pos; t++) {
            out += att_h[t] * value[static_cast<size_t>(t) * kv_dim + kv_head_offset + i];
        }
        xb[h * head_dim + i] = out * inv_denom;
    }
}

void attention_cuda(std::span<float> xb, std::span<float> att, std::span<const float> q, std::span<const float> key, std::span<const float> value, const int * pos, int n_heads, int n_kv_heads, int seq_len) {
    const int head_dim = static_cast<int>(q.size()) / n_heads;
    const int kv_dim   = n_kv_heads * head_dim;
    const int kv_mul   = n_heads / n_kv_heads;
    attention_kernel<<<n_heads, block_size>>>(xb.data(), att.data(), q.data(), key.data(), value.data(), pos, head_dim, kv_dim, kv_mul, seq_len);
    CUDA_CHECK(cudaGetLastError());
}

// dot product of one weight row with x by a whole warp, lanes read consecutive j so the loads coalesce;
// lane 0 gets the sum, shared by every matmul kernel so they all add in the same order
static __device__ float matmul_row(const float * w_row, const float * x, int n, int lane) {
    float sum = 0.0f;
    for (int j = lane; j < n; j += warp_size) {
        sum += w_row[j] * x[j];
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

// one warp per output row
static __global__ void matmul_kernel(float * o, const float * x, const float * w, int n, int d) {
    const int row  = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    // the whole warp leaves together, so the shuffles in matmul_row see all 32 lanes
    if (row >= d) {
        return;
    }

    const float sum = matmul_row(w + static_cast<size_t>(row) * n, x, n, lane);
    if (lane == 0) {
        o[row] = sum;
    }
}

// one warp per output row, the row's sum is added into o instead of overwriting it; o is not an input, so no other
// warp reads o[row] while it changes
static __global__ void matmul_add_kernel(float * o, const float * x, const float * w, int n, int d) {
    const int row  = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= d) {
        return;
    }

    const float sum = matmul_row(w + static_cast<size_t>(row) * n, x, n, lane);
    if (lane == 0) {
        o[row] += sum;
    }
}

// one warp per output row over q, then k, then v rows; a warp's row is in one matrix, so the choice is warp-uniform;
// k and v are written to row *pos_ptr of the caches
static __global__ void matmul_qkv_kernel(float * q, float * key, float * value, const float * x, const float * wq, const float * wk, const float * wv, const int * pos_ptr, int n, int q_dim, int kv_dim) {
    int          row    = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int    lane   = threadIdx.x % warp_size;
    const size_t offset = static_cast<size_t>(*pos_ptr) * kv_dim;
    float *      k      = key + offset;
    float *      v      = value + offset;

    float *       o = nullptr;
    const float * w = nullptr;
    if (row < q_dim) {
        o = q;
        w = wq;
    } else if (row < q_dim + kv_dim) {
        row -= q_dim;
        o = k;
        w = wk;
    } else if (row < q_dim + 2 * kv_dim) {
        row -= q_dim + kv_dim;
        o = v;
        w = wv;
    } else {
        return;
    }

    const float sum = matmul_row(w + static_cast<size_t>(row) * n, x, n, lane);
    if (lane == 0) {
        o[row] = sum;
    }
}

void matmul_cuda(std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d) {
    constexpr int rows_per_block = 8;
    const int n_blocks = (d + rows_per_block - 1) / rows_per_block;
    matmul_kernel<<<n_blocks, rows_per_block * warp_size>>>(o.data(), x.data(), w.data(), n, d);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_add_cuda(std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d) {
    constexpr int rows_per_block = 8;
    const int n_blocks = (d + rows_per_block - 1) / rows_per_block;
    matmul_add_kernel<<<n_blocks, rows_per_block * warp_size>>>(o.data(), x.data(), w.data(), n, d);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_qkv_cuda(std::span<float> q, std::span<float> key, std::span<float> value, std::span<const float> x, std::span<const float> wq, std::span<const float> wk, std::span<const float> wv, const int * pos, int n, int q_dim, int kv_dim) {
    constexpr int rows_per_block = 8;
    const int rows     = q_dim + 2 * kv_dim;
    const int n_blocks = (rows + rows_per_block - 1) / rows_per_block;
    matmul_qkv_kernel<<<n_blocks, rows_per_block * warp_size>>>(q.data(), key.data(), value.data(), x.data(), wq.data(), wk.data(), wv.data(), pos, n, q_dim, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

// NaN logits are read as -inf, so they are never picked and the sampled token always stays in [0, n)
static __device__ float read_logit(const float * logits, int j) {
    const float x = logits[j];
    return isnan(x) ? -INFINITY : x;
}

// a beats b on a larger value, or on an equal value at a lower index, like Sampler::sample_argmax
static __device__ bool argmax_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// every thread of the block gets the best (value, index) pair of the block
static __device__ void block_reduce_argmax(float & v, int & i) {
    __shared__ float partial_v[32];
    __shared__ int   partial_i[32];
    __shared__ float result_v;
    __shared__ int   result_i;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        const float other_v = __shfl_down_sync(0xffffffff, v, offset);
        const int   other_i = __shfl_down_sync(0xffffffff, i, offset);
        if (argmax_better(other_v, other_i, v, i)) {
            v = other_v;
            i = other_i;
        }
    }
    if (lane == 0) {
        partial_v[warp] = v;
        partial_i[warp] = i;
    }
    __syncthreads();

    if (warp == 0) {
        const int n_warps = blockDim.x / warp_size;
        v = lane < n_warps ? partial_v[lane] : -INFINITY;
        i = lane < n_warps ? partial_i[lane] : INT_MAX;
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            const float other_v = __shfl_down_sync(0xffffffff, v, offset);
            const int   other_i = __shfl_down_sync(0xffffffff, i, offset);
            if (argmax_better(other_v, other_i, v, i)) {
                v = other_v;
                i = other_i;
            }
        }
        if (lane == 0) {
            result_v = v;
            result_i = i;
        }
    }
    __syncthreads();
    v = result_v;
    i = result_i;
    // the shared arrays are reused by the next call
    __syncthreads();
}

// exclusive prefix sum of v over the block in thread order, total gets the block sum
static __device__ float block_scan_exclusive(float v, float & total) {
    __shared__ float warp_sums[32];
    __shared__ float block_total;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    float inclusive = v;
    for (int offset = 1; offset < warp_size; offset *= 2) {
        const float other = __shfl_up_sync(0xffffffff, inclusive, offset);
        if (lane >= offset) {
            inclusive += other;
        }
    }
    if (lane == warp_size - 1) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();

    if (warp == 0) {
        const int n_warps = blockDim.x / warp_size;
        float s = lane < n_warps ? warp_sums[lane] : 0.0f;
        for (int offset = 1; offset < warp_size; offset *= 2) {
            const float other = __shfl_up_sync(0xffffffff, s, offset);
            if (lane >= offset) {
                s += other;
            }
        }
        if (lane < n_warps) {
            warp_sums[lane] = s;
        }
        if (lane == n_warps - 1) {
            block_total = s;
        }
    }
    __syncthreads();
    // shifted inclusive sum rather than inclusive - v, so a zero v gives exactly the same start as the next thread
    float exclusive = __shfl_up_sync(0xffffffff, inclusive, 1);
    if (lane == 0) {
        exclusive = 0.0f;
    }
    const float before = (warp == 0 ? 0.0f : warp_sums[warp - 1]) + exclusive;
    total = block_total;
    // the shared arrays are reused by the next call
    __syncthreads();
    return before;
}

static constexpr int sample_block_size = 1024;

// only thread 0 of the last block calls it: writes the token, resets the blocks-done counter, and with pos_ptr
// writes into the ring slot after *pos_ptr and then advances *pos_ptr
static __device__ void sample_finish(int token, int * out, int * scratch, int * pos_ptr, int * ring) {
    if (pos_ptr != nullptr) {
        out = ring + (*pos_ptr + 1) % token_ring_size;
        *pos_ptr += 1;
    }
    *out       = token;
    scratch[1] = 0;
}

// each block reduces one chunk of the logits to a partial result, the last block to finish combines them:
// argmax for temperature 0, else softmax sampling, where each block's sum is rescaled to the global max; the token goes to *out;
// with pos_ptr, r is draws[*pos_ptr] and the token goes to the ring (see sample_finish)
static __global__ void sample_kernel(const float * logits, int n, float temperature, float r, const float * draws, int * pos_ptr, int * ring, float * partials, int * scratch, int * out) {
    const int  chunk  = (n + gridDim.x - 1) / gridDim.x;
    const int  begin  = min(static_cast<int>(blockIdx.x) * chunk, n);
    const int  end    = min(begin + chunk, n);
    const bool greedy = temperature == 0.0f;

    if (greedy) {
        float v = -INFINITY;
        int   i = INT_MAX;
        for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
            const float x = read_logit(logits, j);
            if (argmax_better(x, j, v, i)) {
                v = x;
                i = j;
            }
        }
        block_reduce_argmax(v, i);
        if (threadIdx.x == 0) {
            partials[2 * blockIdx.x] = v;
            scratch[2 + blockIdx.x]  = i;
        }
    } else {
        float m = -INFINITY;
        for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
            m = fmaxf(m, read_logit(logits, j) / temperature);
        }
        m = block_reduce(m, true);
        float s = 0.0f;
        // an empty or all -inf chunk has no mass, exp(-inf - -inf) would be NaN
        if (m != -INFINITY) {
            for (int j = begin + threadIdx.x; j < end; j += blockDim.x) {
                s += expf(read_logit(logits, j) / temperature - m);
            }
        }
        s = block_reduce(s, false);
        if (threadIdx.x == 0) {
            partials[2 * blockIdx.x]     = m;
            partials[2 * blockIdx.x + 1] = s;
        }
    }

    // the fence makes this block's partials visible to other blocks before the count goes up
    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = atomicAdd(&scratch[1], 1) == static_cast<int>(gridDim.x) - 1;
    }
    __syncthreads();
    if (!is_last) {
        return;
    }

    // written by other blocks, volatile reads skip a possibly stale L1
    const volatile float * part     = partials;
    const volatile int *   part_i   = scratch + 2;
    const int              n_blocks = gridDim.x;

    if (greedy) {
        float v = -INFINITY;
        int   i = INT_MAX;
        for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
            if (argmax_better(part[2 * b], part_i[b], v, i)) {
                v = part[2 * b];
                i = part_i[b];
            }
        }
        block_reduce_argmax(v, i);
        if (threadIdx.x == 0) {
            sample_finish(i, out, scratch, pos_ptr, ring);
        }
        return;
    }

    // pick the block whose share of the total holds r * total
    __shared__ float global_max;
    __shared__ float target;
    __shared__ float pick_base;
    __shared__ int   pick_block;
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int b = 0; b < n_blocks; b++) {
            mx = fmaxf(mx, part[2 * b]);
        }
        float total = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            total += part[2 * b + 1] > 0.0f ? part[2 * b + 1] * expf(part[2 * b] - mx) : 0.0f;
        }
        global_max = mx;
        target     = (pos_ptr != nullptr ? draws[*pos_ptr] : r) * total;
        // like the CPU, rounding can leave the target past the end, then the last index is picked
        pick_block = -1;
        float base = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const float w = part[2 * b + 1] > 0.0f ? part[2 * b + 1] * expf(part[2 * b] - mx) : 0.0f;
            if (target < base + w) {
                pick_block = b;
                break;
            }
            base += w;
        }
        pick_base = base;
    }
    __syncthreads();
    if (pick_block < 0) {
        if (threadIdx.x == 0) {
            sample_finish(n - 1, out, scratch, pos_ptr, ring);
        }
        return;
    }

    // walk the picked chunk: each thread sums a contiguous slice, a block scan gives each slice its start;
    // sums are relative to the chunk start, so they stay small and keep their precision
    __shared__ float starts[sample_block_size];
    __shared__ int   found;
    const int   chunk_begin  = min(pick_block * chunk, n);
    const int   chunk_end    = min(chunk_begin + chunk, n);
    const int   per_thread   = (chunk_end - chunk_begin + blockDim.x - 1) / blockDim.x;
    const int   slice_begin  = min(chunk_begin + static_cast<int>(threadIdx.x) * per_thread, chunk_end);
    const int   slice_end    = min(slice_begin + per_thread, chunk_end);
    const float target_local = target - pick_base;
    float slice_sum = 0.0f;
    for (int j = slice_begin; j < slice_end; j++) {
        slice_sum += expf(read_logit(logits, j) / temperature - global_max);
    }
    float chunk_sum;
    const float start = block_scan_exclusive(slice_sum, chunk_sum);

    // a range ends at the next thread's stored start, not at a recomputed one, so the ranges leave no gap
    starts[threadIdx.x] = start;
    if (threadIdx.x == 0) {
        found = INT_MAX;
    }
    __syncthreads();
    const float range_end = threadIdx.x + 1 < blockDim.x ? starts[threadIdx.x + 1] : INFINITY;
    if (target_local >= start && target_local < range_end) {
        // if rounding leaves the walk short of the target, the last token with mass in this slice is its neighbor
        int   pick = slice_end - 1;
        float cdf  = start;
        for (int j = slice_begin; j < slice_end; j++) {
            const float p = expf(read_logit(logits, j) / temperature - global_max);
            cdf += p;
            if (target_local < cdf) {
                pick = j;
                break;
            }
            if (p > 0.0f) {
                pick = j;
            }
        }
        // rounding can make two ranges overlap, the lowest pick wins instead of a race
        atomicMin(&found, pick);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sample_finish(found != INT_MAX ? found : chunk_end - 1, out, scratch, pos_ptr, ring);
    }
}

static void sample_launch(std::span<const float> logits, float temperature, float r, const float * draws, int * pos, int * ring, int n_blocks, std::span<float> partials, std::span<int> scratch, int * out) {
    assert(n_blocks >= 1 && n_blocks <= sample_blocks_max);
    assert(partials.size() >= 2 * static_cast<size_t>(n_blocks) && scratch.size() >= 2 + static_cast<size_t>(n_blocks));
    sample_kernel<<<n_blocks, sample_block_size>>>(logits.data(), static_cast<int>(logits.size()), temperature, r, draws, pos, ring, partials.data(), scratch.data(), out);
    CUDA_CHECK(cudaGetLastError());
}

void sample_cuda(std::span<const float> logits, float temperature, float r, int n_blocks, std::span<float> partials, std::span<int> scratch) {
    sample_launch(logits, temperature, r, nullptr, nullptr, nullptr, n_blocks, partials, scratch, scratch.data());
}

void sample_pos_cuda(std::span<const float> logits, float temperature, std::span<const float> draws, int * pos, int n_blocks, std::span<float> partials, std::span<int> scratch, std::span<int> ring) {
    assert(ring.size() == token_ring_size);
    sample_launch(logits, temperature, 0.0f, draws.data(), pos, ring.data(), n_blocks, partials, scratch, nullptr);
}

// block count for sample_kernel
static constexpr int sample_blocks = 8;

int sample_next_cuda(RunState & state, float temperature, float r) {
    trace_push("sample cuda");
    sample_cuda(state.logits_device, temperature, r, sample_blocks, state.sample_partials, state.sample_scratch);
    int token = 0;
    // blocking copy, so it also waits for the forward pass and the sampling kernel
    CUDA_CHECK(cudaMemcpy(&token, state.sample_scratch.data(), sizeof(int), cudaMemcpyDeviceToHost));
    trace_pop();
    return token;
}

// writes pos to state.pos_device, ordered before later work on the compute stream
static void pos_set_cuda(RunState & state, int pos) {
    // from pageable memory the source is staged before the call returns, so the local is safe to go out of scope
    CUDA_CHECK(cudaMemcpyAsync(state.pos_device.data(), &pos, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
}

// same steps as forward_cpu after the embedding, which the caller has queued into state.x; pos is read from state.pos_device
// on the GPU, so a captured graph replays at the current pos; the logits stay in state.logits_device
static void forward_layers_cuda(const Model & model, RunState & state) {
    const Config & config = model.config;
    const int dim      = config.dim;
    const int head_dim = dim / config.n_heads;
    const int kv_dim   = config.n_kv_heads * head_dim;
    const int * pos    = state.pos_device.data();

    for (const auto & block: model.blocks) {
        LayerCache & cache = state.kv_cache[static_cast<size_t>(block._layer_i)];
        rmsnorm_cuda(state.xb, state.x, block._rms_attention_weights);

        matmul_qkv_cuda(state.q, cache.key, cache.value, state.xb, block._wq, block._wk, block._wv, pos, dim, dim, kv_dim);

        rope_cuda(state.q, cache.key, pos, head_dim, kv_dim);

        attention_cuda(state.xb, state.att, state.q, cache.key, cache.value, pos, config.n_heads, config.n_kv_heads, config.seq_len);

        matmul_add_cuda(state.x, state.xb, block._wo, dim, dim);

        rmsnorm_cuda(state.xb, state.x, block._rms_ffn_weights);
        matmul_cuda(state.hb,  state.xb, block._w1, dim, config.hidden_dim);
        matmul_cuda(state.hb2, state.xb, block._w3, dim, config.hidden_dim);

        swiglu_cuda(state.hb, state.hb2);

        matmul_add_cuda(state.x, state.hb, block._w2, config.hidden_dim, dim);
    }

    rmsnorm_cuda(state.x, state.x, model.rms_final_weight);
    matmul_cuda(state.logits_device, state.x, model.wcls, dim, config.vocab_size);
}

void forward_queue_cuda(const Model & model, RunState & state, int token, int pos) {
    const int dim = model.config.dim;
    // the CPU only queues work here, the GPU runs it later
    trace_push("forward cuda launch");
    device_copy_async_cuda(state.x.data(), model.token_embedding_table.data() + static_cast<size_t>(token) * dim, dim);
    pos_set_cuda(state, pos);
    forward_layers_cuda(model, state);
    trace_pop();
}

// x = row ring[*pos_ptr % token_ring_size] of table, the token id is read on the GPU
static __global__ void embed_kernel(float * x, const float * table, const int * ring, const int * pos_ptr, int dim) {
    const int i     = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = ring[*pos_ptr % token_ring_size];
    if (i < dim) {
        x[i] = table[static_cast<size_t>(token) * dim + i];
    }
}

void embed_cuda(std::span<float> x, std::span<const float> table, const int * ring, const int * pos, int dim) {
    embed_kernel<<<(dim + block_size - 1) / block_size, block_size>>>(x.data(), table.data(), ring, pos, dim);
    CUDA_CHECK(cudaGetLastError());
}

// kernels run on the per-thread default stream (nvcc --default-stream per-thread), the token copies on their own stream,
// so a copy to the host never holds up the next forward pass
struct DeviceQueue {
    cudaStream_t copy;
    cudaEvent_t  sampled[token_ring_size]; // token_ring[slot] written, recorded on the compute stream
    cudaEvent_t  copied[token_ring_size];  // host[slot] holds it, recorded on the copy stream
    int *        host;                     // pinned, so the copy can run while the GPU computes

    // token graph and what its capture recorded besides the state's own buffers
    cudaGraphExec_t graph;
    const Model *   graph_model;
    const float *   graph_weights;
    float           graph_temperature;
};

DeviceQueue * queue_init_cuda(int n_slots) {
    assert(n_slots == token_ring_size);
    DeviceQueue * queue = new DeviceQueue();
    queue->graph = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&queue->copy, cudaStreamNonBlocking));
    for (int i = 0; i < n_slots; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&queue->sampled[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&queue->copied[i],  cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaMallocHost(&queue->host, n_slots * sizeof(int)));
    return queue;
}

void queue_free_cuda(DeviceQueue * queue) {
    if (queue == nullptr) {
        return;
    }
    // a copy may still be in flight into the pinned slots
    CUDA_CHECK(cudaStreamSynchronize(queue->copy));
    if (queue->graph != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(queue->graph));
    }
    for (int i = 0; i < token_ring_size; i++) {
        CUDA_CHECK(cudaEventDestroy(queue->sampled[i]));
        CUDA_CHECK(cudaEventDestroy(queue->copied[i]));
    }
    CUDA_CHECK(cudaFreeHost(queue->host));
    CUDA_CHECK(cudaStreamDestroy(queue->copy));
    delete queue;
}

// queues the copy of token_ring[slot] to the host after the work already queued on the compute stream
static void token_copy_queue_cuda(RunState & state, int slot) {
    DeviceQueue & queue = *state.queue;
    int *         token = state.token_ring.data() + slot;
    // the copy waits for the sampling on the GPU, the CPU does not wait at all
    CUDA_CHECK(cudaEventRecord(queue.sampled[slot], cudaStreamPerThread));
    CUDA_CHECK(cudaStreamWaitEvent(queue.copy, queue.sampled[slot], 0));
    CUDA_CHECK(cudaMemcpyAsync(queue.host + slot, token, sizeof(int), cudaMemcpyDeviceToHost, queue.copy));
    CUDA_CHECK(cudaEventRecord(queue.copied[slot], queue.copy));
}

void sample_queue_cuda(RunState & state, float temperature, float r, int slot) {
    sample_launch(state.logits_device, temperature, r, nullptr, nullptr, nullptr, sample_blocks, state.sample_partials, state.sample_scratch, state.token_ring.data() + slot);
    token_copy_queue_cuda(state, slot);
}

int token_result_cuda(RunState & state, int slot) {
    DeviceQueue & queue = *state.queue;
    CUDA_CHECK(cudaEventSynchronize(queue.copied[slot]));
    return queue.host[slot];
}

void token_set_cuda(RunState & state, int slot, int token) {
    // from pageable memory the source is staged before the call returns, so the local is safe to go out of scope
    CUDA_CHECK(cudaMemcpyAsync(state.token_ring.data() + slot, &token, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
}

void token_graph_start_cuda(const Model & model, RunState & state, float temperature, std::span<const float> draws, int pos, int token) {
    DeviceQueue & queue = *state.queue;
    assert(draws.size() == state.draws.size());
    token_set_cuda(state, pos % token_ring_size, token);
    pos_set_cuda(state, pos);
    // pageable source, staged before the call returns like token_set_cuda
    CUDA_CHECK(cudaMemcpyAsync(state.draws.data(), draws.data(), draws.size_bytes(), cudaMemcpyHostToDevice, cudaStreamPerThread));

    if (queue.graph != nullptr && queue.graph_model == &model && queue.graph_weights == model.data && queue.graph_temperature == temperature) {
        return;
    }
    trace_push("token graph capture");
    // work queued above is not part of the capture, it still runs first in stream order
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    embed_cuda(state.x, model.token_embedding_table, state.token_ring.data(), state.pos_device.data(), model.config.dim);
    forward_layers_cuda(model, state);
    sample_pos_cuda(state.logits_device, temperature, state.draws, state.pos_device.data(), sample_blocks, state.sample_partials, state.sample_scratch, state.token_ring);
    CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    if (queue.graph != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(queue.graph));
    }
    CUDA_CHECK(cudaGraphInstantiate(&queue.graph, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    queue.graph_model       = &model;
    queue.graph_weights     = model.data;
    queue.graph_temperature = temperature;
    trace_pop();
}

void token_graph_queue_cuda(RunState & state, int slot) {
    DeviceQueue & queue = *state.queue;
    assert(queue.graph != nullptr);
    CUDA_CHECK(cudaGraphLaunch(queue.graph, cudaStreamPerThread));
    token_copy_queue_cuda(state, slot);
}
