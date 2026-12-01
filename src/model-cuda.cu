#include "model.h"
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

// one thread per (even, odd) pair of q
static __global__ void rope_kernel(float * q, float * k, int pos, int head_dim, int q_dim, int kv_dim) {
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= q_dim) {
        return;
    }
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

void rope_cuda(std::span<float> q, std::span<float> k, int pos, int head_dim) {
    const int q_dim    = static_cast<int>(q.size());
    const int n_blocks = (q_dim / 2 + block_size - 1) / block_size;
    rope_kernel<<<n_blocks, block_size>>>(q.data(), k.data(), pos, head_dim, q_dim, static_cast<int>(k.size()));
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

// one block per head: threads split the positions for the scores, then split head_dim for the weighted sum
static __global__ void attention_kernel(float * xb, float * att, const float * q, const float * key, const float * value, int pos, int head_dim, int kv_dim, int kv_mul, int seq_len) {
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

void attention_cuda(std::span<float> xb, std::span<float> att, std::span<const float> q, std::span<const float> key, std::span<const float> value, int pos, int n_heads, int n_kv_heads, int seq_len) {
    const int head_dim = static_cast<int>(q.size()) / n_heads;
    const int kv_dim   = n_kv_heads * head_dim;
    const int kv_mul   = n_heads / n_kv_heads;
    attention_kernel<<<n_heads, block_size>>>(xb.data(), att.data(), q.data(), key.data(), value.data(), pos, head_dim, kv_dim, kv_mul, seq_len);
    CUDA_CHECK(cudaGetLastError());
}

// one warp per output row, lanes read consecutive j so the loads coalesce
static __global__ void matmul_kernel(float * o, const float * x, const float * w, int n, int d) {
    const int row  = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    // the whole warp leaves together, so the shuffles below see all 32 lanes
    if (row >= d) {
        return;
    }

    const float * w_row = w + static_cast<size_t>(row) * n;
    float sum = 0.0f;
    for (int j = lane; j < n; j += warp_size) {
        sum += w_row[j] * x[j];
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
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

// same steps as forward_cpu, every buffer stays on the GPU until the logits copy at the end
std::vector<float> & forward_cuda(const Model & model, RunState & state, int token, int pos) {
    const Config & config = model.config;
    const int dim      = config.dim;
    const int head_dim = dim / config.n_heads;
    const int kv_dim   = config.n_kv_heads * head_dim;

    trace_push("forward cuda");
    // the CPU only queues work here, the GPU runs it later
    trace_push("launch kernels");
    device_copy_async_cuda(state.x.data(), model.token_embedding_table.data() + static_cast<size_t>(token) * dim, dim);

    for (const auto & block: model.blocks) {
        LayerCache & cache = state.kv_cache[static_cast<size_t>(block._layer_i)];
        rmsnorm_cuda(state.xb, state.x, block._rms_attention_weights);

        const size_t           cache_offset = static_cast<size_t>(pos) * kv_dim;
        const std::span<float> key_pos      = cache.key.subspan(cache_offset, static_cast<size_t>(kv_dim));
        const std::span<float> value_pos    = cache.value.subspan(cache_offset, static_cast<size_t>(kv_dim));

        matmul_cuda(state.q,   state.xb, block._wq, dim, dim);
        matmul_cuda(key_pos,   state.xb, block._wk, dim, kv_dim);
        matmul_cuda(value_pos, state.xb, block._wv, dim, kv_dim);

        rope_cuda(state.q, key_pos, pos, head_dim);

        attention_cuda(state.xb, state.att, state.q, cache.key, cache.value, pos, config.n_heads, config.n_kv_heads, config.seq_len);

        matmul_cuda(state.xb2, state.xb, block._wo, dim, dim);
        add_cuda(state.x, state.xb2);

        rmsnorm_cuda(state.xb, state.x, block._rms_ffn_weights);
        matmul_cuda(state.hb,  state.xb, block._w1, dim, config.hidden_dim);
        matmul_cuda(state.hb2, state.xb, block._w3, dim, config.hidden_dim);

        swiglu_cuda(state.hb, state.hb2);

        matmul_cuda(state.xb, state.hb, block._w2, config.hidden_dim, dim);
        add_cuda(state.x, state.xb);
    }

    rmsnorm_cuda(state.x, state.x, model.rms_final_weight);
    matmul_cuda(state.logits_device, state.x, model.wcls, dim, config.vocab_size);
    trace_pop();

    // blocking copy, so it also waits for every kernel queued above
    trace_push("wait for gpu + copy logits");
    device_copy_from_cuda(state.logits.data(), state.logits_device.data(), state.logits.size());
    trace_pop();
    trace_pop();
    return state.logits;
}
