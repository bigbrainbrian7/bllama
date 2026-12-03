#include "model.h"
#include "sampler.h"
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <cmath>
#include <numbers>
#include <algorithm>
#include <cassert>
#include <omp.h>

// zero-filled, like the std::vector buffers this replaced
static float * device_alloc(device_type device, size_t n) {
    if (device == DEVICE_TYPE_CPU) {
        return new float[n]();
    }
#ifdef BLLAMA_CUDA
    if (device == DEVICE_TYPE_CUDA) {
        return device_alloc_cuda(n);
    }
#endif // BLLAMA_CUDA
    fprintf(stderr, "device %d is not supported by this build\n", device);
    std::exit(EXIT_FAILURE);
}

static void device_free(device_type device, float * ptr) {
    if (device == DEVICE_TYPE_CPU) {
        delete[] ptr;
    }
#ifdef BLLAMA_CUDA
    if (device == DEVICE_TYPE_CUDA) {
        device_free_cuda(ptr);
    }
#endif // BLLAMA_CUDA
}

// src is host memory, dst is memory from device_alloc(device)
static void device_copy_from_host(device_type device, float * dst, const float * src, size_t n) {
    if (device == DEVICE_TYPE_CPU) {
        std::copy(src, src + n, dst);
    }
#ifdef BLLAMA_CUDA
    if (device == DEVICE_TYPE_CUDA) {
        device_copy_to_cuda(dst, src, n);
    }
#endif // BLLAMA_CUDA
}

RunState::RunState(const Config & c, device_type device) : device(device) {
    const size_t dim        = c.dim;
    const size_t hidden_dim = c.hidden_dim;
    const size_t n_layers   = c.n_layers;
    const size_t head_dim   = dim / c.n_heads;
    const size_t q_dim      = c.n_heads * head_dim;
    const size_t kv_dim     = c.n_kv_heads * head_dim;
    const size_t att_size   = static_cast<size_t>(c.n_heads) * c.seq_len;
    const size_t cache_size = static_cast<size_t>(c.seq_len) * kv_dim;
    const size_t vocab_size = c.vocab_size;
    const size_t logits_device_size = device == DEVICE_TYPE_CPU ? 0 : vocab_size;
    const size_t partials_size      = device == DEVICE_TYPE_CPU ? 0 : 2 * sample_blocks_max;
    const size_t scratch_size       = device == DEVICE_TYPE_CPU ? 0 : 2 + sample_blocks_max;
    const size_t ring_size          = device == DEVICE_TYPE_CPU ? 0 : token_ring_size;
    const size_t pos_size           = device == DEVICE_TYPE_CPU ? 0 : 1;
    const size_t draws_size         = device == DEVICE_TYPE_CPU ? 0 : static_cast<size_t>(c.seq_len);

    size = 3 * dim + 2 * hidden_dim + q_dim + att_size + 2 * n_layers * cache_size + logits_device_size + partials_size + scratch_size + ring_size + pos_size + draws_size;
    data = device_alloc(device, size);

    float * ptr = data;
    x   = {ptr, dim};        ptr += dim;
    xb  = {ptr, dim};        ptr += dim;
    xb2 = {ptr, dim};        ptr += dim;
    hb  = {ptr, hidden_dim}; ptr += hidden_dim;
    hb2 = {ptr, hidden_dim}; ptr += hidden_dim;
    q   = {ptr, q_dim};      ptr += q_dim;
    att = {ptr, att_size};   ptr += att_size;

    kv_cache.resize(n_layers);
    for (size_t l = 0; l < n_layers; l++) {
        kv_cache[l].key   = {ptr, cache_size}; ptr += cache_size;
        kv_cache[l].value = {ptr, cache_size}; ptr += cache_size;
    }
    logits_device   = {ptr, logits_device_size}; ptr += logits_device_size;
    sample_partials = {ptr, partials_size};      ptr += partials_size;
    // ints share the float allocation, only kernels and byte copies ever touch them
    static_assert(sizeof(int) == sizeof(float));
    sample_scratch  = {reinterpret_cast<int *>(ptr), scratch_size}; ptr += scratch_size;
    token_ring      = {reinterpret_cast<int *>(ptr), ring_size};    ptr += ring_size;
    pos_device      = {reinterpret_cast<int *>(ptr), pos_size};     ptr += pos_size;
    draws           = {ptr, draws_size};                            ptr += draws_size;
    assert(ptr == data + size);

    token_ring_host.resize(token_ring_size);
    queue = nullptr;
#ifdef BLLAMA_CUDA
    if (device == DEVICE_TYPE_CUDA) {
        queue = queue_init_cuda(token_ring_size);
    }
#endif // BLLAMA_CUDA

    logits.resize(vocab_size);
}

RunState::~RunState() {
#ifdef BLLAMA_CUDA
    if (device == DEVICE_TYPE_CUDA) {
        queue_free_cuda(queue);
    }
#endif // BLLAMA_CUDA
    device_free(device, data);
}

Block::Block(
    int layer_i,
    std::span<const float> embedding_table,
    std::span<const float> rms_attention_weights,
    std::span<const float> rms_ffn_weights,
    std::span<const float> wq,
    std::span<const float> wk,
    std::span<const float> wv,
    std::span<const float> wo,
    std::span<const float> w1,
    std::span<const float> w2,
    std::span<const float> w3
)
    : _layer_i(layer_i),
      _embedding_table(embedding_table),
      _rms_attention_weights(rms_attention_weights),
      _rms_ffn_weights(rms_ffn_weights),
      _wq(wq),
      _wk(wk),
      _wv(wv),
      _wo(wo),
      _w1(w1),
      _w2(w2),
      _w3(w3)
{}

Block::~Block() = default;

// points the model and block spans into the mmap, no copies
static void memory_map_weights(Model & model, bool shared_weights) {
    const Config & config = model.config;
    // size_t so offsets do not overflow on 13B+ models
    const size_t dim        = config.dim;
    const size_t hidden_dim = config.hidden_dim;
    const size_t n_layers   = config.n_layers;
    const size_t vocab_size = config.vocab_size;
    const size_t seq_len    = config.seq_len;
    const size_t head_dim   = dim / config.n_heads;
    const size_t q_dim      = config.n_heads * head_dim;
    const size_t kv_dim     = config.n_kv_heads * head_dim;

    const size_t rms_size = dim;
    const size_t wq_size  = dim * q_dim;
    const size_t wk_size  = dim * kv_dim;
    const size_t wv_size  = dim * kv_dim;
    const size_t wo_size  = q_dim * dim;
    const size_t w1_size  = dim * hidden_dim;
    const size_t w2_size  = hidden_dim * dim;
    const size_t w3_size  = dim * hidden_dim;

    const float * ptr = model.data + sizeof(Config) / sizeof(float);
    const float * embedding_table = ptr; ptr += vocab_size * dim;
    const float * rms_att_base    = ptr; ptr += n_layers * rms_size;
    const float * wq_base         = ptr; ptr += n_layers * wq_size;
    const float * wk_base         = ptr; ptr += n_layers * wk_size;
    const float * wv_base         = ptr; ptr += n_layers * wv_size;
    const float * wo_base         = ptr; ptr += n_layers * wo_size;
    const float * rms_ffn_base    = ptr; ptr += n_layers * rms_size;
    const float * w1_base         = ptr; ptr += n_layers * w1_size;
    const float * w2_base         = ptr; ptr += n_layers * w2_size;
    const float * w3_base         = ptr; ptr += n_layers * w3_size;
    const float * rms_final       = ptr; ptr += dim;
    // skip the legacy freq_cis_real and freq_cis_imag RoPE tables
    ptr += seq_len * head_dim;
    const float * wcls = shared_weights ? embedding_table : ptr;

    model.token_embedding_table = {embedding_table, vocab_size * dim};
    model.rms_final_weight      = {rms_final, dim};
    model.wcls                  = {wcls, vocab_size * dim};

    model.blocks.clear();
    model.blocks.reserve(n_layers);
    for (size_t i = 0; i < n_layers; i++) {
        model.blocks.emplace_back(
            static_cast<int>(i),
            model.token_embedding_table,
            std::span<const float>(rms_att_base + i * rms_size, rms_size),
            std::span<const float>(rms_ffn_base + i * rms_size, rms_size),
            std::span<const float>(wq_base      + i * wq_size,  wq_size),
            std::span<const float>(wk_base      + i * wk_size,  wk_size),
            std::span<const float>(wv_base      + i * wv_size,  wv_size),
            std::span<const float>(wo_base      + i * wo_size,  wo_size),
            std::span<const float>(w1_base      + i * w1_size,  w1_size),
            std::span<const float>(w2_base      + i * w2_size,  w2_size),
            std::span<const float>(w3_base      + i * w3_size,  w3_size)
        );
    }
}

//will initially be string literal. later will select
Model::Model(const char * checkpoint) : device(DEVICE_TYPE_CPU) {
    FILE * file = std::fopen(checkpoint, "rb");
    if (!file) {
        fprintf(stderr, "Couldn't open file %s\n", checkpoint);
        // does it need to exit and cleanup properly?
        std::exit(EXIT_FAILURE);
    }

    if (fread(&this->config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "Could not load into config");
        std::exit(EXIT_FAILURE);
    }

    // llama2.c: negative vocab_size means wcls is not shared with the embedding table
    bool shared_weights = this->config.vocab_size > 0;
    this->config.vocab_size = abs(this->config.vocab_size);

    std::fseek(file, 0, SEEK_END);
    this->size = std::ftell(file);
    std::fclose(file);

    this->fd = open(checkpoint, O_RDONLY);
    if (this->fd == -1) {
        fprintf(stderr, "open failed for %s\n", checkpoint);
        std::exit(EXIT_FAILURE);
    }

    this->data = static_cast<float *>(mmap(nullptr, this->size, PROT_READ, MAP_PRIVATE, this->fd, 0));
    if (this->data == MAP_FAILED) {
        fprintf(stderr, "mmap failed for %s\n", checkpoint);
        std::exit(EXIT_FAILURE);
    }

    memory_map_weights(*this, shared_weights);
}

Model::Model(const Model & host, device_type device) : device(device), config(host.config), fd(-1), size(host.size) {
    assert(host.device == DEVICE_TYPE_CPU);
    assert(size % sizeof(float) == 0);
    const size_t n = size / sizeof(float);
    data = device_alloc(device, n);
    device_copy_from_host(device, data, host.data, n);
    // memory_map_weights only does pointer math, so it works on device memory too
    memory_map_weights(*this, host.wcls.data() == host.token_embedding_table.data());
}

Model::~Model() {
    if (fd != -1) {
        munmap(data, size);
        close(fd);
    } else {
        device_free(device, data);
    }
}

void rmsnorm(std::span<float> o, std::span<const float> x, std::span<const float> weights) {
    float rms = 0.0f;
    for (const auto & val: x) {
        rms += val * val;
    }
    rms /= static_cast<float>(x.size());
    rms += 1e-5f;
    rms = 1.0f / std::sqrt(rms);

    for (size_t i = 0; i < o.size(); i++) {
        o[i] = x[i] * weights[i] * rms;
    }
}

// span so attention can normalize only the first pos+1 scores of a head
void softmax(std::span<float> x) {
    const float max = std::ranges::max(x);
    float denom = 0.0f;

    for (auto & val: x) {
        val = std::exp(val - max);
        denom += val;
    }

    const float inv_denom = 1.0f / denom;
    for (auto & val: x) {
        val *= inv_denom;
    }
}

// o (d) = w (d, n) @ x (n)
void matmul(std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d) {
    #pragma omp parallel for
    for (int i = 0; i < d; i++) {
        const float * row = w.data() + static_cast<size_t>(i) * n;

        // 8 independent partial sums, so the compiler can map them onto one 8-wide register
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            for (int k = 0; k < 8; k++) {
                acc[k] += row[j + k] * x[j + k];
            }
        }

        float sum = 0.0f;
        for (int k = 0; k < 8; k++) {
            sum += acc[k];
        }
        for (; j < n; j++) {
            sum += row[j] * x[j];
        }

        o[i] = sum;
    }
}

void rope(std::span<float> q, std::span<float> k, int pos, int head_dim) {
    const int q_dim  = static_cast<int>(q.size());
    const int kv_dim = static_cast<int>(k.size());
    for (int i = 0; i < q_dim; i += 2) {
        const int   head_pos = i % head_dim;
        const float freq     = 1.0f / std::pow(10000.0f, head_pos / static_cast<float>(head_dim));
        const float theta    = pos * freq;
        const float fcr      = std::cos(theta);
        const float fci      = std::sin(theta);
        // under GQA k is shorter than q, so past kv_dim only q is rotated
        const int rotn = i < kv_dim ? 2 : 1;
        for (int t = 0; t < rotn; t++) {
            const std::span<float> vec = t == 0 ? q : k;
            const float v0 = vec[i];
            const float v1 = vec[i + 1];
            vec[i]     = v0 * fcr - v1 * fci;
            vec[i + 1] = v0 * fci + v1 * fcr;
        }
    }
}

void swiglu(std::span<float> gate, std::span<const float> up) {
    for (size_t i = 0; i < gate.size(); i++) {
        const float silu = gate[i] / (1.0f + std::exp(-gate[i]));
        gate[i] = silu * up[i];
    }
}

void attention(std::span<float> xb, std::span<float> att, std::span<const float> q, std::span<const float> key, std::span<const float> value, int pos, int n_heads, int n_kv_heads, int seq_len) {
    const int head_dim = static_cast<int>(q.size()) / n_heads;
    const int kv_dim   = n_kv_heads * head_dim;
    // GQA: kv_mul consecutive query heads share one kv head
    const int kv_mul   = n_heads / n_kv_heads;
    const float inv_sqrt_head_dim = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::ranges::fill(xb, 0.0f);

    // slower on stories15M (6 heads, one more fork-join per layer), kept for models with more heads or longer context
    #pragma omp parallel for
    for (int h = 0; h < n_heads; h++) {
        const int q_i            = h * head_dim;
        const int a_i            = h * seq_len;
        const int kv_head_offset = (h / kv_mul) * head_dim;

        for (int t = 0; t <= pos; t++) {
            const size_t kv_i = static_cast<size_t>(t) * kv_dim + kv_head_offset;
            float score = 0.0f;

            for (int i = 0; i < head_dim; i++) {
                score += q[q_i + i] * key[kv_i + i];
            }

            att[a_i + t] = score * inv_sqrt_head_dim;
        }

        softmax(att.subspan(static_cast<size_t>(a_i), static_cast<size_t>(pos) + 1));

        for (int t = 0; t <= pos; t++) {
            const size_t kv_i = static_cast<size_t>(t) * kv_dim + kv_head_offset;
            const float a = att[a_i + t];

            for (int i = 0; i < head_dim; i++) {
                xb[q_i + i] += a * value[kv_i + i];
            }
        }
    }
}

static std::vector<float> & forward_cpu(const Model & model, RunState & state, int token, int pos) {
    const Config & config = model.config;
    const int dim      = config.dim;
    const int head_dim = dim / config.n_heads;
    const int kv_dim   = config.n_kv_heads * head_dim;

    trace_push("forward cpu");
    auto content_row = model.token_embedding_table.subspan(static_cast<size_t>(token) * dim, dim);
    std::ranges::copy(content_row, state.x.begin());

    for (const auto & block: model.blocks) {
        LayerCache & cache = state.kv_cache[static_cast<size_t>(block._layer_i)];
        trace_push("attention");
        rmsnorm(state.xb, state.x, block._rms_attention_weights);

        const size_t           cache_offset = static_cast<size_t>(pos) * kv_dim;
        const std::span<float> key_pos      = cache.key.subspan(cache_offset, static_cast<size_t>(kv_dim));
        const std::span<float> value_pos    = cache.value.subspan(cache_offset, static_cast<size_t>(kv_dim));

        matmul(state.q,   state.xb, block._wq, dim, dim);
        matmul(key_pos,   state.xb, block._wk, dim, kv_dim);
        matmul(value_pos, state.xb, block._wv, dim, kv_dim);

        rope(state.q, key_pos, pos, head_dim);

        attention(state.xb, state.att, state.q, cache.key, cache.value, pos, config.n_heads, config.n_kv_heads, config.seq_len);

        matmul(state.xb2, state.xb, block._wo, dim, dim);
        for (int i = 0; i < dim; i++) {
            state.x[i] += state.xb2[i];
        }
        trace_pop();

        trace_push("ffn");
        rmsnorm(state.xb, state.x, block._rms_ffn_weights);
        matmul(state.hb,  state.xb, block._w1, dim, config.hidden_dim);
        matmul(state.hb2, state.xb, block._w3, dim, config.hidden_dim);

        swiglu(state.hb, state.hb2);

        matmul(state.xb, state.hb, block._w2, config.hidden_dim, dim);
        for (int i = 0; i < dim; i++) {
            state.x[i] += state.xb[i];
        }
        trace_pop();
    }

    trace_push("classifier");
    rmsnorm(state.x, state.x, model.rms_final_weight);
    matmul(state.logits, state.x, model.wcls, dim, config.vocab_size);
    trace_pop();
    trace_pop();
    return state.logits;
}

std::vector<float> & forward(const Model & model, RunState & state, int token, int pos) {
    assert(model.device == state.device);
#ifdef BLLAMA_CUDA
    if (model.device == DEVICE_TYPE_CUDA) {
        forward_queue_cuda(model, state, token, pos);
        // blocking copy, so it also waits for every kernel queued above
        trace_push("wait for gpu + copy logits");
        device_copy_from_cuda(state.logits.data(), state.logits_device.data(), state.logits.size());
        trace_pop();
        return state.logits;
    }
#endif // BLLAMA_CUDA
    assert(model.device == DEVICE_TYPE_CPU);
    return forward_cpu(model, state, token, pos);
}

void forward_queue(const Model & model, RunState & state, int token, int pos) {
    assert(model.device == state.device);
#ifdef BLLAMA_CUDA
    if (model.device == DEVICE_TYPE_CUDA) {
        forward_queue_cuda(model, state, token, pos);
        return;
    }
#endif // BLLAMA_CUDA
    assert(model.device == DEVICE_TYPE_CPU);
    forward_cpu(model, state, token, pos);
}

void generate_start(const Model & model, RunState & state, Sampler & sampler, int pos, int token) {
    assert(model.device == state.device);
#ifdef BLLAMA_CUDA
    if (state.device == DEVICE_TYPE_CUDA) {
        // one draw per sampled token in pos order, like Sampler::sample, so both paths use the same random stream
        std::vector<float> draws(state.draws.size(), 0.0f);
        if (sampler.temperature != 0.0f) {
            for (size_t p = static_cast<size_t>(pos); p < draws.size(); p++) {
                draws[p] = sampler.draw();
            }
        }
        token_graph_start_cuda(model, state, sampler.temperature, draws, pos, token);
        return;
    }
#endif // BLLAMA_CUDA
    (void) sampler;
    const int slot = pos % token_ring_size;
    state.token_ring_host[static_cast<size_t>(slot)] = token;
}

void generate_queue(const Model & model, RunState & state, Sampler & sampler, int pos) {
    assert(model.device == state.device);
    const int slot_in  = pos % token_ring_size;
    const int slot_out = (pos + 1) % token_ring_size;
#ifdef BLLAMA_CUDA
    if (state.device == DEVICE_TYPE_CUDA) {
        // the graph reads pos and r on the GPU, they were set by generate_start
        token_graph_queue_cuda(state, slot_out);
        return;
    }
#endif // BLLAMA_CUDA
    // the CPU path is synchronous, the token is ready when this returns
    forward_cpu(model, state, state.token_ring_host[static_cast<size_t>(slot_in)], pos);
    state.token_ring_host[static_cast<size_t>(slot_out)] = sampler.sample(state.logits);
}

int generate_result(RunState & state, int pos) {
    const int slot = pos % token_ring_size;
#ifdef BLLAMA_CUDA
    if (state.device == DEVICE_TYPE_CUDA) {
        return token_result_cuda(state, slot);
    }
#endif // BLLAMA_CUDA
    return state.token_ring_host[static_cast<size_t>(slot)];
}

int sample_next(RunState & state, Sampler & sampler) {
#ifdef BLLAMA_CUDA
    if (state.device == DEVICE_TYPE_CUDA) {
        // drawn on the CPU only when sampling, like Sampler::sample, so both paths use the same random stream
        const float r = sampler.temperature == 0.0f ? 0.0f : sampler.draw();
        return sample_next_cuda(state, sampler.temperature, r);
    }
#endif // BLLAMA_CUDA
    assert(state.device == DEVICE_TYPE_CPU);
    return sampler.sample(state.logits);
}
