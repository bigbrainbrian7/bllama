#pragma once

#include <string>
#include <vector>
#include <span>
#ifdef BLLAMA_CUDA
#include <nvtx3/nvToolsExt.h>
#endif // BLLAMA_CUDA

// named ranges on the CPU thread rows of an nsys timeline, no-ops in a build without CUDA
inline void trace_push(const char * name) {
#ifdef BLLAMA_CUDA
    nvtxRangePushA(name);
#else
    (void) name;
#endif // BLLAMA_CUDA
}

inline void trace_pop() {
#ifdef BLLAMA_CUDA
    nvtxRangePop();
#endif // BLLAMA_CUDA
}

// field order matches the llama2.c checkpoint header
struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads; // < n_heads under GQA
    int vocab_size;
    int seq_len;
};

enum device_type {
    DEVICE_TYPE_CPU  = 0,
    DEVICE_TYPE_CUDA = 1,
};

// upper bound for the block count of the GPU sampling kernel
constexpr int sample_blocks_max = 64;

// overlap scheduling ring: the input token of pos lives in slot pos % token_ring_size,
// 2 lets the CPU read the token of pos while the GPU already works on pos + 1
constexpr int token_ring_size = 2;

// copy stream, events and pinned host slots for overlap scheduling, defined in model-cuda.cu
struct DeviceQueue;

struct LayerCache {
    std::span<float> key;   // (seq_len, kv_dim)
    std::span<float> value; // (seq_len, kv_dim)
};

// all buffers are views into one allocation on device; logits stay on the host for both devices
struct RunState {
    device_type             device;
    float *                 data;
    size_t                  size;     // floats in data
    std::span<float>        x;        // (dim)
    std::span<float>        xb;       // (dim)
    std::span<float>        xb2;      // (dim)
    std::span<float>        hb;       // (hidden_dim) GLU gate
    std::span<float>        hb2;      // (hidden_dim) GLU up
    std::span<float>        q;        // (n_heads * head_dim)
    std::span<float>        att;      // (n_heads, seq_len)
    std::vector<LayerCache> kv_cache;        // (n_layers)
    std::span<float>        logits_device;   // (vocab_size) empty on CPU, which writes logits directly
    std::span<float>        sample_partials; // (2 * sample_blocks_max) per-block max and sum, empty on CPU
    std::span<int>          sample_scratch;  // (2 + sample_blocks_max) token, blocks done, per-block argmax index, empty on CPU
    std::span<int>          token_ring;      // (token_ring_size) device ring of input tokens, empty on CPU
    std::span<int>          pos_device;      // (1) position of the next token graph replay, empty on CPU
    std::span<float>        draws;           // (seq_len) r of each pos for the token graph, empty on CPU
    std::vector<int>        token_ring_host; // (token_ring_size) the same ring for the CPU path
    DeviceQueue *           queue;           // nullptr on CPU
    std::vector<float>      logits;          // (vocab_size)

    explicit RunState(const Config & c, device_type device = DEVICE_TYPE_CPU);
    ~RunState();
    RunState(const RunState &)             = delete;
    RunState & operator=(const RunState &) = delete;
};

struct Block {
    Block(
        int layer_i,
        // why do they need to be consts? when its constructed, are rvalues pased in?
        // shouldnt it be recieving direct mappings or sum
        std::span<const float> embedding_table,       // (vocab_size, dim)
        std::span<const float> rms_attention_weights, // (dim)
        std::span<const float> rms_ffn_weights,       // (dim)
        std::span<const float> wq,                    // (dim, n_heads * head_dim)
        std::span<const float> wk,                    // (dim, n_kv_heads * head_dim)
        std::span<const float> wv,                    // (dim, n_kv_heads * head_dim)
        std::span<const float> wo,                    // (n_heads * head_dim, dim)
        std::span<const float> w1,                    // (dim, hidden_dim)
        std::span<const float> w2,                    // (hidden_dim, dim)
        std::span<const float> w3                     // (dim, hidden_dim)
    );
    ~Block();

    int                    _layer_i;
    std::span<const float> _embedding_table;
    std::span<const float> _rms_attention_weights;
    std::span<const float> _rms_ffn_weights;
    std::span<const float> _wq;
    std::span<const float> _wk;
    std::span<const float> _wv;
    std::span<const float> _wo;
    std::span<const float> _w1;
    std::span<const float> _w2;
    std::span<const float> _w3;
};

// spans point into data, which lives on device
struct Model {
    device_type            device;
    Config                 config;
    std::vector<Block>     blocks;
    std::span<const float> token_embedding_table; // (vocab_size, dim)
    std::span<const float> rms_final_weight;      // (dim)
    std::span<const float> wcls;                  // (vocab_size, dim), may alias token_embedding_table
    int                    fd;                    // -1 when data is not an mmap
    float *                data;                  // mmap of the checkpoint, or a copy on device
    size_t                 size;                  // bytes in data

    explicit Model(const char * checkpoint);
    Model(const Model & host, device_type device); // copies the weights of a CPU model to device
    ~Model();
    Model(const Model &)             = delete;
    Model & operator=(const Model &) = delete;
};

void rmsnorm(std::span<float> o, std::span<const float> x, std::span<const float> weights);
void softmax(std::span<float> x);
void matmul (std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d);
void rope   (std::span<float> q, std::span<float> k, int pos, int head_dim);
void swiglu (std::span<float> gate, std::span<const float> up);

// per head: xb = softmax(q . key[0..pos] / sqrt(head_dim)) . value[0..pos], att is (n_heads, seq_len) scratch
void attention(std::span<float> xb, std::span<float> att, std::span<const float> q, std::span<const float> key, std::span<const float> value, int pos, int n_heads, int n_kv_heads, int seq_len);

// dispatches on model.device, returns once logits are on the host
std::vector<float> & forward(const Model & model, RunState & state, int token, int pos);

// same as forward, but on CUDA the logits stay on the device and the call returns before the GPU is done
void forward_queue(const Model & model, RunState & state, int token, int pos);

struct Sampler;

// next token from the logits of the last forward or forward_queue; on CUDA it samples on the GPU and waits for it
int sample_next(RunState & state, Sampler & sampler);

// overlap scheduling, the token of pos means the input token at pos:
//   generate_start(pos, token)  sets the token of pos, e.g. the last prompt token after a blocking prefill;
//                               on CUDA it draws r for every pos from pos to seq_len - 1 here (none at temperature 0)
//   generate_queue(pos)         queues the forward pass of pos on the token of pos, and sampling of the token of pos + 1;
//                               on CUDA it replays the token graph and returns before the GPU is done
//   generate_result(pos)        returns the token of pos, on CUDA it waits for it
// the token of pos must be read with generate_result before generate_queue(pos + token_ring_size - 1) reuses its slot;
// generate_queue must be called for consecutive pos after generate_start, the GPU keeps its own count
void generate_start (const Model & model, RunState & state, Sampler & sampler, int pos, int token);
void generate_queue (const Model & model, RunState & state, Sampler & sampler, int pos);
int  generate_result(RunState & state, int pos);

#ifdef BLLAMA_CUDA
// defined in model-cuda.cu, all pointers and spans are device memory
float * device_alloc_cuda(size_t n);
void    device_free_cuda(float * ptr);
void    device_copy_to_cuda  (float * dst, const float * src, size_t n);
void    device_copy_from_cuda(float * dst, const float * src, size_t n);

// same math as the CPU kernels; async on the default stream, a copy back to the host waits for them
void rmsnorm_cuda  (std::span<float> o, std::span<const float> x, std::span<const float> weights);
void matmul_cuda   (std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d);

// o (d) += w (d, n) @ x (n) in one launch, for the residual add after a projection; bit-identical to matmul_cuda
// into a temporary followed by add_cuda; each element of o is read and written once, x must not alias o
void matmul_add_cuda(std::span<float> o, std::span<const float> x, std::span<const float> w, int n, int d);

void swiglu_cuda   (std::span<float> gate, std::span<const float> up);
void add_cuda      (std::span<float> x, std::span<const float> y);

// writes the sampled index of logits to scratch[0]: argmax for temperature 0, else the first index whose
// running softmax(logits / temperature) sum passes r, like Sampler::sample; scratch[1] must start at 0
void sample_cuda(std::span<const float> logits, float temperature, float r, int n_blocks, std::span<float> partials, std::span<int> scratch);

// queues the forward pass, logits are left in state.logits_device
void forward_queue_cuda(const Model & model, RunState & state, int token, int pos);

// samples from state.logits_device with sample_cuda and copies the token back, so it waits for the GPU
int sample_next_cuda(RunState & state, float temperature, float r);

// copy stream, a sampled and a copied event per slot, and n_slots pinned host ints
DeviceQueue * queue_init_cuda(int n_slots);
void          queue_free_cuda(DeviceQueue * queue);

// queues sampling of state.logits_device into token_ring[slot] (same picks as sample_cuda), then the 4-byte copy of
// that slot to the host on the copy stream; returns without waiting
void sample_queue_cuda(RunState & state, float temperature, float r, int slot);

// waits until the copy queued by sample_queue_cuda for slot reached the host, returns the token
int token_result_cuda(RunState & state, int slot);

// writes token into token_ring[slot], ordered before any later work on the compute stream
void token_set_cuda(RunState & state, int slot, int token);

// the kernels below read the position from *pos on the GPU, so a captured graph can replay them at a new position;
// key and value are whole layer caches (seq_len, kv_dim)

// q (q_dim) = wq (q_dim, n) @ x (n), row *pos of key = wk (kv_dim, n) @ x, row *pos of value = wv (kv_dim, n) @ x in one launch,
// bit-identical to three matmul_cuda calls; other rows are not touched, x must not alias the outputs
void matmul_qkv_cuda(std::span<float> q, std::span<float> key, std::span<float> value, std::span<const float> x, std::span<const float> wq, std::span<const float> wk, std::span<const float> wv, const int * pos, int n, int q_dim, int kv_dim);

// q (q_dim) and row *pos of key are rotated like rope(q, key row, *pos, head_dim); other rows are not touched
void rope_cuda(std::span<float> q, std::span<float> key, const int * pos, int head_dim, int kv_dim);

// attention over positions 0..*pos, same math as attention
void attention_cuda(std::span<float> xb, std::span<float> att, std::span<const float> q, std::span<const float> key, std::span<const float> value, const int * pos, int n_heads, int n_kv_heads, int seq_len);

// x (dim) = row ring[*pos % token_ring_size] of table (vocab_size, dim), the token id is read on the GPU
void embed_cuda(std::span<float> x, std::span<const float> table, const int * ring, const int * pos, int dim);

// sample_cuda with r = draws[*pos] (not read at temperature 0), the token goes to ring[(*pos + 1) % token_ring_size],
// then *pos is incremented once; the other ring slot is not touched and scratch[1] is back at 0 for the next call
void sample_pos_cuda(std::span<const float> logits, float temperature, std::span<const float> draws, int * pos, int n_blocks, std::span<float> partials, std::span<int> scratch, std::span<int> ring);

// token graph: one forward pass plus sampling, captured once and replayed per token.
// sets the token of pos in its ring slot and state.pos_device = pos, copies draws (seq_len, r of each pos) to state.draws,
// and captures the graph again if the model or temperature differs from the last capture; ordered before later GPU work
void token_graph_start_cuda(const Model & model, RunState & state, float temperature, std::span<const float> draws, int pos, int token);

// replays the token graph: the forward pass of pos = state.pos_device on ring[pos % token_ring_size], sampling into
// ring[(pos + 1) % token_ring_size], pos_device + 1; then queues the copy of slot to the host like sample_queue_cuda
// (slot must be (pos + 1) % token_ring_size, the caller tracks pos too); returns without waiting, read with token_result_cuda
void token_graph_queue_cuda(RunState & state, int slot);
#endif // BLLAMA_CUDA
