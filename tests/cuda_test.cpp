#include "model.h"
#include "sampler.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <limits>
#include <random>
#include <span>
#include <unistd.h>
#include <vector>

#ifdef BLLAMA_CUDA

namespace {

int  failures = 0;
bool report   = false; // BLLAMA_TEST_REPORT=1 prints the max error of every check, for setting tolerances

// relative error with a floor of 1, so values near 0 are compared absolutely
bool expect_close(const char * test, std::span<const float> actual, std::span<const float> expected, float tolerance) {
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "%s: size %zu, expected %zu\n", test, actual.size(), expected.size());
        failures++;
        return false;
    }
    float worst = 0.0f;
    for (size_t i = 0; i < expected.size(); i++) {
        const float error = std::fabs(actual[i] - expected[i]) / std::max(1.0f, std::fabs(expected[i]));
        // negated <= so NaN and inf are reported, not passed
        if (!(error <= tolerance)) {
            std::fprintf(stderr, "%s: [%zu] = %.7f, expected %.7f\n", test, i, actual[i], expected[i]);
            failures++;
            return false;
        }
        worst = std::max(worst, error);
    }
    if (report) {
        std::fprintf(stderr, "%-40s max error %.2e (tolerance %.0e)\n", test, worst, tolerance);
    }
    return true;
}

bool expect_equal(const char * test, std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size() || std::memcmp(actual.data(), expected.data(), actual.size_bytes()) != 0) {
        std::fprintf(stderr, "%s: not bitwise equal\n", test);
        failures++;
        return false;
    }
    return true;
}

std::vector<float> random_vector(std::mt19937 & rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) {
        v[i] = dist(rng);
    }
    return v;
}

// device copy of a host vector, freed on scope exit
struct DeviceVector {
    float * data;
    size_t  size;

    explicit DeviceVector(const std::vector<float> & v) : data(device_alloc_cuda(v.size())), size(v.size()) {
        device_copy_to_cuda(data, v.data(), size);
    }
    ~DeviceVector() {
        device_free_cuda(data);
    }
    DeviceVector(const DeviceVector &)             = delete;
    DeviceVector & operator=(const DeviceVector &) = delete;

    std::span<float> span() const {
        return {data, size};
    }
    std::vector<float> download() const {
        std::vector<float> v(size);
        device_copy_from_cuda(v.data(), data, size);
        return v;
    }
};

// one int written into device memory that holds floats, by its bytes
void write_int(float * dst, int value) {
    float bits = 0.0f;
    std::memcpy(&bits, &value, sizeof(bits));
    device_copy_to_cuda(dst, &bits, 1);
}

// one int read from device memory that holds floats, by its bytes
int read_int(const float * src) {
    float bits = 0.0f;
    device_copy_from_cuda(&bits, src, 1);
    int value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::span<int> int_span(const DeviceVector & v) {
    return {reinterpret_cast<int *>(v.data), v.size};
}

// one device int holding pos, for the kernels that read the position on the GPU
struct DevicePos {
    DeviceVector value{std::vector<float>(1)};

    explicit DevicePos(int pos) {
        write_int(value.data, pos);
    }
    const int * ptr() const {
        return reinterpret_cast<const int *>(value.data);
    }
};

// about 10-20x the max error measured with BLLAMA_TEST_REPORT=1 on an RTX 4060
constexpr float tolerance_matmul    = 1e-4f; // measured 6.7e-6
constexpr float tolerance_rmsnorm   = 5e-6f; // measured 2.3e-7
constexpr float tolerance_rope      = 2e-5f; // measured 1.2e-6
constexpr float tolerance_swiglu    = 1e-6f; // measured 6.0e-8
constexpr float tolerance_attention = 5e-5f; // measured 3.0e-6
constexpr float tolerance_forward   = 3e-4f; // measured 2.7e-5, error grows over the layers
// distance of r from the bucket edges between a GPU pick and the exact float64 pick,
// measured 3.8e-7 worst over 3 seeds, T = 0.5, 1, 2 and 1, 8, 64 blocks with r swept around edges
constexpr float tolerance_sample_edge = 4e-6f;

void check_matmul(const char * test, const std::vector<float> & w, const std::vector<float> & x, int n, int d) {
    std::vector<float> expected(static_cast<size_t>(d));
    matmul(expected, x, w, n, d);

    const DeviceVector w_dev(w);
    const DeviceVector x_dev(x);
    const DeviceVector o_dev(std::vector<float>(static_cast<size_t>(d)));
    matmul_cuda(o_dev.span(), x_dev.span(), w_dev.span(), n, d);
    expect_close(test, o_dev.download(), expected, tolerance_matmul);
}

void test_matmul() {
    // same non-square case as kernels_test, then odd sizes for partial warps and blocks, then model shapes
    check_matmul("matmul 3x2", {1, 2, 3, 4, 5, 6}, {1, 0, -1}, 3, 2);

    std::mt19937 rng(42);
    const int shapes[][2] = {{37, 5}, {1, 33}, {288, 288}, {288, 768}, {768, 288}, {288, 32000}};
    for (const auto & shape: shapes) {
        const int n = shape[0];
        const int d = shape[1];
        char test[64];
        std::snprintf(test, sizeof(test), "matmul %dx%d", n, d);
        check_matmul(test, random_vector(rng, static_cast<size_t>(n) * d), random_vector(rng, static_cast<size_t>(n)), n, d);
    }
}

// o += w @ x in one launch must equal matmul_cuda into a temporary followed by add_cuda, bit for bit
void check_matmul_add(const char * name, int n, int d) {
    std::mt19937 rng(17);
    const std::vector<float> o_start = random_vector(rng, static_cast<size_t>(d));
    const DeviceVector x(random_vector(rng, static_cast<size_t>(n)));
    const DeviceVector w(random_vector(rng, static_cast<size_t>(d) * n));

    // nonzero starting values, so a kernel that overwrites o instead of adding into it fails
    const DeviceVector o_ref{o_start};
    const DeviceVector tmp{std::vector<float>(static_cast<size_t>(d))};
    matmul_cuda(tmp.span(), x.span(), w.span(), n, d);
    add_cuda(o_ref.span(), tmp.span());

    const DeviceVector o{o_start};
    matmul_add_cuda(o.span(), x.span(), w.span(), n, d);

    char test[64];
    std::snprintf(test, sizeof(test), "matmul_add %s", name);
    expect_equal(test, o.download(), o_ref.download());
}

void test_matmul_add() {
    // the two residual projections of a layer: wo (dim to dim) and w2 (hidden_dim to dim)
    check_matmul_add("wo 288x288", 288, 288);
    check_matmul_add("w2 768x288", 768, 288);
    // n off the warp size and d off the 8 rows per block, so partial warps and a partial block run
    check_matmul_add("37x5", 37, 5);
}

// the cache with row pos replaced by row
std::vector<float> with_row(std::vector<float> cache, const std::vector<float> & row, int pos) {
    std::copy(row.begin(), row.end(), cache.begin() + static_cast<std::ptrdiff_t>(pos) * static_cast<std::ptrdiff_t>(row.size()));
    return cache;
}

// the fused q, k, v projection must equal three matmul_cuda calls bit for bit: same rows, same order of additions;
// k and v land in row pos of the caches, the other rows keep their random values
void check_matmul_qkv(const char * name, int n, int q_dim, int kv_dim) {
    constexpr int seq_len = 8;
    std::mt19937 rng(16);
    // separate random weights per matrix, so swapped weights or outputs cannot pass
    const DeviceVector x (random_vector(rng, static_cast<size_t>(n)));
    const DeviceVector wq(random_vector(rng, static_cast<size_t>(q_dim)  * n));
    const DeviceVector wk(random_vector(rng, static_cast<size_t>(kv_dim) * n));
    const DeviceVector wv(random_vector(rng, static_cast<size_t>(kv_dim) * n));
    const std::vector<float> key   = random_vector(rng, static_cast<size_t>(seq_len) * kv_dim);
    const std::vector<float> value = random_vector(rng, static_cast<size_t>(seq_len) * kv_dim);

    const DeviceVector q_ref{std::vector<float>(static_cast<size_t>(q_dim))};
    const DeviceVector k_ref{std::vector<float>(static_cast<size_t>(kv_dim))};
    const DeviceVector v_ref{std::vector<float>(static_cast<size_t>(kv_dim))};
    matmul_cuda(q_ref.span(), x.span(), wq.span(), n, q_dim);
    matmul_cuda(k_ref.span(), x.span(), wk.span(), n, kv_dim);
    matmul_cuda(v_ref.span(), x.span(), wv.span(), n, kv_dim);

    const int positions[] = {0, 3, seq_len - 1};
    for (const int pos: positions) {
        const DeviceVector q{std::vector<float>(static_cast<size_t>(q_dim))};
        const DeviceVector key_dev{key};
        const DeviceVector value_dev{value};
        const DevicePos    pos_dev(pos);
        matmul_qkv_cuda(q.span(), key_dev.span(), value_dev.span(), x.span(), wq.span(), wk.span(), wv.span(), pos_dev.ptr(), n, q_dim, kv_dim);

        char test[64];
        std::snprintf(test, sizeof(test), "matmul_qkv %s pos %d q", name, pos);
        expect_equal(test, q.download(), q_ref.download());
        std::snprintf(test, sizeof(test), "matmul_qkv %s pos %d key", name, pos);
        expect_equal(test, key_dev.download(), with_row(key, k_ref.download(), pos));
        std::snprintf(test, sizeof(test), "matmul_qkv %s pos %d value", name, pos);
        expect_equal(test, value_dev.download(), with_row(value, v_ref.download(), pos));
    }
}

void test_matmul_qkv() {
    check_matmul_qkv("288", 288, 288, 288);
    // GQA, kv_dim below q_dim, and n off the warp size
    check_matmul_qkv("gqa", 40, 32, 16);
}

void test_rmsnorm() {
    std::mt19937 rng(1);
    // 4 is fewer elements than threads, 1000 is more, so each thread handles several
    const int sizes[] = {4, 288, 1000};
    // x of size 1e-3 makes mean(x^2) smaller than eps, so a wrong eps fails
    const float scales[] = {1.0f, 1e-3f};
    for (const int n: sizes) {
        for (const float scale: scales) {
            const std::vector<float> x = random_vector(rng, static_cast<size_t>(n), -scale, scale);
            const std::vector<float> w = random_vector(rng, static_cast<size_t>(n));
            std::vector<float> expected(x.size());
            rmsnorm(expected, x, w);

            const DeviceVector x_dev(x);
            const DeviceVector w_dev(w);
            const DeviceVector o_dev(std::vector<float>(x.size()));
            char test[64];
            std::snprintf(test, sizeof(test), "rmsnorm n=%d scale=%g", n, scale);
            rmsnorm_cuda(o_dev.span(), x_dev.span(), w_dev.span());
            expect_close(test, o_dev.download(), expected, tolerance_rmsnorm);

            // forward runs the final norm in place on state.x
            std::snprintf(test, sizeof(test), "rmsnorm in place n=%d scale=%g", n, scale);
            rmsnorm_cuda(x_dev.span(), x_dev.span(), w_dev.span());
            expect_close(test, x_dev.download(), expected, tolerance_rmsnorm);
        }
    }
}

void test_rope() {
    std::mt19937 rng(2);
    // {q_dim, kv_dim, head_dim, pos}: GQA (k shorter than q), the model shape, and q_dim 1280 so 640 pairs need 3 blocks
    const int cases[][4] = {{8, 4, 4, 1}, {8, 4, 4, 0}, {288, 288, 48, 37}, {288, 288, 48, 255}, {1280, 256, 64, 200}};
    for (const auto & cs: cases) {
        const int kv_dim = cs[1];
        const int pos    = cs[3];
        // a cache of pos + 2 rows, so rows before and after pos must stay as they are
        const std::vector<float> key = random_vector(rng, static_cast<size_t>(pos + 2) * kv_dim);
        std::vector<float> q = random_vector(rng, static_cast<size_t>(cs[0]));
        std::vector<float> k(key.begin() + static_cast<std::ptrdiff_t>(pos) * kv_dim, key.begin() + static_cast<std::ptrdiff_t>(pos + 1) * kv_dim);
        const DeviceVector q_dev(q);
        const DeviceVector key_dev(key);
        const DevicePos    pos_dev(pos);
        rope(q, k, pos, cs[2]);
        rope_cuda(q_dev.span(), key_dev.span(), pos_dev.ptr(), cs[2], kv_dim);

        char test[64];
        std::snprintf(test, sizeof(test), "rope q q_dim=%d pos=%d", cs[0], pos);
        expect_close(test, q_dev.download(), q, tolerance_rope);
        std::snprintf(test, sizeof(test), "rope key q_dim=%d pos=%d", cs[0], pos);
        expect_close(test, key_dev.download(), with_row(key, k, pos), tolerance_rope);
    }
}

void test_swiglu_add() {
    std::mt19937 rng(3);
    // 1000 = 3 * 256 + 232, so the last block is partly empty
    std::vector<float> gate = random_vector(rng, 1000);
    const std::vector<float> up = random_vector(rng, 1000);
    const DeviceVector gate_dev(gate);
    const DeviceVector up_dev(up);
    swiglu(gate, up);
    swiglu_cuda(gate_dev.span(), up_dev.span());
    expect_close("swiglu", gate_dev.download(), gate, tolerance_swiglu);

    std::vector<float> x = random_vector(rng, 1000);
    const DeviceVector x_dev(x);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] += up[i];
    }
    add_cuda(x_dev.span(), up_dev.span());
    // one rounding per element on both sides
    expect_equal("add", x_dev.download(), x);
}

struct AttentionCase {
    const char * name;
    int          n_heads;
    int          n_kv_heads;
    int          head_dim;
    int          seq_len;
    float        q_lo;
    float        q_hi;
    float        k_lo;
    float        k_hi;
    float        tolerance;
};

void check_attention(const AttentionCase & ac) {
    const int kv_dim = ac.n_kv_heads * ac.head_dim;
    std::mt19937 rng(4);
    const std::vector<float> q     = random_vector(rng, static_cast<size_t>(ac.n_heads) * ac.head_dim, ac.q_lo, ac.q_hi);
    const std::vector<float> key   = random_vector(rng, static_cast<size_t>(ac.seq_len) * kv_dim, ac.k_lo, ac.k_hi);
    const std::vector<float> value = random_vector(rng, static_cast<size_t>(ac.seq_len) * kv_dim);
    const DeviceVector q_dev(q);
    const DeviceVector key_dev(key);
    const DeviceVector value_dev(value);

    // rows past pos hold random data too, so reading beyond pos fails
    const int positions[] = {0, 1, ac.seq_len / 3, ac.seq_len - 1};
    for (const int pos: positions) {
        std::vector<float> xb(q.size());
        std::vector<float> att(static_cast<size_t>(ac.n_heads) * ac.seq_len);
        attention(xb, att, q, key, value, pos, ac.n_heads, ac.n_kv_heads, ac.seq_len);

        const DeviceVector xb_dev(std::vector<float>(xb.size()));
        const DeviceVector att_dev(std::vector<float>(att.size()));
        const DevicePos    pos_dev(pos);
        attention_cuda(xb_dev.span(), att_dev.span(), q_dev.span(), key_dev.span(), value_dev.span(), pos_dev.ptr(), ac.n_heads, ac.n_kv_heads, ac.seq_len);

        // only xb is compared, the GPU leaves att unnormalized
        char test[96];
        std::snprintf(test, sizeof(test), "attention %s pos %d", ac.name, pos);
        expect_close(test, xb_dev.download(), xb, ac.tolerance);
    }
}

void test_attention() {
    const AttentionCase cases[] = {
        // GQA, and seq_len above the block size so threads wrap over positions
        {"gqa",           4, 2,   8, 300, -1.0f,    1.0f,    -1.0f,  1.0f, tolerance_attention},
        // MQA, one kv head for all query heads
        {"mqa",           4, 1,  64,  64, -1.0f,    1.0f,    -1.0f,  1.0f, tolerance_attention},
        // head_dim above the block size, so threads wrap over the output dims
        {"head_dim 320",  2, 1, 320,  40, -1.0f,    1.0f,    -1.0f,  1.0f, tolerance_attention},
        // scores in the hundreds: exp overflows without the max subtraction
        {"large positive", 4, 2,  8, 300,  0.0f, 1000.0f,     0.0f,  1.0f, tolerance_attention},
        // all scores very negative: exp underflows to 0 unless the max starts at -inf
        {"large negative", 4, 2,  8, 300,  0.0f, 1000.0f,    -1.0f,  0.0f, tolerance_attention},
        {"large mixed",    4, 2,  8, 300, -1000.0f, 1000.0f, -1.0f,  1.0f, tolerance_attention},
    };
    for (const AttentionCase & ac: cases) {
        check_attention(ac);
    }
}

// runs the same matmul on the uploaded weights and on the mmap, a clearer failure than a forward mismatch
void test_model_upload(const Model & host, const Model & cuda) {
    if (cuda.device != DEVICE_TYPE_CUDA || cuda.blocks.size() != host.blocks.size()) {
        std::fprintf(stderr, "model upload: wrong device or block count\n");
        failures++;
        return;
    }

    const Config & c = host.config;
    std::mt19937 rng(7);
    const std::vector<float> x = random_vector(rng, static_cast<size_t>(c.dim));
    const DeviceVector x_dev(x);

    std::vector<float> expected(static_cast<size_t>(c.vocab_size));
    matmul(expected, x, host.wcls, c.dim, c.vocab_size);
    const DeviceVector o_dev(std::vector<float>(expected.size()));
    matmul_cuda(o_dev.span(), x_dev.span(), cuda.wcls, c.dim, c.vocab_size);
    expect_close("model upload wcls", o_dev.download(), expected, tolerance_matmul);

    // last block, so every per-layer offset before it must be right
    std::vector<float> expected_hb(static_cast<size_t>(c.hidden_dim));
    matmul(expected_hb, x, host.blocks.back()._w1, c.dim, c.hidden_dim);
    const DeviceVector hb_dev(std::vector<float>(expected_hb.size()));
    matmul_cuda(hb_dev.span(), x_dev.span(), cuda.blocks.back()._w1, c.dim, c.hidden_dim);
    expect_close("model upload last block w1", hb_dev.download(), expected_hb, tolerance_matmul);
}

int argmax(const std::vector<float> & v) {
    return static_cast<int>(std::distance(v.begin(), std::ranges::max_element(v)));
}

// feeds prompt, then the argmax of the GPU (or CPU) as the next token, through every position of the context
void check_forward(const char * name, const Model & host, const Model & cuda, const std::vector<int> & prompt, bool gpu_drives) {
    RunState state_host(host.config);
    RunState state_cuda(cuda.config, DEVICE_TYPE_CUDA);

    int token = prompt[0];
    for (int pos = 0; pos < host.config.seq_len; pos++) {
        const std::vector<float> & expected = forward(host, state_host, token, pos);
        const std::vector<float> & actual   = forward(cuda, state_cuda, token, pos);

        char test[96];
        std::snprintf(test, sizeof(test), "forward %s pos %d", name, pos);
        if (!expect_close(test, actual, expected, tolerance_forward)) {
            return;
        }
        // different picks are fine only on a near-tie, where both logits are within tolerance on the CPU
        const int top_host = argmax(expected);
        const int top_cuda = argmax(actual);
        const float gap = std::fabs(expected[top_host] - expected[top_cuda]) / std::max(1.0f, std::fabs(expected[top_host]));
        if (top_host != top_cuda && !(gap <= tolerance_forward)) {
            std::fprintf(stderr, "%s: argmax %d, expected %d\n", test, top_cuda, top_host);
            failures++;
            return;
        }
        if (pos + 1 < static_cast<int>(prompt.size())) {
            token = prompt[static_cast<size_t>(pos) + 1];
        } else {
            token = gpu_drives ? top_cuda : top_host;
        }
    }
}

void test_forward(const Model & host, const Model & cuda) {
    check_forward("bos cpu-driven", host, cuda, {1}, false);
    // first and last token ids, then the GPU picks every next token
    check_forward("edge tokens gpu-driven", host, cuda, {1, 0, cuda.config.vocab_size - 1, 500, 0}, true);
}

// a new sequence on a used state must match a fresh state, and repeated runs must match bit for bit
void test_state_reuse(const Model &, const Model & cuda) {
    std::mt19937 rng(8);
    std::uniform_int_distribution<int> dist(0, cuda.config.vocab_size - 1);
    constexpr int n = 40;
    std::vector<int> seq_a(n);
    std::vector<int> seq_b(n);
    for (int i = 0; i < n; i++) {
        seq_a[i] = dist(rng);
        seq_b[i] = dist(rng);
    }

    RunState reused(cuda.config, DEVICE_TYPE_CUDA);
    for (int pos = 0; pos < n; pos++) {
        forward(cuda, reused, seq_a[pos], pos);
    }
    std::vector<std::vector<float>> logits_reused;
    for (int pos = 0; pos < n; pos++) {
        logits_reused.push_back(forward(cuda, reused, seq_b[pos], pos));
    }

    for (int run = 0; run < 2; run++) {
        RunState fresh(cuda.config, DEVICE_TYPE_CUDA);
        for (int pos = 0; pos < n; pos++) {
            char test[64];
            std::snprintf(test, sizeof(test), "%s pos %d", run == 0 ? "state reuse" : "determinism", pos);
            if (!expect_equal(test, forward(cuda, fresh, seq_b[pos], pos), logits_reused[static_cast<size_t>(pos)])) {
                break;
            }
        }
    }
}

// leaks are reported by make CUDA=1 sanitize (memcheck --leak-check full), this checks that repeated setup works
void test_create_destroy(const Model & host, const Model &) {
    for (int i = 0; i < 20; i++) {
        const Model cuda(host, DEVICE_TYPE_CUDA);
        RunState state(cuda.config, DEVICE_TYPE_CUDA);
        const std::vector<float> & logits = forward(cuda, state, 1, 0);
        if (!std::isfinite(logits[0])) {
            std::fprintf(stderr, "create/destroy %d: logits not finite\n", i);
            failures++;
            return;
        }
    }
}

// llama2.c layout: header, embeddings, per-layer weights grouped by type, final norm, legacy rope tables, wcls
struct SyntheticCheckpoint {
    std::vector<float> rms_final;
    std::vector<float> wcls;
};

void append(std::vector<float> & file, const std::vector<float> & v) {
    file.insert(file.end(), v.begin(), v.end());
}

SyntheticCheckpoint write_checkpoint(const char * path, const Config & c) {
    std::mt19937 rng(9);
    const size_t dim        = c.dim;
    const size_t hidden_dim = c.hidden_dim;
    const size_t n_layers   = c.n_layers;
    const size_t head_dim   = dim / c.n_heads;
    const size_t q_dim      = c.n_heads * head_dim;
    const size_t kv_dim     = c.n_kv_heads * head_dim;
    const size_t vocab_size = c.vocab_size;

    SyntheticCheckpoint ck;
    std::vector<float> file;
    append(file, random_vector(rng, vocab_size * dim));
    append(file, random_vector(rng, n_layers * dim, 0.5f, 1.5f));
    append(file, random_vector(rng, n_layers * dim * q_dim,  -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * dim * kv_dim, -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * dim * kv_dim, -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * q_dim * dim,  -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * dim, 0.5f, 1.5f));
    append(file, random_vector(rng, n_layers * dim * hidden_dim, -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * hidden_dim * dim, -0.3f, 0.3f));
    append(file, random_vector(rng, n_layers * dim * hidden_dim, -0.3f, 0.3f));
    ck.rms_final = random_vector(rng, dim, 0.5f, 1.5f);
    append(file, ck.rms_final);
    append(file, std::vector<float>(static_cast<size_t>(c.seq_len) * head_dim, 0.0f));
    ck.wcls = random_vector(rng, vocab_size * dim);
    append(file, ck.wcls);

    // negative vocab_size marks wcls as not shared with the embedding table
    Config header = c;
    header.vocab_size = -c.vocab_size;
    FILE * f = std::fopen(path, "wb");
    std::fwrite(&header, sizeof(header), 1, f);
    std::fwrite(file.data(), sizeof(float), file.size(), f);
    std::fclose(f);
    return ck;
}

// the shapes stories15M cannot reach: GQA, unshared wcls, dims off the warp size, context above the block size
void test_synthetic_model() {
    const Config c = {40, 100, 2, 4, 2, 301, 300};
    char path[] = "/tmp/bllama_cuda_test_XXXXXX";
    const int fd = mkstemp(path);
    if (fd == -1) {
        std::fprintf(stderr, "synthetic model: mkstemp failed\n");
        failures++;
        return;
    }
    close(fd);
    const SyntheticCheckpoint ck = write_checkpoint(path, c);

    {
        const Model host(path);
        // checks the CPU loader against the file, a bug shared with the GPU would hide in a CPU/GPU comparison
        if (host.wcls.data() == host.token_embedding_table.data()) {
            std::fprintf(stderr, "synthetic model: wcls shares the embedding table\n");
            failures++;
        }
        expect_equal("synthetic model wcls offset", host.wcls, ck.wcls);
        expect_equal("synthetic model rms_final offset", host.rms_final_weight, ck.rms_final);

        const Model cuda(host, DEVICE_TYPE_CUDA);
        if (cuda.wcls.data() == cuda.token_embedding_table.data()) {
            std::fprintf(stderr, "synthetic model: uploaded wcls shares the embedding table\n");
            failures++;
        }
        check_forward("synthetic gqa", host, cuda, {1, 0, c.vocab_size - 1}, true);
    }
    unlink(path);
}

// sampled token read back from scratch[0]
int read_token(const DeviceVector & scratch) {
    float bits = 0.0f;
    device_copy_from_cuda(&bits, scratch.data, 1);
    int token = 0;
    std::memcpy(&token, &bits, sizeof(token));
    return token;
}

// runs sample_cuda on logits with the given block count and returns the token
int sample_on_gpu(const DeviceVector & logits, float temperature, float r, int n_blocks) {
    // zero-filled, so the blocks-done counter starts at 0
    const DeviceVector partials(std::vector<float>(2 * sample_blocks_max));
    const DeviceVector scratch(std::vector<float>(2 + sample_blocks_max));
    const std::span<int> scratch_ints(reinterpret_cast<int *>(scratch.data), scratch.size);
    sample_cuda(logits.span(), temperature, r, n_blocks, partials.span(), scratch_ints);
    return read_token(scratch);
}

// float64 cdf of softmax(logits / temperature), to tell a real mismatch from one at a bucket edge
std::vector<double> softmax_cdf(const std::vector<float> & logits, float temperature) {
    double max = -INFINITY;
    for (const float l: logits) {
        max = std::max(max, static_cast<double>(l) / temperature);
    }
    std::vector<double> cdf(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        sum += std::exp(static_cast<double>(logits[i]) / temperature - max);
        cdf[i] = sum;
    }
    for (double & c: cdf) {
        c /= sum;
    }
    return cdf;
}

// the reference pick: first token whose float64 cdf passes r, the last one if rounding leaves r past the end
int exact_pick(const std::vector<double> & cdf, float r) {
    const size_t i = static_cast<size_t>(std::upper_bound(cdf.begin(), cdf.end(), static_cast<double>(r)) - cdf.begin());
    return static_cast<int>(std::min(i, cdf.size() - 1));
}

// a pick may differ from the reference only when r sits within tolerance of every edge between them
bool same_or_edge(int pick, int reference, float r, const std::vector<double> & cdf, float tolerance) {
    if (pick == reference) {
        return true;
    }
    const int lo = std::min(pick, reference);
    const int hi = std::max(pick, reference);
    for (int i = lo; i < hi; i++) {
        if (std::fabs(cdf[static_cast<size_t>(i)] - r) > tolerance) {
            return false;
        }
    }
    return true;
}

const int sample_block_counts[] = {1, 3, 8, 24, sample_blocks_max};

void check_argmax(const char * name, const std::vector<float> & logits) {
    const DeviceVector logits_dev(logits);
    std::vector<float> copy = logits;
    const int expected = Sampler(static_cast<int>(logits.size()), 0.0f, 0).sample_argmax(copy);
    for (const int n_blocks: sample_block_counts) {
        const int actual = sample_on_gpu(logits_dev, 0.0f, 0.0f, n_blocks);
        if (actual != expected) {
            std::fprintf(stderr, "sample argmax %s blocks %d: %d, expected %d\n", name, n_blocks, actual, expected);
            failures++;
        }
    }
}

void test_sample_argmax() {
    std::mt19937 rng(10);
    std::vector<float> logits = random_vector(rng, 32000, -5.0f, 5.0f);
    check_argmax("random", logits);

    std::vector<float> first = logits;
    first[0] = 10.0f;
    check_argmax("max at 0", first);

    std::vector<float> last = logits;
    last.back() = 10.0f;
    check_argmax("max at last", last);

    // equal maxima in different chunks, the lower index must win like the CPU
    std::vector<float> ties = logits;
    ties[5]     = 10.0f;
    ties[31000] = 10.0f;
    check_argmax("ties", ties);

    // neighbors, so the tie is settled inside one warp
    std::vector<float> ties_warp = logits;
    ties_warp[5] = 10.0f;
    ties_warp[6] = 10.0f;
    check_argmax("ties in a warp", ties_warp);

    // 1024 apart, so one thread meets both in its strided loop when the block covers them
    std::vector<float> ties_thread = logits;
    ties_thread[5]    = 10.0f;
    ties_thread[1029] = 10.0f;
    check_argmax("ties in a thread", ties_thread);

    std::vector<float> ties_three = logits;
    ties_three[100]   = 10.0f;
    ties_three[101]   = 10.0f;
    ties_three[30000] = 10.0f;
    check_argmax("three-way tie", ties_three);

    std::vector<float> masked(32000, -INFINITY);
    masked[20000] = -3.0f;
    check_argmax("masked", masked);

    // fewer logits than blocks, so most blocks get an empty chunk
    check_argmax("n=5", {0.5f, -1.0f, 2.5f, 2.5f, 1.0f});
}

void check_sampling(const char * name, const std::vector<float> & logits, float temperature, int n_draws) {
    const DeviceVector logits_dev(logits);
    const std::vector<double> cdf = softmax_cdf(logits, temperature);
    for (const int n_blocks: sample_block_counts) {
        // same seed: cpu draws r inside sample(), draws gets the same r for the GPU and the reference
        Sampler cpu(static_cast<int>(logits.size()), temperature, 77);
        Sampler draws(static_cast<int>(logits.size()), temperature, 77);
        int gpu_at_edge = 0;
        int cpu_at_edge = 0;
        for (int d = 0; d < n_draws; d++) {
            std::vector<float> copy = logits;
            const int   cpu_pick = cpu.sample(copy);
            const float r        = draws.draw();
            const int   expected = exact_pick(cdf, r);
            const int   actual   = sample_on_gpu(logits_dev, temperature, r, n_blocks);
            if (!same_or_edge(actual, expected, r, cdf, tolerance_sample_edge)) {
                std::fprintf(stderr, "sample %s T=%g blocks %d draw %d: %d, exact %d (r=%.7f)\n", name, temperature, n_blocks, d, actual, expected, r);
                failures++;
                return;
            }
            gpu_at_edge += actual != expected;
            // the CPU float32 cdf is less exact, so it only goes in the report
            cpu_at_edge += cpu_pick != expected;
        }
        if (report) {
            std::fprintf(stderr, "sample %-10s T=%-4g blocks %-3d %d draws, differ from exact: gpu %d, cpu %d\n", name, temperature, n_blocks, n_draws, gpu_at_edge, cpu_at_edge);
        }
    }
}

void test_sample_temperature() {
    std::mt19937 rng(11);
    const std::vector<float> logits = random_vector(rng, 32000, -5.0f, 5.0f);
    const float temperatures[] = {0.5f, 1.0f, 2.0f};
    for (const float t: temperatures) {
        check_sampling("random", logits, t, 300);
    }

    // a few tokens hold all the mass, so most chunks and blocks have none
    std::vector<float> masked(32000, -INFINITY);
    masked[10]    = 1.0f;
    masked[20000] = 2.0f;
    masked[31999] = 0.5f;
    check_sampling("masked", masked, 1.0f, 300);

    // one token much likelier than the rest, like a confident model
    std::vector<float> peaked = logits;
    peaked[12345] = 30.0f;
    check_sampling("peaked", peaked, 1.0f, 100);
}

// r just under 1 must stay in range, the CPU falls back to the last index when rounding leaves the cdf below r
void test_sample_edges() {
    std::mt19937 rng(12);
    const std::vector<float> logits = random_vector(rng, 32000, -5.0f, 5.0f);
    const DeviceVector logits_dev(logits);
    const float r_values[] = {0.0f, std::nextafter(1.0f, 0.0f)};
    for (const float r: r_values) {
        for (const int n_blocks: sample_block_counts) {
            const int token = sample_on_gpu(logits_dev, 1.0f, r, n_blocks);
            const int edge  = r == 0.0f ? 0 : static_cast<int>(logits.size()) - 1;
            // r = 0 lands in the first bucket, r near 1 in the last one
            if (token != edge) {
                std::fprintf(stderr, "sample edge r=%.8f blocks %d: %d, expected %d\n", r, n_blocks, token, edge);
                failures++;
            }
        }
    }
}

// with no mass at all the target is past every block, the pick falls back to the last index like the CPU
void test_sample_no_mass() {
    const int sizes[] = {1000, 32000};
    for (const int n: sizes) {
        const DeviceVector masked(std::vector<float>(static_cast<size_t>(n), -INFINITY));
        std::vector<float> copy(static_cast<size_t>(n), -INFINITY);
        const int expected = Sampler(n, 1.0f, 0).sample(copy);
        for (const int n_blocks: sample_block_counts) {
            const int actual = sample_on_gpu(masked, 1.0f, 0.5f, n_blocks);
            if (actual != expected || actual != n - 1) {
                std::fprintf(stderr, "sample no mass n=%d blocks %d: %d, expected %d (cpu %d)\n", n, n_blocks, actual, n - 1, expected);
                failures++;
            }
        }
    }
}

// r within 4 float steps of exact bucket edges, where rounding decides the pick: a far pick means the
// thread ranges in sample_kernel left a gap; one pair of buffers is reused, so each call must reset the counter
void test_sample_edge_sweep() {
    std::mt19937 rng(13);
    const std::vector<float>  logits = random_vector(rng, 32000, -5.0f, 5.0f);
    const std::vector<double> cdf    = softmax_cdf(logits, 1.0f);
    const DeviceVector logits_dev(logits);
    const DeviceVector partials(std::vector<float>(2 * sample_blocks_max));
    const DeviceVector scratch(std::vector<float>(2 + sample_blocks_max));
    const std::span<int> scratch_ints(reinterpret_cast<int *>(scratch.data), scratch.size);
    std::uniform_int_distribution<int> edge(0, static_cast<int>(logits.size()) - 2);

    const int block_counts[] = {1, 8, sample_blocks_max};
    for (const int n_blocks: block_counts) {
        for (int e = 0; e < 500; e++) {
            float r = static_cast<float>(cdf[static_cast<size_t>(edge(rng))]);
            for (int step = 0; step < 4; step++) {
                r = std::nextafter(r, 0.0f);
            }
            for (int step = 0; step < 9 && r < 1.0f; step++, r = std::nextafter(r, 2.0f)) {
                sample_cuda(logits_dev.span(), 1.0f, r, n_blocks, partials.span(), scratch_ints);
                const int actual = read_token(scratch);
                const int exact  = exact_pick(cdf, r);
                if (!same_or_edge(actual, exact, r, cdf, tolerance_sample_edge)) {
                    std::fprintf(stderr, "sample edge sweep blocks %d: r=%.9f gives %d, exact %d\n", n_blocks, r, actual, exact);
                    failures++;
                    return;
                }
            }
        }
    }
}

// NaN logits are read as -inf: never picked, and the token stays in range even when every logit is NaN
void test_sample_nan() {
    constexpr int n   = 32000;
    const float   nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(14);
    for (const int n_blocks: sample_block_counts) {
        // all NaN: argmax ties among -inf go to the lowest index, sampling falls back to the last one like all -inf
        const DeviceVector all_nan(std::vector<float>(n, nan));
        const int greedy  = sample_on_gpu(all_nan, 0.0f, 0.0f, n_blocks);
        const int sampled = sample_on_gpu(all_nan, 1.0f, 0.5f, n_blocks);
        if (greedy != 0 || sampled != n - 1) {
            std::fprintf(stderr, "sample nan blocks %d: all NaN gives %d (T=0) and %d (T=1), expected 0 and %d\n", n_blocks, greedy, sampled, n - 1);
            failures++;
        }

        // NaN at index 0 and scattered elsewhere: argmax finds the real maximum, sampling matches the finite logits
        std::vector<float> logits = random_vector(rng, n, -5.0f, 5.0f);
        std::vector<float> finite = logits;
        for (int i = 0; i < n; i += 97) {
            logits[static_cast<size_t>(i)] = nan;
            finite[static_cast<size_t>(i)] = -INFINITY;
        }
        const DeviceVector logits_dev(logits);
        std::vector<float> copy = finite;
        const int expected_greedy = Sampler(n, 0.0f, 0).sample_argmax(copy);
        if (sample_on_gpu(logits_dev, 0.0f, 0.0f, n_blocks) != expected_greedy) {
            std::fprintf(stderr, "sample nan blocks %d: argmax with NaN entries is not %d\n", n_blocks, expected_greedy);
            failures++;
        }
        const std::vector<double> cdf = softmax_cdf(finite, 1.0f);
        Sampler draws(n, 1.0f, 15);
        for (int d = 0; d < 200; d++) {
            const float r      = draws.draw();
            const int   actual = sample_on_gpu(logits_dev, 1.0f, r, n_blocks);
            if (actual < 0 || actual >= n || std::isnan(logits[static_cast<size_t>(actual)]) || !same_or_edge(actual, exact_pick(cdf, r), r, cdf, tolerance_sample_edge)) {
                std::fprintf(stderr, "sample nan blocks %d: r=%.7f gives %d, exact %d\n", n_blocks, r, actual, exact_pick(cdf, r));
                failures++;
                break;
            }
        }
    }
}

// greedy generation with GPU sampling follows the CPU, apart from near-ties
void test_sample_next(const Model & host, const Model & cuda) {
    RunState state_host(host.config);
    RunState state_cuda(cuda.config, DEVICE_TYPE_CUDA);
    Sampler sampler_host(host.config.vocab_size, 0.0f, 0);
    Sampler sampler_cuda(cuda.config.vocab_size, 0.0f, 0);

    int token = 1;
    for (int pos = 0; pos < host.config.seq_len; pos++) {
        forward_queue(host, state_host, token, pos);
        forward_queue(cuda, state_cuda, token, pos);
        const std::vector<float> logits = state_host.logits;
        const int expected = sample_next(state_host, sampler_host);
        const int actual   = sample_next(state_cuda, sampler_cuda);
        const float gap = std::fabs(logits[static_cast<size_t>(expected)] - logits[static_cast<size_t>(actual)]) / std::max(1.0f, std::fabs(logits[static_cast<size_t>(expected)]));
        if (actual != expected && !(gap <= tolerance_forward)) {
            std::fprintf(stderr, "sample_next pos %d: %d, expected %d\n", pos, actual, expected);
            failures++;
            return;
        }
        token = actual;
    }
}

// T = 1 through the production path, forward_queue + sample_next, with both backends fed the same tokens:
// each GPU pick must match the exact pick for the r its sampler drew, and both samplers must draw in step
void test_sample_next_temperature(const Model & host, const Model & cuda) {
    const int      n = cuda.config.vocab_size;
    const uint64_t seeds[] = {1, 2, 3};
    for (const uint64_t seed: seeds) {
        RunState state_host(host.config);
        RunState state_cuda(cuda.config, DEVICE_TYPE_CUDA);
        Sampler sampler_host(n, 1.0f, seed);
        Sampler sampler_cuda(n, 1.0f, seed);
        // a third sampler with the same seed replays the r values the other two draw
        Sampler sampler_ref(n, 1.0f, seed);
        std::vector<float> logits(static_cast<size_t>(n));

        int token = 1;
        for (int pos = 0; pos < cuda.config.seq_len; pos++) {
            forward_queue(host, state_host, token, pos);
            forward_queue(cuda, state_cuda, token, pos);
            // the GPU samples its own logits, so the reference pick is built from those
            device_copy_from_cuda(logits.data(), state_cuda.logits_device.data(), logits.size());
            const std::vector<double> cdf = softmax_cdf(logits, 1.0f);

            const float r      = sampler_ref.draw();
            const int   actual = sample_next(state_cuda, sampler_cuda);
            sample_next(state_host, sampler_host);
            if (actual < 0 || actual >= n || !same_or_edge(actual, exact_pick(cdf, r), r, cdf, tolerance_sample_edge)) {
                std::fprintf(stderr, "sample_next T=1 seed %d pos %d: %d, exact %d (r=%.7f)\n", static_cast<int>(seed), pos, actual, exact_pick(cdf, r), r);
                failures++;
                return;
            }
            token = actual;
        }
        // one draw per token on both paths, so the streams end in the same place
        const float next_ref = sampler_ref.draw();
        if (sampler_cuda.draw() != next_ref || sampler_host.draw() != next_ref) {
            std::fprintf(stderr, "sample_next T=1 seed %d: samplers drew a different number of times\n", static_cast<int>(seed));
            failures++;
        }
    }
}


// the embedding row of the token in ring slot pos % token_ring_size, bit for bit: both slots, first and last row
void test_embed() {
    constexpr int vocab    = 1000;
    constexpr int dim      = 288;
    constexpr int sentinel = 2;
    std::mt19937 rng(18);
    const std::vector<float> table = random_vector(rng, static_cast<size_t>(vocab) * dim);
    const DeviceVector table_dev(table);
    const DeviceVector ring{std::vector<float>(token_ring_size)};

    const int tokens[] = {0, 1, 500, vocab - 1};
    for (int pos = 0; pos < 4; pos++) {
        const int token = tokens[pos];
        // the other slot holds a different token, so reading the wrong slot fails
        write_int(ring.data + pos % token_ring_size,       token);
        write_int(ring.data + (pos + 1) % token_ring_size, sentinel);
        const DeviceVector x{std::vector<float>(dim)};
        const DevicePos    pos_dev(pos);
        embed_cuda(x.span(), table_dev.span(), int_span(ring).data(), pos_dev.ptr(), dim);

        const std::vector<float> expected(table.begin() + static_cast<std::ptrdiff_t>(token) * dim, table.begin() + static_cast<std::ptrdiff_t>(token + 1) * dim);
        char test[64];
        std::snprintf(test, sizeof(test), "embed pos %d token %d", pos, token);
        expect_equal(test, x.download(), expected);
    }
}

// sample_queue_cuda + token_result_cuda pick like the sampler, and the two ring slots hold separate tokens:
// both slots are queued before either is read
void test_sample_queue() {
    // a small config, only the logits and sampling buffers of the state are used
    const Config c = {40, 100, 2, 4, 2, 301, 300};
    RunState state(c, DEVICE_TYPE_CUDA);
    std::mt19937 rng(19);
    const std::vector<float> logits = random_vector(rng, static_cast<size_t>(c.vocab_size), -5.0f, 5.0f);
    device_copy_to_cuda(state.logits_device.data(), logits.data(), logits.size());
    std::vector<float> copy = logits;
    const int greedy = Sampler(c.vocab_size, 0.0f, 0).sample_argmax(copy);
    const std::vector<double> cdf = softmax_cdf(logits, 1.0f);

    Sampler draws(c.vocab_size, 1.0f, 20);
    for (int round = 0; round < 10; round++) {
        const float r0 = draws.draw();
        const float r1 = draws.draw();
        // reused slots across rounds, so stale results from the last round would show
        sample_queue_cuda(state, 1.0f, r0, 0);
        sample_queue_cuda(state, 0.0f, 0.0f, 1);
        const int sampled = token_result_cuda(state, 0);
        const int argmax  = token_result_cuda(state, 1);
        if (argmax != greedy || !same_or_edge(sampled, exact_pick(cdf, r0), r0, cdf, tolerance_sample_edge)) {
            std::fprintf(stderr, "sample_queue round %d: slot 0 gives %d (exact %d), slot 1 gives %d (argmax %d)\n", round, sampled, exact_pick(cdf, r0), argmax, greedy);
            failures++;
            return;
        }
        sample_queue_cuda(state, 1.0f, r1, 1);
        if (!same_or_edge(token_result_cuda(state, 1), exact_pick(cdf, r1), r1, cdf, tolerance_sample_edge)) {
            std::fprintf(stderr, "sample_queue round %d: slot 1 resampled wrong\n", round);
            failures++;
            return;
        }
    }
}

// overlap scheduling must give exactly the tokens of the one-at-a-time loop (forward_queue + sample_next):
// same kernels in the same order and the same random draws, only the waiting moves
void check_generate(const char * name, const Model & cuda, float temperature, int n_prompt) {
    const Config & c = cuda.config;
    std::mt19937 rng(21);
    std::uniform_int_distribution<int> dist(0, c.vocab_size - 1);
    std::vector<int> prompt = {1};
    while (static_cast<int>(prompt.size()) < n_prompt) {
        prompt.push_back(dist(rng));
    }

    // reference: blocking prefill, then one token at a time
    std::vector<int> expected;
    {
        RunState state(c, DEVICE_TYPE_CUDA);
        Sampler sampler(c.vocab_size, temperature, 22);
        for (int pos = 0; pos + 1 < n_prompt; pos++) {
            forward(cuda, state, prompt[static_cast<size_t>(pos)], pos);
        }
        int token = prompt.back();
        for (int pos = n_prompt - 1; pos + 1 < c.seq_len; pos++) {
            forward_queue(cuda, state, token, pos);
            token = sample_next(state, sampler);
            expected.push_back(token);
        }
    }

    // overlap scheduling: queue pos + 1 before reading the token of pos
    std::vector<int> actual;
    {
        RunState state(c, DEVICE_TYPE_CUDA);
        Sampler sampler(c.vocab_size, temperature, 22);
        for (int pos = 0; pos + 1 < n_prompt; pos++) {
            forward(cuda, state, prompt[static_cast<size_t>(pos)], pos);
        }
        generate_start(cuda, state, sampler, n_prompt - 1, prompt.back());
        generate_queue(cuda, state, sampler, n_prompt - 1);
        for (int pos = n_prompt; pos < c.seq_len; pos++) {
            if (pos + 1 < c.seq_len) {
                generate_queue(cuda, state, sampler, pos);
            }
            actual.push_back(generate_result(state, pos));
        }
    }

    for (size_t i = 0; i < expected.size(); i++) {
        if (i >= actual.size() || actual[i] != expected[i]) {
            std::fprintf(stderr, "generate %s pos %d: %d, expected %d\n", name, n_prompt + static_cast<int>(i), i < actual.size() ? actual[i] : -1, expected[i]);
            failures++;
            return;
        }
    }
}

void test_generate(const Model &, const Model & cuda) {
    check_generate("greedy no prefill", cuda, 0.0f, 1);
    check_generate("greedy prefill 9",  cuda, 0.0f, 9);
    check_generate("T=1 no prefill",    cuda, 1.0f, 1);
    check_generate("T=1 prefill 9",     cuda, 1.0f, 9);
}


// sample_pos_cuda picks like sample_cuda with r = draws[pos], writes only the next ring slot and advances pos by one;
// scratch and partials are reused across calls, so a blocks-done counter that is not reset shows
void test_sample_pos() {
    constexpr int n         = 301;
    constexpr int n_draws   = 10;
    constexpr int sentinel  = -7;
    std::mt19937 rng(34);
    const DeviceVector logits(random_vector(rng, n, -5.0f, 5.0f));
    const std::vector<float> draws = random_vector(rng, n_draws, 0.0f, 1.0f);
    const DeviceVector draws_dev(draws);
    const DeviceVector partials{std::vector<float>(2 * sample_blocks_max)};
    const DeviceVector scratch{std::vector<float>(2 + sample_blocks_max)};
    const DeviceVector ring{std::vector<float>(token_ring_size)};
    const DeviceVector pos_dev{std::vector<float>(1)};

    const float temperatures[] = {0.0f, 1.0f};
    const int   block_counts[] = {1, 8, sample_blocks_max};
    for (const float temperature: temperatures) {
        for (const int n_blocks: block_counts) {
            for (int pos = 0; pos < n_draws; pos++) {
                const int slot_out   = (pos + 1) % token_ring_size;
                const int slot_other = pos % token_ring_size;
                write_int(ring.data,     sentinel);
                write_int(ring.data + 1, sentinel);
                write_int(pos_dev.data, pos);
                sample_pos_cuda(logits.span(), temperature, draws_dev.span(), int_span(pos_dev).data(), n_blocks, partials.span(), int_span(scratch), int_span(ring));

                const int expected = sample_on_gpu(logits, temperature, temperature == 0.0f ? 0.0f : draws[static_cast<size_t>(pos)], n_blocks);
                const int actual   = read_int(ring.data + slot_out);
                const int other    = read_int(ring.data + slot_other);
                const int pos_next = read_int(pos_dev.data);
                if (actual != expected || other != sentinel || pos_next != pos + 1) {
                    std::fprintf(stderr, "sample_pos T=%g blocks %d pos %d: token %d (expected %d), other slot %d (expected %d), pos after %d (expected %d)\n", temperature, n_blocks, pos, actual, expected, other, sentinel, pos_next, pos + 1);
                    failures++;
                    return;
                }
            }
        }
    }
}

// the tokens of one sequence: prompt, then n_positions - n_prompt generated tokens
std::vector<int> make_prompt(const Config & c, int n_prompt) {
    std::mt19937 rng(21);
    std::uniform_int_distribution<int> dist(0, c.vocab_size - 1);
    std::vector<int> prompt = {1};
    while (static_cast<int>(prompt.size()) < n_prompt) {
        prompt.push_back(dist(rng));
    }
    return prompt;
}

// blocking prefill, then forward_queue + sample_next one token at a time on state, which may be used
std::vector<int> generate_blocking(const Model & cuda, RunState & state, const std::vector<int> & prompt, float temperature, int n_positions) {
    Sampler sampler(cuda.config.vocab_size, temperature, 22);
    const int n_prompt = static_cast<int>(prompt.size());
    for (int pos = 0; pos + 1 < n_prompt; pos++) {
        forward(cuda, state, prompt[static_cast<size_t>(pos)], pos);
    }
    std::vector<int> tokens;
    int token = prompt.back();
    for (int pos = n_prompt - 1; pos + 1 < n_positions; pos++) {
        forward_queue(cuda, state, token, pos);
        token = sample_next(state, sampler);
        tokens.push_back(token);
    }
    return tokens;
}

// reference: generate_blocking on a fresh state
std::vector<int> generate_reference(const Model & cuda, const std::vector<int> & prompt, float temperature, int n_positions) {
    RunState state(cuda.config, DEVICE_TYPE_CUDA);
    return generate_blocking(cuda, state, prompt, temperature, n_positions);
}

// the same sequence through token_graph_start_cuda + token_graph_queue_cuda + token_result_cuda on state, which may be used;
// returns false and counts a failure when pos_device does not end one past the last queued pos
bool generate_graph(const Model & cuda, RunState & state, const std::vector<int> & prompt, float temperature, int n_positions, std::vector<int> & tokens) {
    const Config & c = cuda.config;
    Sampler sampler(c.vocab_size, temperature, 22);
    const int n_prompt = static_cast<int>(prompt.size());
    for (int pos = 0; pos + 1 < n_prompt; pos++) {
        forward(cuda, state, prompt[static_cast<size_t>(pos)], pos);
    }
    // r for each pos in the order the reference draws them, none at temperature 0
    std::vector<float> draws(static_cast<size_t>(c.seq_len), 0.0f);
    if (temperature != 0.0f) {
        for (int pos = n_prompt - 1; pos < c.seq_len; pos++) {
            draws[static_cast<size_t>(pos)] = sampler.draw();
        }
    }

    tokens.clear();
    token_graph_start_cuda(cuda, state, temperature, draws, n_prompt - 1, prompt.back());
    token_graph_queue_cuda(state, n_prompt % token_ring_size);
    for (int pos = n_prompt; pos < n_positions; pos++) {
        if (pos + 1 < n_positions) {
            token_graph_queue_cuda(state, (pos + 1) % token_ring_size);
        }
        tokens.push_back(token_result_cuda(state, pos % token_ring_size));
    }

    const int pos_end = read_int(reinterpret_cast<const float *>(state.pos_device.data()));
    if (pos_end != n_positions - 1) {
        std::fprintf(stderr, "token graph: pos_device ends at %d, expected %d\n", pos_end, n_positions - 1);
        failures++;
        return false;
    }
    return true;
}

bool expect_tokens(const char * test, int n_prompt, const std::vector<int> & actual, const std::vector<int> & expected) {
    for (size_t i = 0; i < expected.size(); i++) {
        if (i >= actual.size() || actual[i] != expected[i]) {
            std::fprintf(stderr, "%s pos %d: %d, expected %d\n", test, n_prompt + static_cast<int>(i), i < actual.size() ? actual[i] : -1, expected[i]);
            failures++;
            return false;
        }
    }
    return true;
}

// graph replays must give exactly the tokens of the one-at-a-time loop: same kernels, same order, same r
void check_token_graph(const char * name, const Model & cuda, float temperature, int n_prompt, int n_positions) {
    const std::vector<int> prompt   = make_prompt(cuda.config, n_prompt);
    const std::vector<int> expected = generate_reference(cuda, prompt, temperature, n_positions);
    RunState state(cuda.config, DEVICE_TYPE_CUDA);
    std::vector<int> actual;
    if (generate_graph(cuda, state, prompt, temperature, n_positions, actual)) {
        expect_tokens(name, n_prompt, actual, expected);
    }
}

// the token graph on a tiny GQA model written to /tmp, fast enough for the unit tier
void test_token_graph_synthetic() {
    const Config c = {40, 100, 2, 4, 2, 301, 64};
    char path[] = "/tmp/bllama_cuda_test_XXXXXX";
    const int fd = mkstemp(path);
    if (fd == -1) {
        std::fprintf(stderr, "token graph synthetic: mkstemp failed\n");
        failures++;
        return;
    }
    close(fd);
    write_checkpoint(path, c);
    {
        const Model host(path);
        const Model cuda(host, DEVICE_TYPE_CUDA);
        check_token_graph("token graph synthetic greedy",   cuda, 0.0f, 1, c.seq_len);
        check_token_graph("token graph synthetic T=1",      cuda, 1.0f, 5, c.seq_len);
        check_token_graph("token graph synthetic short",    cuda, 1.0f, 3, 6);
    }
    unlink(path);
}

void test_token_graph(const Model &, const Model & cuda) {
    const int seq_len = cuda.config.seq_len;
    check_token_graph("token graph greedy no prefill", cuda, 0.0f, 1, seq_len);
    check_token_graph("token graph greedy prefill 9",  cuda, 0.0f, 9, seq_len);
    check_token_graph("token graph T=1 no prefill",    cuda, 1.0f, 1, seq_len);
    check_token_graph("token graph T=1 prefill 9",     cuda, 1.0f, 9, seq_len);
}

// one state goes through T = 0, T = 1, T = 0 and then a second model; each run must match a fresh reference,
// so a graph kept from the last capture (old temperature or old weights) fails
void test_token_graph_recapture(const Model & host, const Model & cuda) {
    constexpr int n_positions = 40;
    RunState state(cuda.config, DEVICE_TYPE_CUDA);
    std::vector<int> actual;

    const float temperatures[] = {0.0f, 1.0f, 0.0f};
    for (const float temperature: temperatures) {
        const std::vector<int> prompt = make_prompt(cuda.config, 5);
        char test[64];
        std::snprintf(test, sizeof(test), "token graph recapture T=%g", temperature);
        if (!generate_graph(cuda, state, prompt, temperature, n_positions, actual) || !expect_tokens(test, 5, actual, generate_reference(cuda, prompt, temperature, n_positions))) {
            return;
        }
    }

    // same weights with the final norm negated, so the logits flip and greedy picks change
    const Model other(host, DEVICE_TYPE_CUDA);
    const size_t dim    = static_cast<size_t>(other.config.dim);
    float *      weight = other.data + (other.rms_final_weight.data() - other.data);
    std::vector<float> w(dim);
    device_copy_from_cuda(w.data(), weight, dim);
    for (float & v: w) {
        v = -v;
    }
    device_copy_to_cuda(weight, w.data(), dim);

    const std::vector<int> prompt         = make_prompt(cuda.config, 5);
    const std::vector<int> expected_cuda  = generate_reference(cuda, prompt, 0.0f, n_positions);
    const std::vector<int> expected_other = generate_reference(other, prompt, 0.0f, n_positions);
    if (expected_other == expected_cuda) {
        std::fprintf(stderr, "token graph recapture: the second model gives the same tokens, the test cannot see a stale graph\n");
        failures++;
        return;
    }
    if (generate_graph(other, state, prompt, 0.0f, n_positions, actual)) {
        expect_tokens("token graph recapture model", 5, actual, expected_other);
    }
}

// tokens of one generate_* run and the median CPU time of a generate_queue call and between two tokens
struct OverlapRun {
    std::vector<int> tokens;
    double           queue_us;
    double           token_us;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// main's loop on state, which may be used: queue pos before reading the token of pos; stops after reading the token of
// stop_pos with the replay of stop_pos still queued and never read, like an EOS
OverlapRun generate_overlapped(const Model & cuda, RunState & state, const std::vector<int> & prompt, float temperature, int stop_pos) {
    using clock = std::chrono::steady_clock;
    Sampler sampler(cuda.config.vocab_size, temperature, 22);
    const int n_prompt = static_cast<int>(prompt.size());
    for (int pos = 0; pos + 1 < n_prompt; pos++) {
        forward(cuda, state, prompt[static_cast<size_t>(pos)], pos);
    }

    OverlapRun run;
    std::vector<double> queue_us;
    std::vector<double> token_us;
    generate_start(cuda, state, sampler, n_prompt - 1, prompt.back());
    generate_queue(cuda, state, sampler, n_prompt - 1);
    clock::time_point last = clock::now();
    for (int pos = n_prompt; pos <= stop_pos; pos++) {
        const clock::time_point t0 = clock::now();
        generate_queue(cuda, state, sampler, pos);
        const clock::time_point t1 = clock::now();
        run.tokens.push_back(generate_result(state, pos));
        const clock::time_point t2 = clock::now();
        queue_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        token_us.push_back(std::chrono::duration<double, std::micro>(t2 - last).count());
        last = t2;
    }
    run.queue_us = median(queue_us);
    run.token_us = median(token_us);
    return run;
}

// overlap scheduling and the token graph together, on one state, through the generate_* API like main:
// - generate_queue only queues: it must not wait for the GPU, so the CPU stays one token ahead
// - every run stops early with a replay still in flight; the next run (recapture, same graph, or the blocking path)
//   must not see its writes to pos_device, the ring, draws or the host slots
void test_overlap_graph(const Model &, const Model & cuda) {
    const int seq_len = cuda.config.seq_len;
    RunState state(cuda.config, DEVICE_TYPE_CUDA);

    struct Run {
        const char * name;
        float        temperature;
        int          n_prompt;
        int          stop_pos;
    };
    const Run runs[] = {
        {"greedy full",                0.0f, 1, seq_len - 1},
        {"T=1 after a full run",       1.0f, 5, 40},          // recapture with a replay in flight
        {"greedy after an early stop", 0.0f, 9, 60},          // recapture again
        {"greedy same graph",          0.0f, 3, 30},          // no recapture, old replay of the same graph in flight
    };
    for (const Run & run: runs) {
        const std::vector<int> prompt = make_prompt(cuda.config, run.n_prompt);
        const OverlapRun actual = generate_overlapped(cuda, state, prompt, run.temperature, run.stop_pos);
        char test[96];
        std::snprintf(test, sizeof(test), "overlap graph %s", run.name);
        if (!expect_tokens(test, run.n_prompt, actual.tokens, generate_reference(cuda, prompt, run.temperature, run.stop_pos + 1))) {
            return;
        }
        if (report) {
            std::fprintf(stderr, "%-50s generate_queue %.1f us, one token %.1f us\n", test, actual.queue_us, actual.token_us);
        }
        // a wait inside generate_queue makes a call last about one token; 4x leaves room for timing noise
        if (run.stop_pos - run.n_prompt >= 30 && !(actual.queue_us * 4.0 < actual.token_us)) {
            std::fprintf(stderr, "%s: generate_queue takes %.1f us, one token %.1f us; queueing waits for the GPU\n", test, actual.queue_us, actual.token_us);
            failures++;
        }
    }

    // the blocking path on the same state, with the last replay still in flight, then the graph again
    const std::vector<int> prompt = make_prompt(cuda.config, 4);
    if (!expect_tokens("overlap graph blocking after an early stop", 4, generate_blocking(cuda, state, prompt, 1.0f, 50), generate_reference(cuda, prompt, 1.0f, 50))) {
        return;
    }
    expect_tokens("overlap graph T=1 after the blocking path", 4, generate_overlapped(cuda, state, prompt, 1.0f, 49).tokens, generate_reference(cuda, prompt, 1.0f, 50));
}

enum test_tier {
    TEST_TIER_UNIT        = 0, // one kernel at a time, no model file, run on every change
    TEST_TIER_INTEGRATION = 1, // whole forward passes and long sweeps, run before a commit
};

// a test takes no arguments, or the host model and its CUDA copy
struct TestCase {
    const char * name;
    test_tier    tier;
    void      (* run)();
    void      (* run_model)(const Model & host, const Model & cuda);
};

const TestCase tests[] = {
    {"matmul",                  TEST_TIER_UNIT,        test_matmul,                  nullptr},
    {"matmul_qkv",              TEST_TIER_UNIT,        test_matmul_qkv,              nullptr},
    {"matmul_add",              TEST_TIER_UNIT,        test_matmul_add,              nullptr},
    {"rmsnorm",                 TEST_TIER_UNIT,        test_rmsnorm,                 nullptr},
    {"rope",                    TEST_TIER_UNIT,        test_rope,                    nullptr},
    {"swiglu_add",              TEST_TIER_UNIT,        test_swiglu_add,              nullptr},
    {"attention",               TEST_TIER_UNIT,        test_attention,               nullptr},
    {"sample_argmax",           TEST_TIER_UNIT,        test_sample_argmax,           nullptr},
    {"sample_temperature",      TEST_TIER_UNIT,        test_sample_temperature,      nullptr},
    {"sample_edges",            TEST_TIER_UNIT,        test_sample_edges,            nullptr},
    {"sample_no_mass",          TEST_TIER_UNIT,        test_sample_no_mass,          nullptr},
    {"sample_nan",              TEST_TIER_UNIT,        test_sample_nan,              nullptr},
    {"embed",                   TEST_TIER_UNIT,        test_embed,                   nullptr},
    {"sample_queue",            TEST_TIER_UNIT,        test_sample_queue,            nullptr},
    {"sample_pos",              TEST_TIER_UNIT,        test_sample_pos,              nullptr},
    {"token_graph_synthetic",   TEST_TIER_UNIT,        test_token_graph_synthetic,   nullptr},
    {"sample_edge_sweep",       TEST_TIER_INTEGRATION, test_sample_edge_sweep,       nullptr},
    {"synthetic_model",         TEST_TIER_INTEGRATION, test_synthetic_model,         nullptr},
    {"model_upload",            TEST_TIER_INTEGRATION, nullptr,                      test_model_upload},
    {"forward",                 TEST_TIER_INTEGRATION, nullptr,                      test_forward},
    {"state_reuse",             TEST_TIER_INTEGRATION, nullptr,                      test_state_reuse},
    {"create_destroy",          TEST_TIER_INTEGRATION, nullptr,                      test_create_destroy},
    {"sample_next",             TEST_TIER_INTEGRATION, nullptr,                      test_sample_next},
    {"sample_next_temperature", TEST_TIER_INTEGRATION, nullptr,                      test_sample_next_temperature},
    {"generate",                TEST_TIER_INTEGRATION, nullptr,                      test_generate},
    {"token_graph",             TEST_TIER_INTEGRATION, nullptr,                      test_token_graph},
    {"token_graph_recapture",   TEST_TIER_INTEGRATION, nullptr,                      test_token_graph_recapture},
    {"overlap_graph",           TEST_TIER_INTEGRATION, nullptr,                      test_overlap_graph},
};

}  // namespace

// usage: cuda_test [checkpoint] [unit|integration|all] [name filter]
int main(int argc, char ** argv) {
    const char * checkpoint = argc > 1 ? argv[1] : "./models/stories15M.bin";
    const char * tier       = argc > 2 ? argv[2] : "all";
    const char * filter     = argc > 3 ? argv[3] : "";
    report = std::getenv("BLLAMA_TEST_REPORT") != nullptr;

    const bool all = std::strcmp(tier, "all") == 0;
    if (!all && std::strcmp(tier, "unit") != 0 && std::strcmp(tier, "integration") != 0) {
        std::fprintf(stderr, "usage: %s [checkpoint] [unit|integration|all] [name filter]\n", argv[0]);
        return 1;
    }
    const test_tier selected_tier = std::strcmp(tier, "unit") == 0 ? TEST_TIER_UNIT : TEST_TIER_INTEGRATION;

    // the model is only loaded when a selected test needs it, so unit runs skip the upload
    std::unique_ptr<Model> host;
    std::unique_ptr<Model> cuda;
    int n_run = 0;
    for (const TestCase & test: tests) {
        if ((!all && test.tier != selected_tier) || std::strstr(test.name, filter) == nullptr) {
            continue;
        }
        if (test.run != nullptr) {
            test.run();
        } else {
            if (!host) {
                host = std::make_unique<Model>(checkpoint);
                cuda = std::make_unique<Model>(*host, DEVICE_TYPE_CUDA);
            }
            test.run_model(*host, *cuda);
        }
        n_run++;
    }

    // a filter that matches nothing must not look like a pass
    if (n_run == 0) {
        std::fprintf(stderr, "no test matches tier %s and filter \"%s\"\n", tier, filter);
        return 1;
    }
    std::printf("%s (%d %s tests)\n", failures == 0 ? "PASS" : "FAIL", n_run, tier);
    return failures == 0 ? 0 : 1;
}

#else

// 77 is the usual exit code for a skipped test, make test reports it as skipped
int main() {
    std::puts("SKIP (built without CUDA)");
    return 77;
}

#endif // BLLAMA_CUDA
