#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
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

// about 10-20x the max error measured with BLLAMA_TEST_REPORT=1 on an RTX 4060
constexpr float tolerance_matmul    = 1e-4f; // measured 6.7e-6
constexpr float tolerance_rmsnorm   = 5e-6f; // measured 2.3e-7
constexpr float tolerance_rope      = 2e-5f; // measured 1.2e-6
constexpr float tolerance_swiglu    = 1e-6f; // measured 6.0e-8
constexpr float tolerance_attention = 5e-5f; // measured 3.0e-6
constexpr float tolerance_forward   = 3e-4f; // measured 2.7e-5, error grows over the layers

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
    const int cases[][4] = {{8, 4, 4, 1}, {288, 288, 48, 37}, {288, 288, 48, 255}, {1280, 256, 64, 200}};
    for (const auto & cs: cases) {
        std::vector<float> q = random_vector(rng, static_cast<size_t>(cs[0]));
        std::vector<float> k = random_vector(rng, static_cast<size_t>(cs[1]));
        const DeviceVector q_dev(q);
        const DeviceVector k_dev(k);
        rope(q, k, cs[3], cs[2]);
        rope_cuda(q_dev.span(), k_dev.span(), cs[3], cs[2]);

        char test[64];
        std::snprintf(test, sizeof(test), "rope q q_dim=%d pos=%d", cs[0], cs[3]);
        expect_close(test, q_dev.download(), q, tolerance_rope);
        std::snprintf(test, sizeof(test), "rope k q_dim=%d pos=%d", cs[0], cs[3]);
        expect_close(test, k_dev.download(), k, tolerance_rope);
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
        attention_cuda(xb_dev.span(), att_dev.span(), q_dev.span(), key_dev.span(), value_dev.span(), pos, ac.n_heads, ac.n_kv_heads, ac.seq_len);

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
void test_state_reuse(const Model & cuda) {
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
void test_create_destroy(const Model & host) {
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

}  // namespace

int main(int argc, char ** argv) {
    const char * checkpoint = argc > 1 ? argv[1] : "./models/stories15M.bin";
    report = std::getenv("BLLAMA_TEST_REPORT") != nullptr;

    test_matmul();
    test_rmsnorm();
    test_rope();
    test_swiglu_add();
    test_attention();
    test_synthetic_model();

    const Model host(checkpoint);
    const Model cuda(host, DEVICE_TYPE_CUDA);
    test_model_upload(host, cuda);
    test_forward(host, cuda);
    test_state_reuse(cuda);
    test_create_destroy(host);

    std::puts(failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

#else

// 77 is the usual exit code for a skipped test, make test reports it as skipped
int main() {
    std::puts("SKIP (built without CUDA)");
    return 77;
}

#endif // BLLAMA_CUDA
