#include "model.h"
#include "tokenizer.h"
#include "sampler.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using bench_clock = std::chrono::steady_clock;

static double seconds(bench_clock::duration d) {
    return std::chrono::duration<double>(d).count();
}

static void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s [-m model.bin] [-b backend] [-s temperature] [-p n_prompt] [-n n_gen] [-r n_rep] [-i interval]\n"
        "  -m  model checkpoint (default ./models/stories15M.bin)\n"
        "  -b  cpu or cuda (default cpu)\n"
        "  -s  sampling temperature for each generated token, 0 is greedy, off feeds a fixed token (default 1.0, like main)\n"
        "  -p  number of prompt tokens (default 64)\n"
        "  -n  number of generated tokens (default 128)\n"
        "  -r  repetitions (default 5)\n"
        "  -i  report tg t/s per block of i generated tokens (default 16)\n",
        argv0);
}

static void mean_sd(const std::vector<double> & v, double & mean, double & sd) {
    mean = 0.0;
    for (size_t i = 0; i < v.size(); i++) {
        mean += v[i];
    }
    mean /= v.size();

    sd = 0.0;
    for (size_t i = 0; i < v.size(); i++) {
        sd += (v[i] - mean) * (v[i] - mean);
    }
    sd = v.size() > 1 ? std::sqrt(sd / (v.size() - 1)) : 0.0;
}

int main(int argc, char ** argv) {
    const char * model_path = "./models/stories15M.bin";
    const char * backend    = "cpu";
    float temperature = 1.0f;
    bool  sample      = true; // false: forward pass only, the same token is fed every step
    int n_prompt = 64;
    int n_gen    = 128;
    int n_rep    = 5;
    int interval = 16;

    for (int i = 1; i < argc; i++) {
        const bool has_val = i + 1 < argc;
        if (std::strcmp(argv[i], "-m") == 0 && has_val) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "-b") == 0 && has_val) {
            backend = argv[++i];
        } else if (std::strcmp(argv[i], "-s") == 0 && has_val) {
            i++;
            if (std::strcmp(argv[i], "off") == 0) {
                sample = false;
            } else {
                char * parse_end = nullptr;
                temperature = std::strtof(argv[i], &parse_end);
                // negated >= so NaN fails too
                if (*parse_end != '\0' || !(temperature >= 0.0f)) {
                    std::fprintf(stderr, "error: -s needs a temperature >= 0 or off, got %s\n", argv[i]);
                    return EXIT_FAILURE;
                }
            }
        } else if (std::strcmp(argv[i], "-p") == 0 && has_val) {
            n_prompt = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-n") == 0 && has_val) {
            n_gen = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-r") == 0 && has_val) {
            n_rep = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-i") == 0 && has_val) {
            interval = std::atoi(argv[++i]);
        } else {
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (n_prompt < 0 || n_gen < 0 || n_prompt + n_gen == 0 || n_rep < 1 || interval < 1) {
        std::fprintf(stderr, "error: need -p >= 0, -n >= 0, -p + -n > 0, -r >= 1, -i >= 1\n");
        return EXIT_FAILURE;
    }

    device_type device = DEVICE_TYPE_CPU;
    if (std::strcmp(backend, "cuda") == 0) {
        device = DEVICE_TYPE_CUDA;
    } else if (std::strcmp(backend, "cpu") != 0) {
        std::fprintf(stderr, "error: unknown backend %s, expected cpu or cuda\n", backend);
        return EXIT_FAILURE;
    }

    Model model_host(model_path);
    // weights are copied to the device once, model_host is the source
    std::unique_ptr<Model> model_device;
    if (device != DEVICE_TYPE_CPU) {
        model_device = std::make_unique<Model>(model_host, device);
    }
    const Model & model = model_device ? *model_device : model_host;
    RunState state(model.config, device);
    const Config & c = model.config;

    if (n_prompt + n_gen > c.seq_len) {
        std::fprintf(stderr, "error: -p + -n = %d exceeds seq_len %d\n", n_prompt + n_gen, c.seq_len);
        return EXIT_FAILURE;
    }

    // token ids do not change the cost of a dense forward pass
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> dist(Tokenizer::byte_token_offset, c.vocab_size - 1);
    std::vector<int> prompt(static_cast<size_t>(n_prompt));
    for (int i = 0; i < n_prompt; i++) {
        prompt[i] = dist(rng);
    }
    const int token_gen = n_prompt > 0 ? prompt.back() : Tokenizer::bos_id;
    // fixed seed, so a sampled run is the same every time
    Sampler sampler(c.vocab_size, temperature, 1234);

    // untimed warmup: touch every weight so mmap page faults (and CUDA first-launch setup) stay out of the numbers
    trace_push("warmup");
    forward(model, state, token_gen, 0);
    trace_pop();

    std::vector<double> t_prompt(static_cast<size_t>(n_rep));
    std::vector<double> t_gen(static_cast<size_t>(n_rep) * n_gen);

    // kv cache needs no reset: forward() writes pos before it reads 0..pos
    for (int r = 0; r < n_rep; r++) {
        trace_push("prefill");
        const auto t0 = bench_clock::now();
        for (int pos = 0; pos < n_prompt; pos++) {
            forward(model, state, prompt[pos], pos);
        }
        t_prompt[r] = seconds(bench_clock::now() - t0);
        trace_pop();

        trace_push("generate");
        if (!sample) {
            for (int i = 0; i < n_gen; i++) {
                const auto ts = bench_clock::now();
                forward(model, state, token_gen, n_prompt + i);
                t_gen[static_cast<size_t>(r) * n_gen + i] = seconds(bench_clock::now() - ts);
            }
        } else if (n_gen > 0) {
            // overlap scheduling like main: the forward pass of pos + 1 is queued before the token of pos is read,
            // so a token's time is the time between two results, which adds up to the wall time
            generate_start(model, state, sampler, n_prompt, token_gen);
            auto ts = bench_clock::now();
            generate_queue(model, state, sampler, n_prompt);
            for (int i = 0; i < n_gen; i++) {
                const int pos = n_prompt + i;
                if (i + 1 < n_gen) {
                    generate_queue(model, state, sampler, pos + 1);
                }
                generate_result(state, pos + 1);
                const auto now = bench_clock::now();
                t_gen[static_cast<size_t>(r) * n_gen + i] = seconds(now - ts);
                ts = now;
            }
        }
        trace_pop();
    }

    char sampling[32];
    std::snprintf(sampling, sizeof(sampling), sample ? "T=%g" : "off", temperature);
    std::printf("model: %s  backend=%s  sampling=%s  dim=%d n_layers=%d n_heads=%d seq_len=%d  reps=%d\n\n",
        model_path, backend, sampling, c.dim, c.n_layers, c.n_heads, c.seq_len, n_rep);
    std::printf("%-8s %s\n", "test", "t/s (mean +- sd)");

    std::vector<double> tps(static_cast<size_t>(n_rep));
    double mean = 0.0;
    double sd   = 0.0;

    if (n_prompt > 0) {
        for (int r = 0; r < n_rep; r++) {
            tps[r] = n_prompt / t_prompt[r];
        }
        mean_sd(tps, mean, sd);
        std::printf("pp%-6d %8.1f +- %6.1f\n", n_prompt, mean, sd);
    }

    if (n_gen > 0) {
        for (int r = 0; r < n_rep; r++) {
            double total = 0.0;
            for (int i = 0; i < n_gen; i++) {
                total += t_gen[static_cast<size_t>(r) * n_gen + i];
            }
            tps[r] = n_gen / total;
        }
        mean_sd(tps, mean, sd);
        std::printf("tg%-6d %8.1f +- %6.1f\n", n_gen, mean, sd);

        // pos is the absolute kv position, so the drop lines up with attention length
        std::printf("\n%-9s %9s %10s\n", "pos", "tg t/s", "ms/tok");
        for (int b = 0; b < n_gen; b += interval) {
            const int b_end = b + interval < n_gen ? b + interval : n_gen;
            double total = 0.0;
            for (int r = 0; r < n_rep; r++) {
                for (int i = b; i < b_end; i++) {
                    total += t_gen[static_cast<size_t>(r) * n_gen + i];
                }
            }
            const double per_tok = total / (static_cast<double>(n_rep) * (b_end - b));

            char label[32];
            std::snprintf(label, sizeof(label), "%d-%d", n_prompt + b, n_prompt + b_end - 1);
            std::printf("%-9s %9.1f %10.3f\n", label, 1.0 / per_tok, per_tok * 1000.0);
        }
    }

    return EXIT_SUCCESS;
}
