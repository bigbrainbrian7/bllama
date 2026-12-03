#include "model.h"
#include "tokenizer.h"
#include "sampler.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>


void generate(const Model & model, RunState & state, const Tokenizer & tokenizer, Sampler & sampler, const std::string & prompt, int steps) {
    if (steps <= 0 || steps > model.config.seq_len) {
        steps = model.config.seq_len;
    }

    trace_push("tokenize");
    std::vector<int> prompt_tokens = tokenizer.encode(prompt, true, false);
    trace_pop();
    if (static_cast<int>(prompt_tokens.size()) > steps) {
        prompt_tokens.resize(steps); // no room left in the context for the rest of the prompt
    }
    const int n_prompt = static_cast<int>(prompt_tokens.size());

    using clock = std::chrono::steady_clock;

    for (int pos = 1; pos < n_prompt; pos++) {
        std::cout << tokenizer.decode(prompt_tokens[pos - 1], prompt_tokens[pos]) << std::flush;
    }

    // untimed warmup: one pass touches every weight, so mmap page faults and cold caches stay out of the numbers
    // prefill overwrites the pos 0 kv entry it leaves behind
    trace_push("warmup");
    forward(model, state, prompt_tokens[0], 0);
    trace_pop();

    // blocking forward, so the prefill time includes the GPU work; the last prompt token is
    // run by the first generate_queue, which also samples the first new token
    const int n_prefill = n_prompt - 1;
    const auto prefill_start = clock::now();
    trace_push("prefill");
    for (int pos = 0; pos < n_prefill; pos++) {
        forward(model, state, prompt_tokens[pos], pos);
    }
    trace_pop();
    const auto prefill_end = clock::now();

    // overlap scheduling: the GPU works on pos + 1 while the CPU prints the token of pos
    generate_start(model, state, sampler, n_prefill, prompt_tokens.back());
    generate_queue(model, state, sampler, n_prefill);

    int token       = prompt_tokens.back();
    int n_generated = 0;
    // a \r status line would overwrite the story if both streams share the terminal
    const bool live = isatty(STDERR_FILENO) && !isatty(STDOUT_FILENO);
    for (int pos = n_prompt; ; pos++) {
        // the last forward pass is at steps - 1; an EOS below leaves this one queued token unused
        if (pos < steps) {
            trace_push("queue");
            generate_queue(model, state, sampler, pos);
            trace_pop();
        }
        trace_push("wait for token");
        const int next = generate_result(state, pos);
        trace_pop();

        if (next == Tokenizer::bos_id || next == Tokenizer::eos_id) {
            break;
        }

        trace_push("decode + print");
        std::cout << tokenizer.decode(token, next) << std::flush;
        trace_pop();
        token = next;
        n_generated++;

        if (live) {
            const std::chrono::duration<double> s = clock::now() - prefill_end;
            std::fprintf(stderr, "\rgeneration: %d tokens, %.1f tok/s", n_generated, n_generated / s.count());
        }

        if (pos >= steps) {
            break;
        }
    }
    const auto gen_end = clock::now();
    std::cout << '\n';
    if (live) {
        std::fprintf(stderr, "\r\033[K");
    }

    const std::chrono::duration<double> prefill_s = prefill_end - prefill_start;
    const std::chrono::duration<double> gen_s     = gen_end - prefill_end;
    auto rate = [](int n, double s) { return s > 0 ? n / s : 0.0; };
    std::cerr << "prefill:    " << n_prefill << " tokens in " << prefill_s.count() << "s, "
              << rate(n_prefill, prefill_s.count()) << " tok/s\n"
              << "generation: " << n_generated << " tokens in " << gen_s.count() << "s, "
              << rate(n_generated, gen_s.count()) << " tok/s\n";
}


int main(int argc, char ** argv) {
    constexpr float temperature = 1.0f;

    device_type device = DEVICE_TYPE_CPU;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-b") == 0 && i + 1 < argc && std::strcmp(argv[i + 1], "cpu") == 0) {
            device = DEVICE_TYPE_CPU;
            i++;
        } else if (std::strcmp(argv[i], "-b") == 0 && i + 1 < argc && std::strcmp(argv[i + 1], "cuda") == 0) {
            device = DEVICE_TYPE_CUDA;
            i++;
        } else {
            std::fprintf(stderr, "usage: %s [-b cpu|cuda] < prompt.txt\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    trace_push("load model");
    Model model_host("./models/stories15M.bin");
    // weights are copied to the device once, model_host is the source
    std::unique_ptr<Model> model_device;
    if (device != DEVICE_TYPE_CPU) {
        model_device = std::make_unique<Model>(model_host, device);
    }
    trace_pop();
    const Model & model = model_device ? *model_device : model_host;

    RunState  state(model.config, device);
    Tokenizer tokenizer("./models/tokenizer.bin", model.config.vocab_size);
    Sampler   sampler(model.config.vocab_size, temperature, std::random_device{}());

    std::string prompt(std::istreambuf_iterator<char>(std::cin), {});
    while (!prompt.empty() && (prompt.back() == '\n' || prompt.back() == '\r')) {
        prompt.pop_back();
    }

    generate(model, state, tokenizer, sampler, prompt, 0);
}
