# bllama
bllama is a minimal LLM inference engine in C++ and CUDA. Made to learn all the different inference engine optimizations. It runs Llama 2 models from llama2.c checkpoints on the CPU or an NVIDIA GPU.

## Usage

```sh
make            # CPU only
make CUDA=1     # CPU and CUDA
```

`main` loads `./models/stories15M.bin` and `./models/tokenizer.bin`, both from [llama2.c](https://github.com/karpathy/llama2.c). It reads the prompt from stdin. Since this project was made for learning purposes, the filepaths are hardcoded in.

```sh
wget -P models https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
wget -P models https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
echo "Once upon a time" | ./build/main -b cuda
```

You can also benchmark the generation, which shows prefill and decode tok/s.

```sh
./build/bench -b cuda     # prints prompt (pp) and generation (tg) tokens per second
./build/bench -h          # all options
```
