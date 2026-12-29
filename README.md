# PRISM

Serves one large language model across several ordinary laptops, and keeps
answers going when a laptop is switched off mid-sentence. The design is in
[imp_plan.md](imp_plan.md).

**Status:** the building blocks work and are tested in one process or on one
machine. There is no worker or coordinator program yet (plan week 4).

## Build and test

Needs git, a C++17 compiler and Python 3.11 or newer.

```sh
git submodule update --init
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PATH="$PWD/.venv/bin:$PATH"

cmake -G Ninja -B build
ninja -C build
ctest --test-dir build --output-on-failure
```

The tests create their own tiny models, so nothing is downloaded. For the
network code alone, with AddressSanitizer:

```sh
cmake -G Ninja -B build-asan -DPRISM_ENGINE=OFF -DPRISM_SANITIZE=ON
ninja -C build-asan && ctest --test-dir build-asan --output-on-failure
```

CMake applies `third_party/patches/0001-stage-shard.patch` to the pinned
llama.cpp submodule. Do not commit changes inside the submodule.

## Split a model

```sh
python tools/split_gguf.py qwen2.5-14b-instruct-q4_k_m.gguf shards/ --chunks 8
```

The model must be a single Qwen2 or Qwen2.5 GGUF file. Merge a multi-part
download first with `llama-gguf-split --merge`.
