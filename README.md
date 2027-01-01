# PRISM

Serves one large language model across several ordinary laptops, and keeps
answers going when a laptop is switched off mid-sentence. The design is in
[imp_plan.md](imp_plan.md).

**Status:** a model can be split over several worker processes connected by TCP,
and serves several users at once over HTTP. Each answer has the same tokens and
logits as that prompt alone on the unsplit model. When a worker dies in the
middle of an answer, its chunks are rebuilt on the others and the answer goes on,
still exact, and a dashboard shows it happening (plan week 10). If the
coordinator dies, everything stops. So far this has only run on one machine,
never on separate laptops. To pick up the work, start with
[CONTINUE.md](CONTINUE.md).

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

## Run a cluster

Copy the whole shard folder to every machine. Start the coordinator, then one
worker per laptop. Use each machine's own LAN address, and only on a network you
trust: there is no encryption or password.

```sh
# on the coordinator, which needs the folder too (for the vocabulary)
build/prism_coord --listen 192.168.1.10:7000 --shards shards/ --nodes 2 --http 127.0.0.1:8080

# on each worker
build/prism_worker --id laptop1 --coord 192.168.1.10:7000 --listen 192.168.1.11:7001 --shards shards/
```

If a worker is lost, the coordinator moves its chunks to workers with enough
memory, by default 70% of the RAM; change that with `--memory MB`. If nothing
fits, answers pause until a worker joins. A repaired worker can simply be started
again: it waits as a spare for the next failure, or gets chunks back once no
answer has been running for two seconds. Turn the latter off with
`--rebalance off`. A question asked during such a move waits until it is done.

Workers keep running and join the next coordinator by themselves. A worker is
refused if its shard files or its build (llama.cpp commit, flags, compiler
version, OS) differ from the others, because results would then not be exact.

The HTTP API follows OpenAI's, so most clients work with the base URL
`http://127.0.0.1:8080/v1`. Give `--http` the LAN address to let other machines in.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
    -d '{"stream": true, "messages": [{"role": "user", "content": "Hello!"}]}'
```

At most `--seqs` requests (8) run at once and `--queue` more (16) wait; after
that, clients get status 429. A request is limited to `--ctx` tokens (2048),
prompt included. Options that are not supported, such as `stop` and `tools`, are
refused with status 400 rather than ignored.

Open `http://127.0.0.1:8080/` for a dashboard that shows which worker runs which
chunk, the speed, and how long each recovery took. Its data is at `/metrics`.

To try recovery by hand, start the coordinator with
`--debug on --rebalance off`, which lets anyone who can reach the API move
chunks. This takes chunks 2 and 3 away from their worker, rebuilds them on
`laptop1`, and reports how long each part took:

```sh
curl http://127.0.0.1:8080/debug/move -d '{"chunks": {"2": "laptop1", "3": "laptop1"}}'
```

`bench/fault_run.py` kills random workers while several users are being answered,
restores each one, and checks that every answer arrives and is exact. This runs a
whole cluster on one machine; `--help` explains how to use it on laptops:

```sh
python bench/fault_run.py --shards shards/ --model qwen2.5-14b-instruct-q4_k_m.gguf --kills 50
```

To check the answers against the unsplit model on one machine, let the
coordinator read a prompt file instead of serving HTTP:

```sh
build/prism_coord --listen 192.168.1.10:7000 --shards shards/ --nodes 2 \
    --prompts bench/prompts.jsonl > cluster.jsonl
build/prism_single --model qwen2.5-14b-instruct-q4_k_m.gguf --prompts bench/prompts.jsonl > single.jsonl
cmp cluster.jsonl single.jsonl && echo identical
```
