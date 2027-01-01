# PRISM: Implementation Plan

**Goal:** serve a 14B model across 4 ordinary laptops, to several users at once, and keep an answer going when a laptop is switched off mid-sentence.

**Committed scope:** pipeline split, concurrent users, mid-generation recovery.
**Stretch:** live rebalancing when a node joins or leaves.
**Duration:** 12 weeks, including the learning phase in the proposal.

Labels used below:

- **[Tested]**: run on llama.cpp commit `4ce0974` (28 Dec 2026) with a tiny random-weight Qwen2 model on one machine. This proves the mechanism, not performance on real hardware.
- **[Source]**: read directly in that commit's code.
- **[Estimate]**: arithmetic from model dimensions. Replace it with a measurement as soon as you have one.
- **[Repo]**: covered by an automated test in this repository (tiny random-weight model, one machine).

---

## 1. Changes to the proposal

Agree on these with your team and guide first. The first three affect whether the project works at all.

| # | Proposal says | Problem | This plan does |
|---|---|---|---|
| 1 | Recovery replays the conversation "through just that layer range", using only the latest activation as the checkpoint | A middle stage cannot replay from text. It needs its **input activation for every past token**. With only the last activation, 14 of 32 tokens matched after recovery, the same as with no recovery at all **[Tested]** | The sending stage keeps a log of every activation it sent (section 5) |
| 2 | One surviving node absorbs the dead node's layers | On 8 GB laptops this needs about 5.6–6.7 GB against about 5.5 GB usable **[Estimate]** | Split the model into 8 small chunks and spread a dead node's chunks over two survivors (section 3) |
| 3 | Fork `ggml-rpc` for transport | Its client drives every remote graph, and calls `GGML_ABORT` if a server dies, which kills the whole process **[Source]**. That is the opposite of what PRISM needs | Each node runs its own libllama and exchanges only activations over a small custom protocol. Stock `--rpc` becomes the baseline |
| 4 | Stock RPC corrupts the stream under concurrent writes | At this commit, one dispatcher thread per connection sends everything from a queue **[Source]** | Drop this as a selling point unless you reproduce it on your pinned commit |
| 5 | 14B at Q4_K_M is 7.8–8 GB | The published Qwen2.5-14B-Instruct file is 8.99 GB | Size for 9 GB. This strengthens the "does not fit one laptop" argument |
| 6 | In-flight activation is "a few KB" | Hidden size 5120 × 4 bytes = 20 KB per token | Still small. Used in the sizing below |
| 7 | Token-for-token parity on any laptops | AVX2 and AVX-512 builds gave different logits (max difference 0.023) on the same input **[Tested]** | Build every node with identical CPU flags (section 7) |
| 8 | Parity is automatic once builds match | llama.cpp picks faster kernels by the number of rows in a batch, and they round differently: weight repacking, tiled K-quant kernels (x86, 8+ rows) and tiled flash attention (64+ rows). The same prompt then gives different logits alone and batched. With all three off, results are bit-identical **[Repo]** on ARM and x86 | `StageConfig::exact`, on by default, turns all three off. Measure the speed cost in week 5 |

### How PRISM differs from existing work

Expect this question from any reviewer or interviewer.

| System | Already does | What is left for PRISM |
|---|---|---|
| llama.cpp `--rpc` | Splits layers over TCP; the backend now reports async and event support **[Source]** | It aborts on a node failure. No recovery |
| [Petals](https://arxiv.org/abs/2312.08361) | The client stores inputs sent to each server and replays them to a replacement | The recovery idea is theirs, so **cite it**. PRISM applies it to CPU laptops on a LAN, quantized GGUF models and many concurrent users |
| [prima.cpp](https://arxiv.org/abs/2504.08791) | Runs large models on home clusters, built on llama.cpp | Check its current device-dropout support before claiming novelty |
| [DéjàVu](https://arxiv.org/abs/2403.01876) | Streams the KV cache to other GPUs for fast recovery | Replication costs constant bandwidth. PRISM recomputes instead |

**Honest claim:** "Mid-generation failure recovery for quantized LLMs on commodity CPU laptops, with measured recovery latency." Do not claim to have invented activation replay.

---

## 2. Architecture

```
 Client (OpenAI-style HTTP, streaming)
    |
 COORDINATOR: tokenizer, request queue, token log, plan + epoch, heartbeats, sampling
    | tokens                                                          ^ top-k logits
    v                                                                 |
 Node A [chunk 0][chunk 1] -> Node B [2][3] -> Node C [4][5] -> Node D [6][7]
         each hop carries activations; the SENDER keeps a log of what it sent
```

| Term | Meaning |
|---|---|
| **Chunk** | 6 consecutive layers of the 48-layer model, stored as its own GGUF file |
| **Stage instance** | One loaded chunk plus its KV cache (one `llama_model` + one `llama_context`) |
| **Plan** | Which node runs which chunk |
| **Epoch** | A number that increases with every new plan. Messages from an older epoch are rejected |

**Where the coordinator runs:** on a fifth machine, which can be weak because it holds no layers. If you only have four, run it on one of them and leave that laptop out of every kill test: losing it is a coordinator failure, which is not covered.

**Why chunks:** a node normally hosts two. When it dies, its two chunks go to two different survivors. Recovery never merges models; it just starts another stage instance. This is the exact operation tested in section 5.

### Failure assumptions

| Covered | Not covered |
|---|---|
| One worker node lost at a time (crash, power-off, cable pulled) | Coordinator failure (single point of failure, stated openly) |
| A frozen node that wakes up later (rejected by epoch) | A second loss before the first node is replaced. Two 8 GB survivors would need 4 chunks each (5.6–6.7 GB), so the 14B model no longer fits. The coordinator stops serving, keeps the token logs, and replays them once a node rejoins |
| A dead node coming back: it sends `HELLO` and joins empty | Malicious nodes, encryption, authentication. Use a private LAN only |

---

## 3. Memory budget

Qwen2.5-14B: 48 layers, hidden size 5120, 8 KV heads of 128 dimensions. KV cache = 4 KB per layer per token in fp16. All figures are **[Estimate]**.

| Item | Size |
|---|---|
| One layer of weights | ~0.165 GB |
| Token embedding (first chunk) / output head (last chunk) | ~0.44 GB / ~0.64 GB |
| KV cache per layer, 8 users × 2,048 tokens | ~67 MB |
| One 6-layer chunk with its KV cache | ~1.4 GB |
| Activation log, per user per hop, 2,048 tokens | 40 MB |

| Situation | Memory per node | Fits in ~5.5 GB usable? |
|---|---|---|
| Normal, 4 nodes | 2.8–3.4 GB | Yes |
| One node dead, one survivor takes everything | ~5.6–6.7 GB | **No** |
| One node dead, chunks spread over two survivors | up to ~4.8 GB, or ~5.3 GB with activation logs | Barely. Compute buffers may not fit |

Activation logs and compute buffers are extra: 8 users at full context add about 335 MB per hop **to another node**. A node can have two such hops after a recovery, for example when it holds chunks 0, 4 and 5.

Start with **8 users × 2,048 tokens** as the hard cap and enforce it at admission. The cap must fit the *one node dead* row, not the normal row. If week 5 shows that it does not, drop to 4 users, which brings the worst case to about 4.4 GB plus buffers. Measure again in week 8, when the activation log exists.

Every chunk file also carries a copy of `token_embd` (section 4). That is about 3 GB of extra disk across all 8 chunks. In memory it is file-backed and unused outside the first chunk, so the system can evict it; confirm this in week 5.

---

## 4. Running a slice of layers

libllama has no public "run layers 6 to 11" call, but the pieces exist: a batch accepts embeddings instead of tokens, and a context can return embeddings instead of logits. Only the end of the graph needs changing.

**Patch to `src/models/qwen2.cpp` [Repo]**, kept in `third_party/patches/`:

```diff
-    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
+    // PRISM: a non-final stage shard has no output_norm
+    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, TENSOR_NOT_REQUIRED);
```

```diff
     cur = inpL;
 
+    if (model.output_norm == nullptr) {
+        // PRISM: hand the raw hidden state to the next stage
+        res->t_embd = cur;
+        ggml_build_forward_expand(gf, cur);
+        return;
+    }
+
     cur = build_norm(cur,
```

**Shard splitter** (Python, using `gguf-py` from the same commit), for chunk `[a, b)`:

1. Copy all metadata, and set `block_count = b - a`.
2. Keep `blk.a` to `blk.(b-1)`, renumbered from 0. Copy the quantized bytes unchanged.
3. Keep `token_embd` in every chunk for now, because the graph builder needs it to exist. Removing it from later chunks is a week 11 optimisation. The last chunk of a *tied* model (the 1.5B one has no `output.weight`) must always keep it, because it doubles as the output head.
4. Keep `output_norm` and `output` only in the last chunk.
5. Write a manifest with the layer range and SHA-256 of each file.

**Context settings:**

| Stage | Input | `embeddings` | `pooling_type` | Rows to output |
|---|---|---|---|---|
| First | tokens | true | NONE | all |
| Middle | embeddings | true | NONE | all |
| Last | embeddings | false | NONE | last token of each sequence |

**Pin the commit.** `llama_batch_init` and `llama_decode` are already deprecated in favour of `llama_batch_ext` and `llama_process`. PRISM uses the new calls. Do not upgrade llama.cpp mid-project.

---

## 5. Recovery

### Results that shaped the design **[Tested]**

An 8-layer model was split into 3 stages (layers 0–2, 3–5, 6–7). After 32 steps the middle stage was destroyed, rebuilt from its file, and generation continued for another 32 steps against an unsplit reference model.

| Recovery method | Steps with bit-identical logits | Matching tokens |
|---|---|---|
| Replay the full log, fp32 | **32 / 32** | 32 / 32 |
| Replay the full log in small pieces, fp32 | **32 / 32** | 32 / 32 |
| Replay the full log, fp16 | 0 / 32 | 32 / 32 |
| Only the last activation | 0 / 32 | 14 / 32 |
| No replay | 0 / 32 | 14 / 32 |

So start with fp32. Halving the traffic with fp16 is a later option that gives up exact parity.

### Who stores what

| Data | Stored by | If the holder dies |
|---|---|---|
| Token IDs per request. This is also the replay log for chunk 0 | Coordinator | Out of scope |
| Activations sent over hop *i* | The sending stage | Rebuilt automatically when that stage replays its own input. Logs are needed only for hops between nodes |
| KV cache | The stage itself, never copied | Rebuilt by replay |
| All chunk files | Every node's local disk (~12 GB, or ~9 GB once later chunks drop `token_embd`) | Already present on survivors |

### Recovery sequence

```
1. DETECT    coordinator misses N heartbeats, or the socket drops
2. PAUSE     stop admitting requests and starting steps
3. FENCE     epoch += 1; choose new owners; send PLAN to survivors, which drop any
             older message, abandon their current batch, and load their new chunks
4. ROLL BACK every survivor trims each sequence, in its KV cache AND its activation
             logs, to the last committed position
5. REPLAY    for each active request, the previous stage sends its log (for chunk 0,
             the coordinator sends the tokens); the new stage rebuilds its KV
6. VERIFY    every stage reports the same last position for each sequence
7. RESUME    coordinator sends RESUME; continue from the next token
```

PLAN goes out in step 3, not at the end: nodes must know the new epoch to reject old messages, and the new owners to replay to them. Each step waits for an `ACK` from every survivor. If another node dies meanwhile, start again from step 1 with a new epoch. If the remaining nodes cannot hold the model, stop and wait for a node to rejoin (section 2).

**Committed position:** the highest position whose `LOGITS` the coordinator has received. The newest sampled token sits one position later and has not been through the model yet, so it is fed again on resume. A prompt piece commits the same way, which covers a crash in the middle of a prompt.

**Step 3, who gets a chunk [Repo]:** first a spare node without any chunk; then the survivor that already runs a neighbouring chunk, which avoids an extra network hop and log; otherwise the one with the most memory left. Only choose nodes where the chunk, its KV cache and its logs fit, and recount after each placement. Each worker states a fixed limit (`--memory`, 70% of its RAM by default), because free memory changes from second to second. Compute buffers are not counted, so the limit must leave room for them.

**Step 4 is easy to forget.** At the moment of failure, earlier stages may already have processed a token that later stages never saw. Use `llama_memory_seq_rm` to trim them back. A log that is not trimmed would replay that token twice.

**Step 5, two chunks in a row:** replay the first one fully before the second, since the first regenerates the second's input **[Repo]**. A rebuilt stage refills its own outgoing log, but does not send replay output to a surviving stage, which already has it.

**Which chunks to rebuild [Repo]:** the ones that lost their state or change owner. If such a chunk was fed by another chunk *on the same node*, that one has no log, so it must be rebuilt as well, and so on backwards. This never happens when a whole node dies, only when a chunk is moved by hand or for rebalancing.

**Resuming [Repo]:** the coordinator rolls back to the state before the interrupted step and sends the same batch again. The scheduler only sees a slow step.

**Rule: commit after sampling.** A token counts as generated only when the coordinator has sampled and logged it. Everything after the last committed token is thrown away. The user sees a pause, never a repeated or changed token.

### Detection

- Run heartbeats on a **separate thread and connection** from inference, or a long decode will look like a dead node.
- Start with a 500 ms interval and 4 missed beats, then tune it with measured false alarms.
- Killing a process closes its socket at once. A forced power-off or a pulled network cable does not, so only heartbeats catch it. **Test and report both.**

---

## 6. Concurrency

With one request in flight, 3 of the 4 nodes sit idle. Splitting a model does **not** make a single user faster; it makes the model fit and lets several users overlap.

```
time ->   t0   t1   t2   t3   t4
Node A    G1   G2   G3   G4   G1
Node B         G1   G2   G3   G4
Node C              G1   G2   G3
Node D                   G1   G2
```

- Divide active requests into **groups**, one per node to begin with. Each group moves through the pipeline as one batch.
- Requests join or leave a group only at a step boundary.
- Cut long prompts into pieces (start with 128 tokens) so that one long prompt does not freeze everyone else.
- Use a fixed sequence ID (0–7) per request on every stage, and clear it on every stage when the request ends.
- Use bounded queues between stages. When one fills up, stop admitting.

**Network cost [Estimate]:** on gigabit Ethernet, one token takes about 0.16 ms per hop and a 512-token prompt about 84 ms per hop. Wi-Fi is much less predictable, so use cables for every benchmark.

**Logits are the bigger cost.** One full row for Qwen2.5-14B is 152,064 × 4 bytes = 608 KB, or about 5 ms per user per token: 30 times one activation hop. So the last stage sends only the **top 64** (token ID, logit) pairs, about 0.5 KB. That is exact for greedy and for top-k up to 64, so cap top-k there. Send full rows only in parity tests.

**Reusing a sequence ID:** `SEQ_END` and `TRIM` travel straight to each node, while activations pass through the pipeline, so they can overtake each other. Send them only when that request's group has no batch in flight, and wait for every `ACK` before giving the ID to a new request.

---

## 7. Wire protocol

TCP with `TCP_NODELAY`, little-endian, fixed 48-byte header, then the payload.

```c
struct prism_hdr {        // 48 bytes
    uint32_t magic;       // 'PRSM'
    uint8_t  version;
    uint8_t  type;        // see the table below
    uint16_t dst_chunk;   // which chunk this is for; 0xFFFF if none
    uint64_t epoch;       // plan number; must equal the current one
    uint64_t batch_id;    // increases per step; makes duplicates detectable
    uint32_t n_tokens;
    uint32_t n_embd;      // values per row; for top-k LOGITS, entries per row
    uint16_t dtype;       // 0 = f32, 1 = f16
    uint16_t flags;       // 1 = replay, 2 = ERROR about another node, 4 = top-k LOGITS
    uint32_t meta_len;    // bytes of per-token {seq_id, pos} entries
    uint32_t data_len;    // bytes of tensor data, or JSON for control messages
    uint32_t crc32;       // over header (this field zero) + meta + data
};
```

A node runs several chunks, not always neighbouring ones after a recovery, so each message names its chunk. The checksum includes the header because a corrupted epoch or chunk number is as harmful as corrupted data. After any malformed message, close the connection: the stream cannot be resynchronised.

| Type | Direction | Purpose |
|---|---|---|
| `HELLO` | node → coordinator | Node ID, RAM, CPU flags, commit, chunk hashes. **Refuse mismatched builds.** Not checked against the epoch; it reports the newest epoch the node has seen, and the coordinator starts above all of them, because workers outlive it |
| `HEARTBEAT` | node → coordinator | Liveness, on its own connection. Not checked against the epoch: a node declared dead is refused by name. Carries the memory of the worker process and the number of waiting messages, for the dashboard |
| `PLAN` | coordinator → node | New epoch and chunk assignment |
| `TOKENS` | coordinator → first stage | Token IDs for one batch |
| `ACT` | stage → stage | Activations for one batch |
| `LOGITS` | last stage → coordinator | Top-k logits for sampling; also commits the position |
| `TRIM` | coordinator → node | Cut every sequence, in KV caches and logs, back to its committed position. Sent again after the replay, when it removes nothing and its `ACK`s verify the result |
| `REPLAY` | coordinator → node | Send part of a log (one batch of rows) to the next chunk, which answers with an `ACK` once it has processed it |
| `SEQ_END` | coordinator → node | Free the KV cache and logs |
| `ACK` | node → coordinator | Step done, with the last position of each sequence in each chunk. Repeats the `batch_id` of the message it answers |
| `RESUME` | coordinator → node | Recovery verified; drop the logs that are no longer needed |
| `ERROR` | node → coordinator | Something failed, with the reason. Flag 2 means "I could not reach another node": the coordinator then waits to see which node died, instead of blaming the messenger |

**Build every node the same way,** for example `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON`. The repository's `CMakeLists.txt` already sets these. With `GGML_NATIVE=ON`, mixed laptops produce slightly different numbers and you will chase bugs that are not there. A Mac with Apple silicon is fine for development, but cannot join an x86 cluster. `HELLO` also compares the compiler version and the OS, so install the same Linux release everywhere, or build once and copy the program. All nodes should run Linux; test WSL2 networking early if anyone must stay on Windows.

---

## 8. Repository layout

```
PRISM/                         # * = not written yet
  third_party/llama.cpp        # pinned submodule
  third_party/patches/         # 0001-stage-shard.patch, applied by CMake
  tools/split_gguf.py          # shard splitter
  tools/single.cpp             # unsplit model in one process: parity reference and baseline
  src/
    common/   protocol.{h,cpp}  control.{h,cpp}  socket.{h,cpp}  log.{h,cpp}  queue.h  args.h
    worker/   stage.{h,cpp}     activation_log.{h,cpp}  worker.{h,cpp}  worker_main.cpp
    coord/    membership.{h,cpp}  planner.{h,cpp}  cluster.{h,cpp}  generate.{h,cpp}
              tokenizer.{h,cpp}   sampler.{h,cpp}  scheduler.{h,cpp}  http_api.{h,cpp}
              recovery.{h,cpp}    metrics.{h,cpp}  coord_main.cpp
  dashboard/  index.html       # plain HTML/JS polling /metrics; compiled into the coordinator
  tests/      test_protocol  test_network  test_cluster  test_scheduler  test_parity
              test_end_to_end.py  test_http.py  test_recovery.py
              test_failover.py  tiny_prompts.jsonl (for bench/fault_run.py)
  bench/      prompts.jsonl  fault_run.py  run.py*  results/
```

Core interface:

```cpp
class Stage {                       // one chunk + its KV cache
public:
    Stage(const std::string & shard, StageRole role, const StageConfig & cfg);
    Output decode(const Batch & in);              // tokens or activations in
    void   trim(int seq, int last_pos);           // drop everything after last_pos
    void   clear(int seq);
    int    last_pos(int seq) const;               // -1 if empty
};
```

---

## 9. Week-by-week plan

Each week ends with a gate. If a gate fails, fix it before moving on.

**Progress, 1 Jan 2027:** the code for weeks 1 to 4, 6 and 8 to 10 is written, and those gates pass on one machine. Week 4: two worker processes on loopback TCP gave the same tokens and logits as the unsplit Qwen2.5-1.5B (Q4_K_M, 8 chunks) on the 20 prompts in `bench/prompts.jsonl`. Week 6: 4 and 8 simultaneous HTTP users each got exactly the tokens and logits of their prompt alone. Batching did not raise the total speed there (25.0 tokens/s with 1 user, 24.0 with 8), so more throughput has to come from week 7, and that can only be measured on separate laptops. The week 3 split gate passes on the same model in one process. Week 8: with 4 workers and 8 users, 61 rebuilds requested in the middle of answers (58 with unfinished work to roll back) left every token and logit unchanged. The activation log took 15.5 to 17.9 MB where the formula says 15.8. Week 9: worker processes were killed or frozen 35 times while 8 users were answered by the 1.5B model, and 51 times on the tiny one, often two at once or one during the repair of another. All answers stayed identical. With one user and 1,024 tokens of context, the pause was 4.2 s after a kill and 5.9 s after a freeze, which takes about 2 s longer to notice. Nearly all the rest is replay. **Recovery speed is now the main worry**, see section 12. Week 10: `bench/fault_run.py` killed a random worker 50 times while 8 users were being answered, and restored it after each kill, with no wrong or stuck answer on either the tiny model (53 answers) or the 1.5B one (33). On the 1.5B model a recovery took 8.2 s (median; p95 18.8 s), 87% of it replay. That is with up to 3,448 rows to replay, on a busy laptop on battery, with a new kill every few seconds, so it is a correctness test and not a benchmark (`bench/results/`). One answer went 83 s without a token, across several kills in a row. When nothing has run for 2 s, chunks are spread evenly again over all nodes (0.6 s on the 1.5B model); under constant load they stay where they are. Still open: week 5 (14B, 4 nodes) and **real laptops**. Nothing has crossed a real network yet, so repeat the week 4 gate on two laptops before week 5. Everyone should still do the week 1–3 exercises, since the whole team has to understand this code.

| Week | Build | Gate |
|---|---|---|
| **1** | Repo and basic CI; build the pinned llama.cpp; C++ basics; client/server socket exercise that sends an array and returns it transformed | Survives 10,000 messages, including partial reads |
| **2** | Extend CI with AddressSanitizer; add heartbeats and "dead after N missed" to the exercise | Kill and freeze (`SIGSTOP`) are both detected |
| **3** | LLM basics; run a 1.5B Qwen2.5 model; apply the patch; write the splitter | **3 chunks in one process give bit-identical logits to the full model** |
| **4** | Protocol, worker and coordinator; static 2-node split with a small model | Same tokens as one machine on 20 prompts, over the network |
| **5** | 4 nodes, 8 chunks, 14B model; memory and speed baselines | 14B answers correctly; memory table filled with real numbers |
| **6** | Several sequences per batch; admission cap; streaming HTTP API | 4 users at once, no output mixed between users |
| **7** | Overlapping groups; prompt chunking | Total tokens/s with 4 groups clearly beats 1 group |
| **8** | Activation log, epochs, trim; recovery with a manual trigger | Rebuilt stage gives the same tokens as an uninterrupted run; memory table re-measured with logs |
| **9** | Automatic detection, chunk reassignment, full recovery | Power off any one worker mid-answer (not the coordinator's machine), and all active answers complete |
| **10** | Integration; dashboard; scripted fault runs | 50 random kills, restoring the node after each, with zero wrong or stuck requests |
| **11** | Benchmarks and hardening. Rebalancing only if everything above is done | Every question in section 11 answered with a measurement |
| **12** | Buffer; demo rehearsal; report | Full demo succeeds 5 times in a row |

**If you fall behind,** cut in this order: rebalancing, dashboard polish, prompt chunking, then drop from 14B to 7B. Never cut recovery or the parity tests; they are the project.

### Splitting the work (4 people)

| Role | Owns | Helps with |
|---|---|---|
| Engine | Patch, splitter, `Stage`, parity tests | Recovery replay |
| Network | Protocol, sockets, heartbeats, epochs | Fault tests |
| Scheduler | Queue, groups, planner, recovery sequence | Benchmarks |
| Platform | CI, HTTP API, dashboard, benchmark scripts | Laptop setup |

Everyone does weeks 1–3 together. For your resume, aim for **Engine** or **Scheduler**, where the hardest and most explainable work is.

---

## 10. Testing

| Test | How | Pass condition |
|---|---|---|
| Split parity | Full vs chunked, same machine, greedy | Bit-identical logits |
| Network parity | Full vs 4 nodes, same build flags | Identical tokens on the fixed prompt set |
| Isolation | 8 different prompts at once vs each alone | No text from one user in another's output |
| Protocol | Random split points in the byte stream; corrupted CRC; old epoch | Handled or rejected, never crashes |
| Recovery parity | Kill at a random step vs uninterrupted run | Identical tokens **and identical logits** for them |
| Stale node | `SIGSTOP`, wait for recovery, then `SIGCONT` | Its messages are rejected |
| Leak | 500 short requests | Memory returns to the baseline |

Three warnings:

- **Compare logits, not only tokens.** With Qwen2.5-1.5B and a recovery that replays only the last activation, all 96 tokens after the crash were still right, but no logits were (off by up to 4.05) **[Tested]**. A token comparison would have passed that bug. `prism_coord` and `prism_single` write the logit of every token for this reason.

- **Include a negative control.** Run recovery with replay disabled and confirm the logit comparison *fails*. Otherwise you do not know that the test can detect a bug.
- **Batch shape must not change any bits.** It does when llama.cpp may choose its faster kernels (section 1, row 8), so keep `exact` on. Test prompts must include some longer than 64 tokens, or the attention kernel is never exercised. The parity test compares each request alone with the same request in a shared batch. If that fails on a new CPU or build, fix it before trusting any recovery result.

---

## 11. Benchmarks

Report the median and p95 of at least 10 runs. Record laptop models, RAM, build flags and commit.

| Question | Measure | Compare with |
|---|---|---|
| Does overlap work? | Total tokens/s at 1, 2, 4, 8 users | Stock llama.cpp `--rpc` on the same laptops |
| What does a user feel? | Time to first token, time per token, p50/p95 | Same |
| What does splitting cost? | Single-user tokens/s | One 16 GB laptop running the full model |
| How fast is recovery? | Kill → next token, at 256, 1,024 and 2,048 tokens of context | Restarting the request |
| Where does the time go? | Detect / load / replay / resume, separately | – |
| What does logging cost? | Tokens/s and memory with the log on and off | – |

**Expect** recovery time to grow with context length, since replay is a prompt-sized computation through the lost layers. Detection may dominate for short chats. Show that breakdown as a stacked bar chart; it is the best figure in the report.

**What stock `--rpc` does on failure:** run the same kill test on it and record the crash. That one comparison explains the project in ten seconds.

---

## 12. Risks

| Risk | Likelihood | Response |
|---|---|---|
| C++ learning curve eats the schedule | High | Shared weeks 1–3; small interfaces; run AddressSanitizer in CI from week 2 |
| Memory too tight on 8 GB laptops | High | Measure in week 5; lower the user cap; get at least two 16 GB laptops |
| Replay is too slow at 14B. On an Apple M4, 1.5B in `exact` mode reads prompts at only 46–62 tokens/s, against 114 without it **[Tested]**. Scaled by file size, one lost node with two 14B chunks needs roughly 40 s per 1,000 tokens of context, added up over all users **[Estimate]** | High | Measure in week 5, before building on it. Chunks on different nodes already replay at the same time. Then: use bigger replay batches, lower the context cap, or give up bit-exactness openly |
| `exact` mode makes prompts or generation too slow (generation was no slower on the M4) | Medium | Measure in week 5. If it is, give up bit-exactness openly, and compare tokens instead |
| Mixed CPUs break parity | Medium | Identical flags; `HELLO` refuses mismatches |
| Race conditions during recovery | High | One coordinator thread owns all plan changes; epochs on every message |
| Slow generation in the demo | Medium | Show total throughput and recovery, not single-user speed |
| Lab network is unreliable | Medium | Bring your own gigabit switch and cables |

---

## 13. Demo script

1. Show one 8 GB laptop struggling to run the 14B model alone.
2. Start the 4-node cluster and open four chats at once.
3. Point to the dashboard showing who owns which chunk.
4. **Force a laptop off mid-answer** by holding its power button (unplugging does nothing while it has a battery). The chats pause, then continue.
5. Show the measured recovery breakdown.
6. Run the same kill on stock `--rpc`, and show the crash.

Record a backup video in week 11.

---

## 14. Resume line

Fill in only with measured numbers:

> Built a fault-tolerant distributed inference engine in C++ on llama.cpp that serves a 14B LLM across 4 commodity laptops; recovers in-progress generations from node failure in **X s** (p95) with token-exact output, and reaches **Y×** single-stream throughput under **N** concurrent users.

**Be ready to explain:** why the last activation alone is not enough to recover; why epochs are needed; why one user does not get faster; how this compares with Petals.

---

## 15. First five days

| Day | Do this |
|---|---|
| 1 | Agree on the section 1 changes. List every laptop's RAM, CPU and OS |
| 2 | Clone and pin llama.cpp; build it on every laptop with the same flags, plus `-DGGML_RPC=ON` for the day 3 baseline only |
| 3 | Run stock `--rpc` across two laptops, then kill one and save the output |
| 4 | Read `src/models/qwen2.cpp` and trace one layer from start to finish |
| 5 | Build this repo on every laptop, run its tests, and start the week 1 socket exercise |
