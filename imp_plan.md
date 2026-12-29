# PRISM: Implementation Plan

**Goal:** serve a 14B model across 4 ordinary laptops, to several users at once, and keep an answer going when a laptop is switched off mid-sentence.

**Committed scope:** pipeline split, concurrent users, mid-generation recovery.
**Stretch:** live rebalancing when a node joins or leaves.
**Duration:** 12 weeks, including the learning phase in the proposal.

Labels used below:

- **[Tested]**: run on llama.cpp commit `4ce0974` (28 Dec 2026) with a tiny random-weight Qwen2 model on one machine. This proves the mechanism, not performance on real hardware.
- **[Source]**: read directly in that commit's code.
- **[Estimate]**: arithmetic from model dimensions. Replace it with a measurement as soon as you have one.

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
    | tokens                                                          ^ logits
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

**Why chunks:** a node normally hosts two. When it dies, its two chunks go to two different survivors. Recovery never merges models; it just starts another stage instance. This is the exact operation tested in section 5.

### Failure assumptions

| Covered | Not covered |
|---|---|
| One worker node lost at a time (crash, power-off, cable pulled) | Coordinator failure (single point of failure, stated openly) |
| A frozen node that wakes up later (rejected by epoch) | Two simultaneous failures: affected requests restart from the token log |
| | Malicious nodes, encryption, authentication. Use a private LAN only |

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
| One node dead, chunks spread over two survivors | up to ~4.8 GB | Yes, but tight |

Activation logs and compute buffers are extra: 8 users at full context add about 320 MB per hop. Start with **8 users × 2,048 tokens** as the hard cap and enforce it at admission. Measure actual memory in week 5, with weight repacking (`GGML_CPU_REPACK`) both on and off, because repacked weights may no longer be shared with the memory-mapped file.

---

## 4. Running a slice of layers

libllama has no public "run layers 6 to 11" call, but the pieces exist: a batch accepts embeddings instead of tokens, and a context can return embeddings instead of logits. Only the end of the graph needs changing.

**Patch to `src/models/qwen2.cpp` [Tested]:**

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
3. Keep `token_embd` in every chunk for now, because the graph builder needs it to exist. Removing it from later chunks is a week 11 optimisation.
4. Keep `output_norm` and `output` only in the last chunk.
5. Write a manifest with the layer range and SHA-256 of each file.

**Context settings:**

| Stage | Input | `embeddings` | `pooling_type` | Rows to output |
|---|---|---|---|---|
| First | tokens | true | NONE | all |
| Middle | embeddings | true | NONE | all |
| Last | embeddings | false | NONE | last token of each sequence |

**Pin the commit.** `llama_batch_init` and `llama_decode` are already deprecated in favour of `llama_batch_ext` and `llama_process`. Do not upgrade llama.cpp mid-project.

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
| Token IDs per request | Coordinator | Out of scope |
| Activations sent over hop *i* | The sending stage | Rebuilt automatically when that stage replays its own input. Logs are needed only for hops between nodes |
| KV cache | The stage itself, never copied | Rebuilt by replay |
| All chunk files | Every node's local disk (~9 GB) | Already present on survivors |

### Recovery sequence

```
1. DETECT    coordinator misses N heartbeats, or the socket drops
2. FENCE     epoch += 1; survivors drop any message from an older epoch
3. PAUSE     stop admitting requests; survivors finish or abandon their current batch
4. ROLL BACK every survivor trims each sequence to the last token the coordinator committed
5. REPLACE   give each dead chunk to the survivor with the most free memory; load it from disk
6. REPLAY    for each active request, the previous stage sends its log; the new stage rebuilds its KV
7. VERIFY    all stages report the same last position for each sequence
8. RESUME    publish the new plan; continue from the next token
```

Step 4 is easy to forget. At the moment of failure, earlier stages may already have processed a token that later stages never saw. Use `llama_memory_seq_rm` to trim them back. If the dead node held two consecutive chunks, replay the first one fully before the second, since the first regenerates the second's input.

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

---

## 7. Wire protocol

TCP with `TCP_NODELAY`, little-endian, fixed 48-byte header, then the payload.

```c
struct prism_hdr {        // 48 bytes
    uint32_t magic;       // 'PRSM'
    uint16_t version;
    uint16_t type;        // see the table below
    uint64_t epoch;       // plan number; reject if older than current
    uint64_t batch_id;    // increases per step; makes duplicates detectable
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t dtype;       // 0 = f32, 1 = f16
    uint32_t meta_len;    // bytes of per-token {seq_id, pos} entries
    uint32_t data_len;    // bytes of tensor data
    uint32_t crc32;       // over meta + data
};
```

| Type | Direction | Purpose |
|---|---|---|
| `HELLO` | node → coordinator | Node ID, RAM, CPU flags, commit, chunk hashes. **Refuse mismatched builds** |
| `HEARTBEAT` | node → coordinator | Liveness, free memory, queue depth |
| `PLAN` | coordinator → node | New epoch and chunk assignment |
| `ACT` | stage → stage | Activations for one batch |
| `LOGITS` | last stage → coordinator | Logits for sampling |
| `TRIM` | coordinator → node | Cut a sequence back to a position |
| `REPLAY` | coordinator → node | Send the log for a sequence to a new stage |
| `SEQ_END` | coordinator → node | Free the KV cache and logs |

**Build every node the same way,** for example `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`. With `GGML_NATIVE=ON`, mixed laptops produce slightly different numbers and you will chase bugs that are not there. All nodes should run Linux; test WSL2 networking early if anyone must stay on Windows.

---

## 8. Repository layout

```
prism/
  third_party/llama.cpp        # pinned submodule + patches/0001-stage-shard.patch
  tools/split_gguf.py          # shard splitter
  src/
    common/   protocol.{h,cpp}  socket.{h,cpp}  log.{h,cpp}
    worker/   stage.{h,cpp}     activation_log.{h,cpp}  worker_main.cpp
    coord/    planner.{h,cpp}   scheduler.{h,cpp}  membership.{h,cpp}
              recovery.{h,cpp}  http_api.{h,cpp}   coord_main.cpp
  dashboard/                   # plain HTML/JS polling /metrics
  tests/      parity/  protocol/  fault/
  bench/      run.py  prompts.jsonl  results/
```

Core interface:

```cpp
class Stage {                       // one chunk + its KV cache
public:
    Stage(const std::string & shard, StageRole role, const StageConfig & cfg);
    Output decode(const Batch & in);              // tokens or activations in
    void   trim(int seq, int last_pos);           // drop everything after last_pos
    void   clear(int seq);
    int    last_pos(int seq) const;
};
```

---

## 9. Week-by-week plan

Each week ends with a gate. If a gate fails, fix it before moving on.

| Week | Build | Gate |
|---|---|---|
| **1** | C++ basics; client/server socket exercise that sends an array and returns it transformed | Survives 10,000 messages, including partial reads |
| **2** | Git and CI; add heartbeats and "dead after N missed" to the exercise | Kill and freeze (`SIGSTOP`) are both detected |
| **3** | LLM basics; build the pinned llama.cpp; run a 1.5B Qwen2.5 model; apply the patch; write the splitter | **3 chunks in one process give bit-identical logits to the full model** |
| **4** | Protocol, worker and coordinator; static 2-node split with a small model | Same tokens as one machine on 20 prompts, over the network |
| **5** | 4 nodes, 8 chunks, 14B model; memory and speed baselines | 14B answers correctly; memory table filled with real numbers |
| **6** | Several sequences per batch; admission cap; streaming HTTP API | 4 users at once, no output mixed between users |
| **7** | Overlapping groups; prompt chunking | Total tokens/s with 4 groups clearly beats 1 group |
| **8** | Activation log, epochs, trim; recovery with a manual trigger | Rebuilt stage gives the same tokens as an uninterrupted run |
| **9** | Automatic detection, chunk reassignment, full recovery | Power off any worker mid-answer, and all active answers complete |
| **10** | Integration; dashboard; scripted fault runs | 50 random kills, zero wrong or stuck requests |
| **11** | Benchmarks and hardening. Rebalancing only if everything above is done | All tables in section 11 filled |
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
| Recovery parity | Kill at a random step vs uninterrupted run | Identical tokens |
| Stale node | `SIGSTOP`, wait for recovery, then `SIGCONT` | Its messages are rejected |
| Leak | 500 short requests | Memory returns to the baseline |

Two warnings:

- **Include a negative control.** Run recovery with replay disabled and confirm the parity test *fails*. Otherwise you do not know that the test can detect a bug.
- **Batch shape may change low-order bits.** If a batched run differs slightly from a single run, compare logits with a tolerance before assuming a bug, and compare recovered runs only with uninterrupted runs that used the same batching.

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
| 2 | Clone and pin llama.cpp; build it on every laptop with the same flags |
| 3 | Run stock `--rpc` across two laptops, then kill one and save the output |
| 4 | Read `src/models/qwen2.cpp` and trace one layer from start to finish |
| 5 | Set up the repo, CI and the week 1 socket exercise |
