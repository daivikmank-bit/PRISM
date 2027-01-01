# Where to continue

Written on 1 January 2027, after week 10. Read this first, then the section of
[imp_plan.md](imp_plan.md) for the week you are starting. Update or delete this
file when it is out of date.

## State

| Week | Code | Gate |
|---|---|---|
| 1–4, 6, 8, 9, 10 | written | passes on one machine only |
| 5: 14B model on 4 nodes | nothing new needed, as far as we know | **not run** |
| 7: overlapping groups | **not written** | not run |
| 11: benchmarks, hardening | only `bench/fault_run.py` | not started |
| 12: demo, report | – | not started |

Nothing has run on separate laptops or with the 14B model yet. All development was
on one Apple M4 laptop, and CI tests Linux x86. Measured results are in
the progress paragraph of plan section 9 and in `bench/results/`.

## Start here

1. Build and run the tests (README, "Build and test"). All 12 must pass. Without
   them passing, no later measurement means anything.
2. If laptops are available, do these in order, because each depends on the one
   before:
   1. The week 4 check on two laptops: `--prompts bench/prompts.jsonl`, compared with
      `prism_single` (end of the README).
   2. Week 5: split the 14B model and run it on four laptops. Fill in the memory
      table and measure prompt speed, generation speed and one recovery.
   3. `bench/fault_run.py --http ... --commands ...` with 50 kills. This remote mode
      has never been tried; only the mode that starts local workers has.
   4. Hold the power button of one laptop during an answer. Killing a process closes
      its connection; a power cut does not, so it takes about 2 s longer to notice.
3. If there are no laptops yet, write the benchmark script below and try it on the
   1.5B model. Week 7 can be written too, but its gate needs separate laptops.

## Week 11: what to build

- `bench/run.py`, for the questions in plan section 11: total tokens/s with 1, 2, 4
  and 8 users; time to first token and per token (median, p95); single-user speed
  against `prism_single`; and the recovery breakdown at 256, 1,024 and 2,048 tokens of
  context. Use at least 10 runs each. `/metrics` already gives load, rollback, replay
  and verify times. Detection time is not in it: measure it from the moment of the kill.
- A switch to turn the activation log off, for the question what logging costs.
  There is none yet.
- The same kill on stock llama.cpp `--rpc`, to record how it fails.
- Hardening: see the known limits below.
- Rebalancing was planned for this week. A simple version exists: it spreads chunks
  evenly when no answer has run for 2 s.

## Decisions to make

- **Is recovery fast enough?** This is the main risk. Replay is nearly all of it,
  and it grows with the context of all users together. The estimate for 14B is about
  40 s per 1,000 tokens. Measure it first. The options are bigger replay batches,
  a lower `--ctx` or `--seqs`, or giving up bit-exact results (`exact` mode halves the
  prompt speed on the M4).
- **Is week 7 still worth it?** Batching alone did not raise total speed on one
  machine (25 tokens/s with 1 user, 24 with 8). Decide after the week 5 numbers.

## Known limits

- If the coordinator dies, everything stops.
- If two live workers cannot reach each other, the coordinator stops. So it does when
  a worker reports an error of its own, such as a failed load.
- The dashboard and the API have no password. Use a trusted network.
- Under constant load, chunks are not spread again after a worker returns.
- All workers need the same OS, compiler version and build flags, or they are refused.

## Things that cost time before

- Compare logits, not only tokens. Tokens can stay right when the state is wrong.
- Give every new check a control: break something on purpose and see it fail.
- A kill proves something only if answers are moving. The first version of the week 10
  run killed workers before any token existed, and would have passed.
- Before timing anything, plug the laptop in, turn low power mode off and close
  other programs. The 1.5B timings of week 10 were taken without this.
- Shard folders made before week 9 must be split again with `tools/split_gguf.py`.
- Never commit changes inside `third_party/llama.cpp`. CMake applies the patch, so
  the submodule always looks modified.
