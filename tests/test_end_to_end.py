#!/usr/bin/env python3
"""test_end_to_end.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl]

Week 4 gate: worker processes connected over TCP give the same tokens, and the
same logit for each of them, as the unsplit model in one process. It also checks
that a run survives losing a worker, and how quickly that is noticed.
"""
import json
import signal
import sys
import tempfile
import time
from pathlib import Path

from cluster_tools import Coordinator, single, tiny_prompts, workers

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
MAX_TOKENS, LONG = 32, 400


def compare(name: str, got: list[dict], want: list[dict]) -> None:
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g == w, f"{name}: prompt {i} differs\n  cluster {g}\n  single  {w}"
    print(f"{name}: {len(want)} prompts, {sum(len(w['tokens']) for w in want)} tokens, all identical", flush=True)


def parity(prompts: Path, want: list[dict]) -> None:
    for n in (1, 2, 3):
        c = Coordinator(BIN, SHARDS, n, "--prompts", prompts, "--max-tokens", MAX_TOKENS)
        with workers(BIN, SHARDS, c.address, n):
            compare(f"{n} node(s)", c.finish(), want)
            if n == 2:
                # The same workers must be able to serve the next coordinator.
                again = Coordinator(BIN, SHARDS, n, "--prompts", prompts, "--max-tokens", MAX_TOKENS, listen=c.address)
                compare("2 nodes, coordinator restarted", again.finish(), want)
                assert "epoch 2:" in again.text(), again.text()


def lost_worker(prompts: Path, want: list[dict], sig: signal.Signals, reason: str, limit: float) -> None:
    c = Coordinator(BIN, SHARDS, 2, "--prompts", prompts, "--max-tokens", LONG)
    with workers(BIN, SHARDS, c.address, 2) as ps:
        first = c.p.stdout.readline()  # the first answer is out, the next one is being generated
        ps[1].send_signal(sig)
        t0 = time.time()
        c.wait_for(f"lost node node1: {reason}")
        took = time.time() - t0
        assert took < limit, f"took {took:.1f} s"
        print(f"{sig.name}: noticed in {took:.2f} s", flush=True)
        compare(f"{sig.name}, one worker left", [json.loads(first), *c.finish()], want)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prompts = Path(tmp) / "prompts.jsonl"
        given = Path(sys.argv[4]).read_text() if len(sys.argv) > 4 else None
        prompts.write_text(given or "".join(json.dumps(p) + "\n" for p in tiny_prompts()))
        want = single(BIN, MODEL, prompts, MAX_TOKENS)
        # A model that says the same thing to everyone would hide mix-ups.
        assert len(want) >= 20 and len({tuple(w["tokens"]) for w in want}) > len(want) * 3 // 4
        # Different sequence count and piece size: this must not change any bits.
        compare("single, other batch shape", single(BIN, MODEL, prompts, MAX_TOKENS, "--seqs", "3", "--piece", "50"), want)
        parity(prompts, want)
        if given is None:
            want = single(BIN, MODEL, prompts, LONG)
            lost_worker(prompts, want, signal.SIGKILL, "connection closed", 2)
            lost_worker(prompts, want, signal.SIGSTOP, "no heartbeat", 5)
    print("end to end: ok")


if __name__ == "__main__":
    main()
