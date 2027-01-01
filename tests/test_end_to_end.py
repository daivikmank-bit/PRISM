#!/usr/bin/env python3
"""test_end_to_end.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl]

Week 4 gate: worker processes connected over TCP give the same tokens, and the
same logit for each of them, as the unsplit model in one process. It also checks
that losing a worker ends the run with an error instead of a hang.
"""
import json
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
MAX_TOKENS = "32"
TIMEOUT = 600


def tiny_prompts() -> list[dict]:
    """20 prompts from 1 to 305 tokens, so some need several 128-token pieces."""
    return [{"tokens": [(i * 97 + p * 31 + 5) % 512 for p in range(1 + 16 * i)]} for i in range(20)]


def parse(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def single(prompts: Path, *extra: str) -> list[dict]:
    r = subprocess.run([BIN / "prism_single", "--model", MODEL, "--prompts", prompts, "--max-tokens", MAX_TOKENS, *extra],
                       stdout=subprocess.PIPE, check=True, timeout=TIMEOUT)
    return parse(r.stdout.decode())


class Coordinator:
    def __init__(self, prompts: Path, nodes: int, listen: str = "127.0.0.1:0", max_tokens: str = MAX_TOKENS):
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log")
        self.p = subprocess.Popen(
            [BIN / "prism_coord", "--listen", listen, "--shards", SHARDS, "--nodes", str(nodes),
             "--prompts", prompts, "--max-tokens", max_tokens], stdout=subprocess.PIPE, stderr=self.log)
        self.address = self.wait_for(r"listening on (\S+)")

    def text(self) -> str:
        return Path(self.log.name).read_text()

    def wait_for(self, pattern: str) -> str:
        end = time.time() + 60
        while time.time() < end:
            if m := re.search(pattern, self.text()):
                return m[1] if m.groups() else m[0]
            if self.p.poll() is not None:
                break
            time.sleep(0.02)
        raise AssertionError(f"coordinator never logged {pattern!r}:\n{self.text()}")

    def finish(self) -> list[dict]:
        out, _ = self.p.communicate(timeout=TIMEOUT)
        assert self.p.returncode == 0, self.text()
        return parse(out.decode())


@contextmanager
def workers(address: str, n: int):
    ps = [subprocess.Popen([BIN / "prism_worker", "--id", f"node{i}", "--coord", address, "--listen", "127.0.0.1:0", "--shards", SHARDS])
          for i in range(n)]
    try:
        yield ps
        assert all(p.poll() in (None, -signal.SIGKILL) for p in ps), "a worker exited by itself"
    finally:
        for p in ps:
            p.kill()
            p.wait()


def compare(name: str, got: list[dict], want: list[dict]) -> None:
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g == w, f"{name}: prompt {i} differs\n  cluster {g}\n  single  {w}"
    print(f"{name}: {len(want)} prompts, {sum(len(w['tokens']) for w in want)} tokens, all identical", flush=True)


def parity(prompts: Path, want: list[dict]) -> None:
    for n in (1, 2, 3):
        c = Coordinator(prompts, n)
        with workers(c.address, n):
            compare(f"{n} node(s)", c.finish(), want)
            if n == 2:
                # The same workers must be able to serve the next coordinator.
                again = Coordinator(prompts, n, listen=c.address)
                compare("2 nodes, coordinator restarted", again.finish(), want)
                assert "epoch 2:" in again.text(), again.text()


def lost_worker(prompts: Path, sig: signal.Signals, reason: str, limit: float) -> None:
    c = Coordinator(prompts, 2, max_tokens="1500")
    with workers(c.address, 2) as ps:
        assert c.p.stdout.readline()  # the first answer is out, the next one is being generated
        ps[1].send_signal(sig)
        t0 = time.time()
        c.p.communicate(timeout=60)
        took = time.time() - t0
        assert c.p.returncode == 1 and re.search(f"stopped: lost node node1: {reason}", c.text()), c.text()
        assert took < limit, f"took {took:.1f} s"
        print(f"{sig.name}: noticed in {took:.2f} s", flush=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prompts = Path(tmp) / "prompts.jsonl"
        given = Path(sys.argv[4]).read_text() if len(sys.argv) > 4 else None
        prompts.write_text(given or "".join(json.dumps(p) + "\n" for p in tiny_prompts()))
        want = single(prompts)
        # A model that says the same thing to everyone would hide mix-ups.
        assert len(want) >= 20 and len({tuple(w["tokens"]) for w in want}) > len(want) * 3 // 4
        # Different sequence count and piece size: this must not change any bits.
        compare("single, other batch shape", single(prompts, "--seqs", "3", "--piece", "50"), want)
        parity(prompts, want)
        if given is None:
            lost_worker(prompts, signal.SIGKILL, "connection closed", 2)
            lost_worker(prompts, signal.SIGSTOP, "no heartbeat", 5)
    print("end to end: ok")


if __name__ == "__main__":
    main()
