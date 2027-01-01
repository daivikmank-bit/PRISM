#!/usr/bin/env python3
"""test_failover.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl [FAULTS]]

Week 9 gate: worker processes are killed (their sockets close at once) or frozen
(as after a power cut: nothing closes, only heartbeats stop) at random moments
while 8 users are being answered. Nobody steps in, and every answer must still be
the same, logit for logit, as on the unsplit model.
"""
import json
import random
import re
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cluster_tools import Api, Coordinator, ask, parse, single, start_worker, tiny_prompts, workers

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
NODES = 4


class Saboteur:
    def __init__(self, c: Coordinator, ps: list, seed: int):
        self.c, self.ps, self.rng, self.faults = c, ps, random.Random(seed), 0

    def hit(self, nodes: list[int], freeze: bool) -> int:
        """Takes the nodes down at the same moment. Returns where the log was."""
        mark = len(self.c.text())
        for n in nodes:
            self.ps[n].send_signal(signal.SIGSTOP if freeze else signal.SIGKILL)
        self.faults += 1
        return mark

    def restore(self, n: int, freeze: bool, mark: int) -> None:
        if freeze:
            self.ps[n].send_signal(signal.SIGCONT)  # still the old process, full of old work
        else:
            self.ps[n].wait()
            self.ps[n] = start_worker(BIN, SHARDS, self.c.address, n)
        self.c.wait_for(f"node node{n} joined", mark)

    def busy_nodes(self) -> list[int]:
        """Nodes that have chunks; losing a spare needs no recovery."""
        owner = dict(re.findall(r"chunk (\d+) -> node node(\d)", self.c.text()))
        return sorted({int(n) for n in owner.values()})

    def round(self) -> None:
        kind, freeze = self.rng.randrange(4), self.rng.random() < 0.4
        down = [self.rng.choice(self.busy_nodes())]
        if kind == 0:  # two at once
            down.append(self.rng.choice([n for n in range(NODES) if n not in down]))
        mark = self.hit(down, freeze)
        if kind == 1:  # a second loss, most likely while the first is being repaired
            self.c.wait_for(f"lost node node{down[0]}", mark)
            time.sleep(self.rng.random() * 0.05)
            down.append(self.rng.choice([n for n in range(NODES) if n not in down]))
            self.hit(down[1:], freeze)
        for n in down:
            self.c.wait_for(f"lost node node{n}", mark)
        self.c.wait_for("recovered in", mark)
        for n in down:
            self.restore(n, freeze, mark)
        time.sleep(self.rng.random() * 0.3)


def gate(c: Coordinator, ps: list, api: Api, prompts: list[dict], want: list[dict], max_tokens: int, faults: int) -> None:
    bad, done = Saboteur(c, ps, seed=9), threading.Event()

    def users() -> None:
        try:
            while bad.faults < faults:
                with ThreadPoolExecutor(8) as pool:
                    got = list(pool.map(lambda p: ask(api, p, max_tokens, True), prompts))
                for i, (g, w) in enumerate(zip(got, want, strict=True)):
                    assert g == w, f"prompt {i} differs after {bad.faults} faults\n  got  {g}\n  want {w}"
        finally:
            done.set()

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(users)
        try:
            while not done.is_set() and bad.faults < faults:
                bad.round()
            n = bad.faults
        finally:
            bad.faults = faults  # lets the users stop if something went wrong here
            for p in ps:  # a frozen process cannot be left behind
                p.send_signal(signal.SIGCONT)
        job.result()
    text = c.text()
    again = text.count("starting the recovery again")
    print(f"{n} faults during answers, {text.count('recovered in')} recoveries, {again} of them hit by another loss: "
          "all answers identical", flush=True)


def too_little_memory() -> None:
    """Two nodes that can just hold the model between them. Losing one must pause
    the answers until it is back, and then they must go on as if nothing happened."""
    manifest = json.loads((Path(SHARDS) / "manifest.json").read_text())
    need = sum(c["memory_bytes"] + c["kv_bytes_per_token"] * 2 * 2048 for c in manifest["chunks"]) / 2**20
    limit = ["--memory", int(need * 0.75) + 1]
    prompt = {"tokens": [5, 6, 7]}
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "p.jsonl"
        file.write_text(json.dumps(prompt) + "\n")
        want = single(BIN, MODEL, file, 1500)[0]
    c = Coordinator(BIN, SHARDS, 2, "--http", "127.0.0.1:0", "--seqs", 2)
    with workers(BIN, SHARDS, c.address, 2, *limit) as ps, ThreadPoolExecutor(1) as pool:
        api = Api(c.wait_for(r"serving HTTP on (\S+)"))
        answer = pool.submit(ask, api, prompt, 1500, True)
        while api.health()["active"] != 1:
            time.sleep(0.002)
        ps[0].kill()
        ps[0].wait()
        c.wait_for("does not fit on the remaining nodes")
        time.sleep(0.5)
        assert not answer.done() and api.health()["active"] == 1
        ps[0] = start_worker(BIN, SHARDS, c.address, 0, *limit)
        assert answer.result(timeout=60) == want
        c.stop()
    print("not enough memory: the answer waited for the node to come back", flush=True)

    c = Coordinator(BIN, SHARDS, 1, "--http", "127.0.0.1:0", "--seqs", 2)
    with workers(BIN, SHARDS, c.address, 1, *limit):
        c.p.wait(timeout=30)
        assert c.p.returncode == 1 and "but may use only" in c.text(), c.text()
        c.stop()


def main() -> None:
    real = len(sys.argv) > 4
    prompts = parse(Path(sys.argv[4]).read_text()) if real else tiny_prompts()
    faults = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    max_tokens = 24 if real else 200
    if not real:
        too_little_memory()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "prompts.jsonl"
        file.write_text("".join(json.dumps(p) + "\n" for p in prompts))
        want = single(BIN, MODEL, file, max_tokens)
    c = Coordinator(BIN, SHARDS, NODES, "--http", "127.0.0.1:0")
    with workers(BIN, SHARDS, c.address, NODES) as ps:
        api = Api(c.wait_for(r"serving HTTP on (\S+)"))
        gate(c, ps, api, prompts, want, max_tokens, faults)
        api.wait_idle()
        # Also while nobody is asking anything. All four are alive again, so the
        # chunks must first be spread as they were at the start.
        def layout() -> str:
            return "".join(str(x["node"])[-1] for x in api.call("GET", "/metrics")[1]["chunks"])

        def wait_for(want_layout: str) -> None:
            end = time.time() + 30
            while (m := api.call("GET", "/metrics")[1])["state"] != "serving" or layout() != want_layout:
                assert time.time() < end, m
                time.sleep(0.05)
        wait_for("00112233")
        mark = len(c.text())
        ps[0].kill()
        c.wait_for("recovered in", mark)
        assert ask(api, prompts[3], max_tokens, False) == want[3]
        ps[0].wait()
        ps[0] = start_worker(BIN, SHARDS, c.address, 0)
        wait_for("00112233")
        m = api.call("GET", "/metrics")[1]
        assert m["latest"][-1]["cause"] == "balanced" and m["latest"][-2]["lost"] == ["node0"], m["latest"]
        assert ask(api, prompts[3], max_tokens, False) == want[3]
        print("a node that came back got its chunks again", flush=True)
        assert c.p.poll() is None, c.text()
        c.stop()
    print("failover: ok")


if __name__ == "__main__":
    main()
