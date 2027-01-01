#!/usr/bin/env python3
"""test_recovery.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl]

Week 8 gate: chunks lose their state and are rebuilt, often on another node,
while 8 users are being answered. Every answer must still be the same, logit for
logit, as on the unsplit model that nothing ever happened to. Comparing tokens
alone would miss a bad recovery (plan section 10).
"""
import json
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cluster_tools import Api, Coordinator, ask, parse, single, tiny_prompts, workers

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
NODES, CHUNKS = 4, 8


class Mover:
    """Knows who owns what, and moves chunks the way failures would."""

    def __init__(self, api: Api, seed: int):
        self.api, self.rng, self.reports = api, random.Random(seed), []
        self.owner = [f"node{c * NODES // CHUNKS}" for c in range(CHUNKS)]

    def move(self, to: dict[int, str]) -> dict:
        status, report = self.api.call("POST", "/debug/move", {"chunks": {str(c): n for c, n in to.items()}})
        assert status == 200, report
        for c, n in to.items():
            self.owner[c] = n
        assert set(to) <= set(report["rebuilt"]), (to, report)
        self.reports.append(report)
        return report

    def random_move(self) -> None:
        kind, nodes = self.rng.randrange(4), sorted(set(self.owner))
        if kind == 0:  # one chunk, possibly rebuilt where it is
            self.move({self.rng.randrange(CHUNKS): f"node{self.rng.randrange(NODES)}"})
        elif kind == 1:  # several unrelated chunks at once
            self.move({c: f"node{self.rng.randrange(NODES)}" for c in self.rng.sample(range(CHUNKS), 3)})
        elif len(nodes) > 1:  # everything a node has goes to the others, as if it had died
            dead = self.rng.choice(nodes)
            others = [f"node{n}" for n in range(NODES) if f"node{n}" != dead]
            lost = [c for c in range(CHUNKS) if self.owner[c] == dead]
            report = self.move({c: self.rng.choice(others) for c in lost})
            # The logs must be enough: survivors never have to rebuild their own chunks.
            assert report["rebuilt"] == lost, (lost, report)


def gate(api: Api, prompts: list[dict], want: list[dict], max_tokens: int, moves: int) -> None:
    mover, done = Mover(api, seed=8), threading.Event()

    def users() -> None:
        try:
            # Repeat until enough moves have happened in the middle of answers.
            while len(mover.reports) < moves:
                with ThreadPoolExecutor(8) as pool:
                    got = list(pool.map(lambda p: ask(api, p, max_tokens, True), prompts))
                for i, (g, w) in enumerate(zip(got, want, strict=True)):
                    assert g == w, f"prompt {i} differs after {len(mover.reports)} moves\n  got  {g}\n  want {w}"
        finally:
            done.set()

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(users)
        while not done.is_set():
            t0 = time.time()
            mover.random_move()
            # Leave time for answers, however slow this machine is.
            time.sleep(0.01 + mover.rng.random() * 3 * (time.time() - t0))
        job.result()
    r = mover.reports
    assert {c for x in r for c in x["rebuilt"]} == set(range(CHUNKS)), "some chunk was never rebuilt"
    mid_step = sum(x["rolled_back"] > 0 for x in r)
    assert mid_step > 0, "no move ever had to roll anything back"
    print(f"{len(r)} moves during answers, {mid_step} of them with work to roll back, {sum(x['replayed'] for x in r)} rows replayed: "
          "all answers identical", flush=True)


def timing(api: Api, vocab: int) -> None:
    """Where the time goes, for one request at a few context lengths."""
    for n in (256, 1024, 1900):
        body = {"prompt": [(p * 31 + 5) % vocab for p in range(n)], "max_tokens": 100, "temperature": 0}
        s = api.stream("/v1/completions", body)
        next(s)
        status, r = api.call("POST", "/debug/move", {"chunks": {"4": "node1", "5": "node3"}})
        assert status == 200, r
        list(s)
        print(f"context {n}: " + ", ".join(f"{k[:-3]} {r[k]:.0f} ms" for k in ("load_ms", "rollback_ms", "replay_ms", "verify_ms")), flush=True)
        api.call("POST", "/debug/move", {"chunks": {"4": "node2", "5": "node2"}})


def bad_moves(api: Api) -> None:
    for body in ("", "{}", {"chunks": {}}, {"chunks": {"8": "node0"}}, {"chunks": {"-1": "node0"}}, {"chunks": {"x": "node0"}},
                 {"chunks": {"1": "nobody"}}, {"chunks": {"1": 5}}, {"chunks": []}):
        status, answer = api.call("POST", "/debug/move", body)
        assert status == 400, (body, status, answer)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        real = len(sys.argv) > 4
        prompts = parse(Path(sys.argv[4]).read_text()) if real else tiny_prompts()
        max_tokens, moves = (24, 8) if real else (100, 60)
        file = Path(tmp) / "prompts.jsonl"
        file.write_text("".join(json.dumps(p) + "\n" for p in prompts))
        want = single(BIN, MODEL, file, max_tokens)
        c = Coordinator(BIN, SHARDS, NODES, "--http", "127.0.0.1:0", "--debug", "on", "--rebalance", "off")
        with workers(BIN, SHARDS, c.address, NODES):
            api = Api(c.wait_for(r"serving HTTP on (\S+)"))
            timing(api, 512)
            bad_moves(api)
            gate(api, prompts, want, max_tokens, moves)
            api.wait_idle()
            assert c.p.poll() is None, c.text()
            c.stop()
        # Without the option, the endpoint must not exist.
        c = Coordinator(BIN, SHARDS, 1, "--http", "127.0.0.1:0")
        with workers(BIN, SHARDS, c.address, 1):
            conn, r = Api(c.wait_for(r"serving HTTP on (\S+)")).open("POST", "/debug/move", {"chunks": {"1": "node0"}})
            assert r.status == 404
            conn.close()
            c.stop()
    print("recovery: ok")


if __name__ == "__main__":
    main()
