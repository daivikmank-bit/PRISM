#!/usr/bin/env python3
"""Kills random workers while users are being answered, and restores each one
before the next kill (plan week 10). Every answer must arrive, and must have the
same tokens and logits as without any fault.

On one machine; this starts the whole cluster itself:
  python bench/fault_run.py --shards shards/ --model full.gguf

On laptops, against a cluster that is running already:
  python bench/fault_run.py --http 192.168.1.10:8080 --commands workers.json
where workers.json says how to kill and restart each worker by its --id:
  {"laptop1": {"kill": "ssh laptop1 pkill -9 prism_worker", "start": "ssh laptop1 ./start_worker.sh"}}
The start command must return while the worker keeps running (nohup ... &). A
worker without an entry is never killed.

The expected answers come from the unsplit model (--model), from a file that
prism_single wrote (--reference), or else from the cluster itself before the
first kill. The last one cannot notice an error the cluster always makes.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from cluster_tools import Api, Coordinator, parse, single, start_worker  # noqa: E402


class LocalWorkers:
    """Worker processes on this machine."""

    def __init__(self, bin_dir: Path, shards: str, address: str, n: int):
        self.start_one = lambda name: start_worker(bin_dir, shards, address, int(name.removeprefix("node")))
        self.ps = {}
        for i in range(n):
            self.start(f"node{i}")

    def can_kill(self, name: str) -> bool:
        return True

    def start(self, name: str) -> None:
        self.ps[name] = self.start_one(name)

    def kill(self, name: str) -> None:
        self.ps[name].kill()
        self.ps[name].wait()

    def stop(self) -> None:
        for p in self.ps.values():
            p.kill()
            p.wait()


class RemoteWorkers:
    """Workers that are started and killed by commands, for example over ssh."""

    def __init__(self, commands: dict):
        self.commands = commands

    def can_kill(self, name: str) -> bool:
        return name in self.commands

    def start(self, name: str) -> None:
        subprocess.run(self.commands[name]["start"], shell=True, check=True, timeout=60)

    def kill(self, name: str) -> None:
        # pkill through ssh can end with an error although it worked, so the
        # coordinator's list of workers decides.
        subprocess.run(self.commands[name]["kill"], shell=True, timeout=60)

    def stop(self) -> None:
        pass


class Users:
    """Keep asking until told to stop. All times are time.time()."""

    def __init__(self, api: Api, prompts: list[dict], want: list[dict], max_tokens: int, n: int):
        self.api, self.prompts, self.want, self.max_tokens = api, prompts, want, max_tokens
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.asked = self.right = 0
        self.problems: list[str] = []
        self.gaps: list[tuple[float, float]] = []  # waits for the next piece of an answer, also for the first
        self.threads = [threading.Thread(target=self.run, daemon=True) for _ in range(n)]
        for t in self.threads:
            t.start()

    def run(self) -> None:
        while not self.stop.is_set():
            with self.lock:
                i = self.asked % len(self.prompts)
                self.asked += 1
            problem = ""
            try:
                got = ask(self.api, self.prompts[i], self.max_tokens, self.gaps)
                if got != (self.want[i]["tokens"], self.want[i]["logits"]):
                    problem = f"wrong: prompt {i}\n  got  {got}\n  want {self.want[i]}"
            except TimeoutError:
                problem = f"stuck: prompt {i}, nothing came for {self.api.timeout} s"
            except Exception as e:  # the run must go on and report it
                problem = f"failed: prompt {i}: {type(e).__name__} {e}"
            with self.lock:
                self.right += not problem
                if problem:
                    self.problems.append(problem)
                    print(problem, flush=True)
            if problem:
                time.sleep(0.5)  # a cluster that is gone refuses at once

    def finish(self) -> None:
        self.stop.set()
        for t in self.threads:
            t.join()

    def longest_gap(self, start: float, end: float) -> float:
        """Of the waits that overlap this time."""
        return max((b - a for a, b in self.gaps if a < end and b > start), default=0.0)


def ask(api: Api, prompt: dict, max_tokens: int, gaps: list) -> tuple[list, list]:
    body = {"prompt": prompt.get("tokens", prompt.get("text")), "max_tokens": max_tokens, "temperature": 0, "return_tokens": True}
    tokens, logits, before, end = [], [], time.time(), None
    for event in api.stream("/v1/completions", body):
        now = time.time()
        gaps.append((before, now))
        before = end = now
        if event == "[DONE]":
            return tokens, logits
        if "error" in event:
            raise RuntimeError(event["error"]["message"])
        for c in event["choices"]:
            tokens += c.get("tokens", [])
            logits += c.get("logits", [])
    raise RuntimeError("the answer was cut off" if end else "there was no answer")


def wait_for(api: Api, what: str, seconds: float, ready):
    end = time.time() + seconds
    while time.time() < end:
        m = api.call("GET", "/metrics")[1]
        if ready(m):
            return m
        time.sleep(0.02)
    raise RuntimeError(f"gave up after {seconds:.0f} s: {what}")


def one_kill(api: Api, workers, users: Users, rng: random.Random, every: float, patience: float) -> dict:
    # A kill proves something only if it hits answers that are moving: without
    # this wait, a slow cluster is killed again before its first step is done.
    work = lambda m: m["tokens"]["in"] + m["tokens"]["out"]  # noqa: E731
    before = work(api.call("GET", "/metrics")[1])
    wait_for(api, "the answers do not move", patience, lambda m: m["state"] == "serving" and work(m) > before)
    time.sleep(rng.uniform(0, 2 * every))
    m = wait_for(api, "the cluster never became ready", patience, lambda m: m["state"] == "serving")
    busy = sorted({c["node"] for c in m["chunks"] if workers.can_kill(c["node"])})
    if not busy:
        raise RuntimeError("no worker that has chunks may be killed")
    name, epoch, t0 = rng.choice(busy), m["epoch"], time.time()
    workers.kill(name)

    def recovered(m: dict) -> list:
        return [r for r in m["latest"] if r["epoch"] > epoch and name in r["lost"]]
    try:
        m = wait_for(api, f"no recovery from the loss of {name}", patience, recovered)
        t1 = time.time()
    finally:
        workers.start(name)
    wait_for(api, f"{name} did not come back", patience, lambda m: any(n["id"] == name and n["alive"] for n in m["nodes"]))
    r = recovered(m)[-1]
    return {"node": name, "from": t0, "to": t1, "chunks": r["rebuilt"], "replayed": r["replayed"],
            "rolled_back": r["rolled_back"], **{k: round(r[k], 1) for k in ("total_ms", "load_ms", "rollback_ms", "replay_ms", "verify_ms")}}


def spread(values: list[float]) -> dict:
    v = sorted(values)
    at = lambda q: v[min(len(v) - 1, int(q * len(v)))]  # noqa: E731
    return {"p50": at(0.5), "p95": at(0.95), "max": v[-1]} if v else {}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kills", type=int, default=50)
    p.add_argument("--users", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--prompts", type=Path, default=ROOT / "bench" / "prompts.jsonl")
    p.add_argument("--every", type=float, default=1.0, help="average seconds that answers move on before the next kill")
    p.add_argument("--stuck", type=float, default=120, help="an answer that is silent for this many seconds counts as stuck")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--model", help="the unsplit model, for the expected answers")
    p.add_argument("--reference", type=Path, help="expected answers written by prism_single")
    p.add_argument("--out", type=Path, help="write the results to this JSON file")
    p.add_argument("--bin", type=Path, default=ROOT / "build")
    p.add_argument("--shards", help="start a cluster on this machine from this folder")
    p.add_argument("--workers", type=int, default=4, help="how many workers to start with --shards")
    p.add_argument("--http", help="use the cluster that serves here instead")
    p.add_argument("--commands", type=Path, help="how to kill and start its workers")
    a = p.parse_args()
    if bool(a.shards) == bool(a.http) or bool(a.http) != bool(a.commands):
        p.error("give either --shards, or --http and --commands")

    prompts = parse(a.prompts.read_text())
    coord = None
    if a.shards:
        coord = Coordinator(a.bin, a.shards, a.workers, "--http", "127.0.0.1:0")
        workers = LocalWorkers(a.bin, a.shards, coord.address, a.workers)
    else:
        workers = RemoteWorkers(json.loads(a.commands.read_text()))
    faults, error = [], ""
    try:
        address = coord.wait_for(r"serving HTTP on (\S+)") if coord else a.http
        api = Api(address, timeout=a.stuck)
        print(f"dashboard: http://{address}/", flush=True)
        if a.reference:
            want = parse(a.reference.read_text())
        elif a.model:
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "prompts.jsonl"
                file.write_text("".join(json.dumps(x) + "\n" for x in prompts))
                want = single(a.bin, a.model, file, a.max_tokens)
        else:
            print("expected answers: from the cluster itself, before the first kill", flush=True)
            want = [dict(zip(("tokens", "logits"), ask(api, x, a.max_tokens, []))) for x in prompts]
        if len(want) != len(prompts):
            raise RuntimeError("the reference has a different number of answers than there are prompts")

        rng, began = random.Random(a.seed), time.time()
        users = Users(api, prompts, want, a.max_tokens, a.users)
        try:
            for i in range(a.kills):
                faults.append(one_kill(api, workers, users, rng, a.every, a.stuck))
                f = faults[-1]
                print(f"kill {i + 1}: {f['node']}, recovered in {f['total_ms']:.0f} ms, "
                      f"{users.right} answers right so far", flush=True)
        except Exception as e:
            error = f"{type(e).__name__} {e}"
            print(f"stopped early: {error}", flush=True)
        users.finish()  # only now is the end of every wait known
        for f in faults:
            f["pause_ms"] = round(1000 * users.longest_gap(f.pop("from"), f.pop("to")))
        seconds = time.time() - began
    finally:
        workers.stop()
        if coord:
            coord.stop()

    kinds = {k: sum(x.startswith(k) for x in users.problems) for k in ("wrong", "stuck", "failed")}
    summary = {"kills": len(faults), "answers": users.asked, "right": users.right, **kinds, "stopped_early": error, "seconds": round(seconds),
               "recovery_ms": spread([f["total_ms"] for f in faults]), "pause_ms": spread([f["pause_ms"] for f in faults])}
    print(json.dumps(summary, indent=1))
    if a.out:
        setup = {"users": a.users, "max_tokens": a.max_tokens, "prompts": a.prompts.name, "seed": a.seed, "one_machine": bool(a.shards),
                 "model": Path(a.model).name if a.model else None, "date": time.strftime("%Y-%m-%d")}
        a.out.write_text("{\n" + f'"setup": {json.dumps(setup)},\n"summary": {json.dumps(summary)},\n"faults": [\n'
                         + ",\n".join(json.dumps(f) for f in faults) + "\n]}\n")
    ok = len(faults) == a.kills and users.right == users.asked > 0
    print("fault run: ok" if ok else "fault run: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
