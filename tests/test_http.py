#!/usr/bin/env python3
"""test_http.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl]

Week 6 gate: many users at once over HTTP, two worker processes, and every
answer is the same, logit for logit, as that prompt alone on the unsplit model.
Without a prompt file it also checks the admission cap, clients that hang up,
bad requests and a worker that dies mid-answer.
"""
import http.client
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cluster_tools import Coordinator, parse, single, tiny_prompts, workers

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


class Api:
    def __init__(self, address: str):
        self.address = address

    def open(self, method: str, path: str, body=None):
        c = http.client.HTTPConnection(self.address, timeout=300)
        c.request(method, path, body if body is None or isinstance(body, str) else json.dumps(body), {"Content-Type": "application/json"})
        return c, c.getresponse()

    def call(self, method: str, path: str, body=None) -> tuple[int, dict]:
        c, r = self.open(method, path, body)
        out = json.loads(r.read())
        c.close()
        return r.status, out

    def stream(self, path: str, body: dict):
        """Yields each event of a streamed answer, and "[DONE]"."""
        c, r = self.open("POST", path, {**body, "stream": True})
        assert r.status == 200, r.read()
        try:
            for line in r:
                if line.startswith(b"data: "):
                    data = line[6:].strip().decode()
                    yield data if data == "[DONE]" else json.loads(data)
        finally:
            # Both are needed to close the socket.
            r.close()
            c.close()

    def health(self) -> dict:
        return self.call("GET", "/health")[1]

    def wait_idle(self) -> None:
        end = time.time() + 10
        while (h := self.health())["active"] or h["queued"]:
            assert time.time() < end, h
            time.sleep(0.01)


def ask(api: Api, prompt: dict, max_tokens: int, stream: bool) -> dict:
    """One greedy request, in the format prism_single writes."""
    body = {"prompt": prompt.get("tokens", prompt.get("text")), "max_tokens": max_tokens, "temperature": 0, "return_tokens": True}
    got = {"tokens": [], "logits": [], "text": "", "stop": None}
    if stream:
        events = list(api.stream("/v1/completions", body))
        assert events.pop() == "[DONE]", events[-1]
        choices = [e["choices"][0] for e in events]
        assert all(c["finish_reason"] is None for c in choices[:-1])
    else:
        status, answer = api.call("POST", "/v1/completions", body)
        assert status == 200, answer
        choices = answer["choices"]
        assert answer["usage"]["completion_tokens"] == len(choices[0]["tokens"])
    for c in choices:
        got["tokens"] += c.get("tokens", [])
        got["logits"] += c.get("logits", [])
        got["text"] += c["text"]
    got["stop"] = {"stop": "end", "length": "length"}[choices[-1]["finish_reason"]]
    return got


def isolation(api: Api, prompts: list[dict], want: list[dict], max_tokens: int, users: int) -> None:
    t0, peak = time.time(), 0
    with ThreadPoolExecutor(users) as pool:
        jobs = [pool.submit(ask, api, p, max_tokens, i % 4 != 3) for i, p in enumerate(prompts)]
        while not all(j.done() for j in jobs):
            peak = max(peak, api.health()["active"])
            time.sleep(0.005)
    for i, (job, w) in enumerate(zip(jobs, want, strict=True)):
        assert job.result() == w, f"{users} users: prompt {i} differs\n  got  {job.result()}\n  want {w}"
    assert peak == min(users, 8), f"only {peak} requests ever ran at once"
    n = sum(len(w["tokens"]) for w in want)
    print(f"{users} user(s): {len(want)} answers, {n} tokens, all identical, {n / (time.time() - t0):.1f} tokens/s", flush=True)


def serve(nodes: int, *extra) -> Coordinator:
    return Coordinator(BIN, SHARDS, nodes, "--http", "127.0.0.1:0", *extra)


def api_of(c: Coordinator) -> Api:
    return Api(c.wait_for(r"serving HTTP on (\S+)"))


def many_users(tmp: Path, prompts: list[dict], max_tokens: int, users: tuple[int, ...]) -> None:
    file = tmp / "prompts.jsonl"
    file.write_text("".join(json.dumps(p) + "\n" for p in prompts))
    want = single(BIN, MODEL, file, max_tokens)
    c = serve(2)
    with workers(BIN, SHARDS, c.address, 2):
        api = api_of(c)
        for n in users:
            isolation(api, prompts, want, max_tokens, n)
        bad_requests(api)
        api.wait_idle()
        assert c.p.poll() is None
        c.stop()


def bad_requests(api: Api) -> None:
    ok = {"prompt": [1, 2, 3], "max_tokens": 2}
    path = "/v1/completions"
    for body in ("", "{", "[]", "[" * 100000, {}, {"prompt": []}, {"prompt": [1, 10**9]}, {"prompt": [-1]}, {"prompt": [[1], [2]]}, {"prompt": [1] * 2049},
                 *({**ok, **bad} for bad in ({"max_tokens": 0}, {"max_tokens": -1}, {"max_tokens": 1.5}, {"max_tokens": "5"}, {"temperature": -1},
                                             {"temperature": "hot"}, {"top_k": 65}, {"n": 2}, {"stop": ["x"]}, {"stream": "yes"}, {"logprobs": 5},
                                             {"seed": 1.5}))):
        status, answer = api.call("POST", path, body)
        assert status == 400 and answer["error"]["message"], (str(body)[:80], status, answer)
    for messages in (None, [], "hi", ["hi"], [{"role": "user"}], [{"role": "robot", "content": "hi"}],
                     [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]):
        status, answer = api.call("POST", "/v1/chat/completions", {"messages": messages})
        assert status == 400, (messages, status, answer)
    # Fields that clients send with their default values must not be refused.
    status, answer = api.call("POST", path, {**ok, "n": 1, "stop": None, "logprobs": None, "frequency_penalty": 0, "user": "x", "model": "any"})
    assert status == 200 and answer["usage"]["total_tokens"] == 5, answer
    a, b = (api.call("POST", path, {**ok, "max_tokens": 20, "seed": 7, "return_tokens": True})[1]["choices"][0] for _ in range(2))
    assert a == b, "the same seed gave different answers"
    usage = [e for e in api.stream(path, {**ok, "stream_options": {"include_usage": True}}) if e != "[DONE]"][-1]
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 2, usage
    assert api.call("GET", "/v1/models")[1]["data"][0]["object"] == "model"
    print("bad requests: refused with 400", flush=True)


LONG = {"prompt": [1, 2, 3], "max_tokens": 2000, "temperature": 0, "return_tokens": True}


def start_long(api: Api):
    """Starts a long answer and returns it once the first token is here."""
    s = api.stream("/v1/completions", LONG)
    assert "choices" in next(s)
    return s


def full_and_hang_up() -> None:
    c = serve(1, "--seqs", 2, "--queue", 1)
    with workers(BIN, SHARDS, c.address, 1), ThreadPoolExecutor(1) as pool:
        api = api_of(c)
        running = [start_long(api), start_long(api)]
        waiting = pool.submit(start_long, api)
        while api.health()["queued"] != 1:
            time.sleep(0.01)
        status, answer = api.call("POST", "/v1/completions", LONG)
        assert status == 429, (status, answer)
        assert api.health() == {"status": "ok", "active": 2, "queued": 1}
        running[0].close()  # this client hangs up, so the waiting one gets its place
        running.append(waiting.result(timeout=30))
        for s in running:
            s.close()
        # A client that does not stream can hang up too.
        conn = http.client.HTTPConnection(api.address)
        conn.request("POST", "/v1/completions", json.dumps(LONG))
        while api.health()["active"] != 1:
            time.sleep(0.005)
        conn.close()
        t0 = time.time()
        api.wait_idle()
        assert time.time() - t0 < 1
        c.stop()
    print("full: refused with 429; clients that hang up free their place", flush=True)


def dead_worker(busy: bool) -> None:
    c = serve(2)
    with workers(BIN, SHARDS, c.address, 2) as ps:
        api = api_of(c)
        streams = [start_long(api) for _ in range(3)] if busy else []
        ps[1].kill()
        for s in streams:
            last = list(s)[-1]
            assert "lost node node1" in last["error"]["message"], last
        c.p.wait(timeout=10)
        assert c.p.returncode == 1 and "stopped: lost node node1" in c.text(), c.text()
        c.stop()
    print(f"worker killed while {'busy: every user got an error' if busy else 'idle: noticed'}", flush=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) > 4:
            many_users(Path(tmp), parse(Path(sys.argv[4]).read_text()), 24, (1, 4, 8))
        else:
            many_users(Path(tmp), tiny_prompts(), 64, (1, 4, 8, 12))  # with 12, four have to wait
            with ThreadPoolExecutor() as pool:
                for job in [pool.submit(full_and_hang_up), pool.submit(dead_worker, True), pool.submit(dead_worker, False)]:
                    job.result()
    print("http: ok")


if __name__ == "__main__":
    main()
