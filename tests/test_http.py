#!/usr/bin/env python3
"""test_http.py BIN_DIR FULL.gguf SHARD_DIR [PROMPTS.jsonl]

Week 6 gate: many users at once over HTTP, two worker processes, and every
answer is the same, logit for logit, as that prompt alone on the unsplit model.
It also checks bad requests and the dashboard and, without a prompt file, the
admission cap and clients that hang up. Workers that die are in test_failover.py.
"""
import http.client
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cluster_tools import Api, Coordinator, ask, parse, single, tiny_prompts, workers

BIN, MODEL, SHARDS = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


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
        dashboard(api)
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


LONG = {"prompt": [1, 2, 3], "max_tokens": 15000, "temperature": 0, "return_tokens": True}


def start_long(api: Api):
    """Starts a long answer and returns it once the first token is here."""
    s = api.stream("/v1/completions", LONG)
    assert "choices" in next(s)
    return s


def dashboard(api: Api) -> None:
    conn, r = api.open("GET", "/")
    page = (Path(__file__).parent.parent / "dashboard" / "index.html").read_bytes()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/html") and r.read() == page
    conn.close()
    before = api.call("GET", "/metrics")[1]
    assert before["state"] == "serving" and before["recoveries"] == 0 and [r["cause"] for r in before["latest"]] == ["start"], before
    assert all(c["ready"] for c in before["chunks"]) and {c["node"] for c in before["chunks"]} == {n["id"] for n in before["nodes"]}, before
    assert all(n["alive"] and 0 < n["memory_used"] < n["memory_limit"] for n in before["nodes"]), before
    assert api.call("POST", "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 4, "temperature": 0})[0] == 200
    # The client gets its last token a moment before the numbers change.
    end = time.time() + 10
    while (m := api.call("GET", "/metrics")[1])["requests"]["done"] == before["requests"]["done"]:
        assert time.time() < end, m
        time.sleep(0.01)
    assert m["tokens"] == {"in": before["tokens"]["in"] + 3, "out": before["tokens"]["out"] + 4}, (before, m)
    while not all(n["rss"] > 0 for n in api.call("GET", "/metrics")[1]["nodes"]):  # comes with the heartbeats
        assert time.time() < end
        time.sleep(0.05)
    print("dashboard: page and numbers are right", flush=True)


def full_and_hang_up() -> None:
    c = serve(1, "--seqs", 2, "--queue", 1, "--ctx", 16000)  # room for answers that take far longer than the limits below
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
        assert time.time() - t0 < 3
        c.stop()
    print("full: refused with 429; clients that hang up free their place", flush=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) > 4:
            many_users(Path(tmp), parse(Path(sys.argv[4]).read_text()), 24, (1, 4, 8))
        else:
            many_users(Path(tmp), tiny_prompts(), 64, (1, 4, 8, 12))  # with 12, four have to wait
            full_and_hang_up()
    print("http: ok")


if __name__ == "__main__":
    main()
