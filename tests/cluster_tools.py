"""Starts PRISM processes for the tests that need a whole cluster."""
import atexit
import http.client
import json
import re
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def tiny_prompts() -> list[dict]:
    """20 prompts from 1 to 305 tokens, so some need several 128-token pieces."""
    return [{"tokens": [(i * 97 + p * 31 + 5) % 512 for p in range(1 + 16 * i)]} for i in range(20)]


def parse(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def single(bin_dir: Path, model: str, prompts: Path, max_tokens: int, *extra: str) -> list[dict]:
    """The reference: the unsplit model, one prompt at a time."""
    r = subprocess.run([bin_dir / "prism_single", "--model", model, "--prompts", prompts, "--max-tokens", str(max_tokens), *extra],
                       stdout=subprocess.PIPE, check=True, timeout=600)
    return parse(r.stdout.decode())


class Coordinator:
    def __init__(self, bin_dir: Path, shards: str, nodes: int, *extra, listen: str = "127.0.0.1:0"):
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log")
        self.p = subprocess.Popen([bin_dir / "prism_coord", "--listen", listen, "--shards", shards, "--nodes", str(nodes), *map(str, extra)],
                                  stdout=subprocess.PIPE, stderr=self.log)
        atexit.register(self.p.kill)  # also if the test fails
        self.address = self.wait_for(r"listening on (\S+)")

    def text(self) -> str:
        return Path(self.log.name).read_text()

    def wait_for(self, pattern: str, after: int = 0) -> str:
        """Waits for a log line; `after` skips that much of the log."""
        end = time.time() + 60
        while time.time() < end:
            if m := re.search(pattern, self.text()[after:]):
                return m[1] if m.groups() else m[0]
            if self.p.poll() is not None:
                break
            time.sleep(0.02)
        raise AssertionError(f"coordinator never logged {pattern!r}:\n{self.text()}")

    def finish(self) -> list[dict]:
        out, _ = self.p.communicate(timeout=600)
        assert self.p.returncode == 0, self.text()
        return parse(out.decode())

    def stop(self) -> None:
        self.p.kill()
        self.p.communicate()


def start_worker(bin_dir: Path, shards: str, address: str, i: int, *extra) -> subprocess.Popen:
    return subprocess.Popen([bin_dir / "prism_worker", "--id", f"node{i}", "--coord", address, "--listen", "127.0.0.1:0", "--shards", shards,
                             "--threads", "2", *map(str, extra)])  # CI machines have few cores


@contextmanager
def workers(bin_dir: Path, shards: str, address: str, n: int, *extra):
    """The caller may replace entries of the list with new processes."""
    ps = [start_worker(bin_dir, shards, address, i, *extra) for i in range(n)]
    try:
        yield ps
        assert all(p.poll() in (None, -signal.SIGKILL) for p in ps), "a worker exited by itself"
    finally:
        for p in ps:
            p.kill()
            p.wait()


class Api:
    def __init__(self, address: str, timeout: float = 300):
        self.address, self.timeout = address, timeout

    def open(self, method: str, path: str, body=None):
        c = http.client.HTTPConnection(self.address, timeout=self.timeout)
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
