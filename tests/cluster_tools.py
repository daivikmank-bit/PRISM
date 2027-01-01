"""Starts PRISM processes for the tests that need a whole cluster."""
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
        out, _ = self.p.communicate(timeout=600)
        assert self.p.returncode == 0, self.text()
        return parse(out.decode())

    def stop(self) -> None:
        self.p.kill()
        self.p.communicate()


@contextmanager
def workers(bin_dir: Path, shards: str, address: str, n: int):
    ps = [subprocess.Popen([bin_dir / "prism_worker", "--id", f"node{i}", "--coord", address, "--listen", "127.0.0.1:0", "--shards", shards])
          for i in range(n)]
    try:
        yield ps
        assert all(p.poll() in (None, -signal.SIGKILL) for p in ps), "a worker exited by itself"
    finally:
        for p in ps:
            p.kill()
            p.wait()
