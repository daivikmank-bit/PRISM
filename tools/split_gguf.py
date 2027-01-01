#!/usr/bin/env python3
"""Split a Qwen2 GGUF file into chunks of consecutive layers (plan section 4).

    python tools/split_gguf.py model.gguf shards/ --chunks 8
    python tools/split_gguf.py model.gguf shards/ --ranges 0-3,3-6,6-8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party/llama.cpp/gguf-py"))
import gguf  # noqa: E402

LAYER = re.compile(r"^blk\.(\d+)\.(.+)$")
HEAD = {"output_norm.weight", "output.weight", "output.bias"}


def even_ranges(n_layer: int, chunks: int) -> list[tuple[int, int]]:
    if not 1 <= chunks <= n_layer:
        raise ValueError(f"cannot cut {n_layer} layers into {chunks} chunks")
    cuts = [i * n_layer // chunks for i in range(chunks + 1)]
    return list(zip(cuts, cuts[1:]))


def parse_ranges(text: str, n_layer: int) -> list[tuple[int, int]]:
    ranges = [tuple(int(x) for x in part.split("-")) for part in text.split(",")]
    expected = 0
    for r in ranges:
        if len(r) != 2 or r[0] != expected or r[1] <= r[0]:
            raise ValueError(f"ranges must be a-b (b exclusive), in order and without gaps: {text}")
        expected = r[1]
    if expected != n_layer:
        raise ValueError(f"ranges cover {expected} layers, but the model has {n_layer}")
    return ranges


def shard_name(name: str, first: int, end: int, is_last: bool) -> str | None:
    """Name of a tensor inside the chunk [first, end), or None if it is not in it."""
    if m := LAYER.match(name):
        layer = int(m[1])
        return f"blk.{layer - first}.{m[2]}" if first <= layer < end else None
    if name in HEAD:
        return name if is_last else None
    if name == "token_embd.weight":
        return name  # the graph builder needs it in every chunk; tied models also use it as the head
    raise ValueError(f"unexpected tensor {name}: refusing to drop it silently")


def write_shard(reader: gguf.GGUFReader, arch: str, path: Path, first: int, end: int, is_last: bool) -> int:
    """Returns how many bytes of weights the chunk really uses when it runs."""
    writer = gguf.GGUFWriter(path, arch)
    for field in reader.fields.values():
        # The writer adds the architecture and the GGUF.* fields itself.
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        value = end - first if field.name == f"{arch}.block_count" else field.contents()
        sub_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, value, field.types[0], sub_type=sub_type)

    kept = [(new, t) for t in reader.tensors if (new := shard_name(t.name, first, end, is_last))]
    for name, t in kept:
        writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, t in kept:
        writer.write_tensor_data(t.data)
    writer.close()
    # Most chunks carry token_embd only because the graph builder wants it to exist.
    names = {name for name, _ in kept}
    embd_used = first == 0 or (is_last and "output.weight" not in names)
    return sum(int(t.data.nbytes) for name, t in kept if embd_used or name != "token_embd.weight")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(model: Path, out_dir: Path, chunks: int | None = None, ranges: str | None = None) -> dict:
    reader = gguf.GGUFReader(model)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if arch != "qwen2":
        raise ValueError(f"only qwen2 models are supported (the stage patch is Qwen2-only), got {arch}")
    split_count = reader.fields.get("split.count")
    if split_count is not None and split_count.contents() > 1:
        raise ValueError("this is one part of a multi-file GGUF; merge it first with llama-gguf-split --merge")
    n_layer = reader.fields[f"{arch}.block_count"].contents()
    plan = parse_ranges(ranges, n_layer) if ranges else even_ranges(n_layer, chunks or 8)

    def number(key: str) -> int:
        return int(reader.fields[f"{arch}.{key}"].contents())

    n_embd = number("embedding_length")
    kv_per_layer = 2 * 2 * number("attention.head_count_kv") * (n_embd // number("attention.head_count"))  # K and V in fp16

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": model.name, "source_sha256": sha256(model), "arch": arch, "n_layer": n_layer, "n_embd": n_embd, "chunks": []}
    for i, (first, end) in enumerate(plan):
        path = out_dir / f"chunk-{i:02d}.gguf"
        used = write_shard(reader, arch, path, first, end, is_last=end == n_layer)
        manifest["chunks"].append({
            "index": i, "file": path.name, "first_layer": first, "end_layer": end,
            "bytes": path.stat().st_size, "sha256": sha256(path),
            "memory_bytes": used, "kv_bytes_per_token": kv_per_layer * (end - first),
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("out_dir", type=Path)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--chunks", type=int, help="number of equal chunks (default 8)")
    how.add_argument("--ranges", help="explicit layer ranges, e.g. 0-3,3-6,6-8 (end exclusive)")
    a = p.parse_args()
    try:
        manifest = split(a.model, a.out_dir, a.chunks, a.ranges)
    except ValueError as e:
        p.error(str(e))
    for c in manifest["chunks"]:
        print(f"{c['file']}  layers {c['first_layer']}-{c['end_layer'] - 1}  {c['bytes'] / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
