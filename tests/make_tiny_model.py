#!/usr/bin/env python3
"""Write a small random-weight Qwen2 model, so the tests need no download."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party/llama.cpp/gguf-py"))
import gguf  # noqa: E402

LAYERS, EMBD, HEADS, KV_HEADS, FF, VOCAB = 8, 256, 4, 2, 512, 512


def main(path: str, tied: bool) -> None:
    rng = np.random.default_rng(42)
    head_dim = EMBD // HEADS
    w = gguf.GGUFWriter(path, "qwen2")
    w.add_block_count(LAYERS)
    w.add_context_length(4096)
    w.add_embedding_length(EMBD)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6)
    w.add_vocab_size(VOCAB)
    w.add_tokenizer_model("none")

    def rand(name: str, *shape: int, scale: float = 1.0) -> None:
        w.add_tensor(name, (rng.standard_normal(shape) * scale / np.sqrt(shape[-1])).astype(np.float32))

    def ones(name: str) -> None:
        w.add_tensor(name, np.ones(EMBD, dtype=np.float32))

    # numpy shapes are (output, input)
    rand("token_embd.weight", VOCAB, EMBD, scale=8.0)
    for i in range(LAYERS):
        ones(f"blk.{i}.attn_norm.weight")
        for proj, heads in (("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS)):
            rand(f"blk.{i}.attn_{proj}.weight", heads * head_dim, EMBD, scale=2.0)
            rand(f"blk.{i}.attn_{proj}.bias", heads * head_dim)
        rand(f"blk.{i}.attn_output.weight", EMBD, EMBD, scale=2.0)
        ones(f"blk.{i}.ffn_norm.weight")
        rand(f"blk.{i}.ffn_gate.weight", FF, EMBD, scale=2.0)
        rand(f"blk.{i}.ffn_up.weight", FF, EMBD, scale=2.0)
        rand(f"blk.{i}.ffn_down.weight", EMBD, FF, scale=2.0)
    ones("output_norm.weight")
    if not tied:
        rand("output.weight", VOCAB, EMBD, scale=8.0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main(sys.argv[1], tied="--tied" in sys.argv[2:])
