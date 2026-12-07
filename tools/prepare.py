import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
REPOSITORY = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
ARCHITECTURE = {
    "model_type": "qwen2",
    "hidden_act": "silu",
    "num_hidden_layers": 24,
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1e6,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
}

LENGTHS = (1, 7, 31, 128, 1024)
STEPS = 16
PROMPT_THAT_REACHES_EOS = "Translate to French: cat\n"
REQUIRED_FILES = {"weights.bin", "weights.tsv", "tokenizer/tokenizer.json", "ref/eos/index.tsv"}


def sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def input_identity() -> dict[str, str]:
    files = ("tools/prepare.py", "tests/prompts.txt", "uv.lock")
    return {"repository": REPOSITORY, "revision": REVISION} | {name: sha256(ROOT / name) for name in files}


def payload_hashes(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "model.json" and not path.name.startswith(".")
    }


def verify() -> dict:
    manifest = ARTIFACTS / "model.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else {}
    hashes = payload_hashes(ARTIFACTS)
    if metadata.get("inputs") != input_identity():
        problem = "was made from a different checkpoint, script, prompt file or lockfile"
    elif not REQUIRED_FILES <= hashes.keys() or metadata["files"] != hashes:
        problem = "has missing, extra or changed files"
    else:
        return metadata
    raise SystemExit(f"artifacts/ {problem}. Move it aside and run tools/prepare.py.")


def export(model, tokenizer, dest: Path) -> None:
    tensors = model.state_dict()
    if tensors["lm_head.weight"].data_ptr() != tensors["model.embed_tokens.weight"].data_ptr():
        raise ValueError("output projection is not tied to the embedding")
    del tensors["lm_head.weight"]

    with open(dest / "weights.bin", "wb") as payload, open(dest / "weights.tsv", "w") as index:
        index.write(f"eos\t{tokenizer.eos_token_id}\n")
        for name, tensor in tensors.items():
            shape = "x".join(map(str, tensor.shape))
            index.write(f"{name}\t{shape}\t{payload.tell()}\t{tensor.nbytes}\n")
            payload.write(tensor.numpy().astype("<f4", copy=False))
    tokenizer.save_pretrained(dest / "tokenizer")


def check_export_against_checkpoint(checkpoint: Path, dest: Path) -> None:
    import numpy as np
    from safetensors import safe_open

    payload = np.memmap(dest / "weights.bin", dtype="<f4", mode="r")
    lines = (dest / "weights.tsv").read_text().splitlines()[1:]
    with safe_open(checkpoint / "model.safetensors", framework="pt") as source:
        if sorted(source.keys()) != sorted(line.split("\t")[0] for line in lines):
            raise ValueError("exported names differ from the checkpoint")
        for line in lines:
            name, shape, offset, size = line.split("\t")
            expected = source.get_tensor(name).float().numpy()
            start = int(offset) // 4
            actual = payload[start : start + int(size) // 4]
            if "x".join(map(str, expected.shape)) != shape or not np.array_equal(actual, expected.ravel()):
                raise ValueError(f"{name} differs from the checkpoint")


def save_fixture(folder: Path, ids: dict, arrays: dict) -> None:
    folder.mkdir(parents=True)
    for name, values in ids.items():
        (folder / f"{name}.txt").write_text(" ".join(map(str, values)) + "\n")
    with open(folder / "index.tsv", "w") as index:
        for name, array in arrays.items():
            index.write(f"{name}\t{array.numel()}\t{name}.bin\n")
            array.contiguous().numpy().astype("<f4").tofile(folder / f"{name}.bin")


def smallest_argmax(row) -> int:
    return int((row == row.max()).nonzero()[0])


def final_row_of_each_stage(model, ids: list[int]) -> dict:
    import torch
    from transformers.models.qwen2 import modeling_qwen2

    rows = {}

    def record_output_as(name):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            rows[name] = hidden[0, -1].clone()

        return hook

    rotate = modeling_qwen2.apply_rotary_pos_emb

    def rotate_and_record_first_block(*args, **kwargs):
        q, k = rotate(*args, **kwargs)
        rows.setdefault("block.0.query", q[0, :, -1].flatten())
        rows.setdefault("block.0.key", k[0, :, -1].flatten())
        return q, k

    decoder = model.model
    first = decoder.layers[0]
    stages = {
        "embedding": decoder.embed_tokens,
        "block.0.norm": first.input_layernorm,
        "block.0.attention": first.self_attn,
        "block.0.mlp": first.mlp,
        "norm": decoder.norm,
        "logits": model.lm_head,
    } | {f"block.{i}": layer for i, layer in enumerate(decoder.layers)}
    hooks = [module.register_forward_hook(record_output_as(name)) for name, module in stages.items()]
    with patch.object(modeling_qwen2, "apply_rotary_pos_emb", rotate_and_record_first_block):
        model(torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    return rows


def greedy(model, prompt: list[int], count: int, eos: int | None = None) -> tuple[list[int], list[float]]:
    ids, margins = [], []
    while len(ids) < count and (eos is None or eos not in ids):
        logits = final_row_of_each_stage(model, prompt + ids)["logits"]
        ids.append(smallest_argmax(logits))
        largest, second = logits.topk(2).values
        margins.append(float(largest - second))
    return ids, margins


def model_references(model, tokenizer, dest: Path) -> None:
    import torch

    passages = (ROOT / "tests/prompts.txt").read_text(encoding="utf-8").splitlines()
    for i, length in enumerate(LENGTHS):
        tokens = tokenizer(passages[i % len(passages)], add_special_tokens=False)["input_ids"]
        repeated_passage = (tokens * (length + STEPS))[: length + STEPS - 1]
        prompt, forced = repeated_passage[:length], repeated_passage[length:]
        steps = [final_row_of_each_stage(model, prompt + forced[:step]) for step in range(STEPS)]
        ids, margins = greedy(model, prompt, STEPS)
        save_fixture(
            dest / f"length.{length}",
            {
                "prompt": prompt,
                "forced": forced,
                "predicted": [smallest_argmax(rows["logits"]) for rows in steps],
                "greedy": ids,
            },
            {name: torch.stack([rows[name] for rows in steps]) for name in steps[0]}
            | {"greedy_margin": torch.tensor(margins)},
        )

    prompt = tokenizer(PROMPT_THAT_REACHES_EOS, add_special_tokens=False)["input_ids"]
    ids, _ = greedy(model, prompt, 32, tokenizer.eos_token_id)
    save_fixture(dest / "eos", {"prompt": prompt, "greedy": ids}, {})


def round_for_exact_dot_products(x):
    return (4 * x).round() / 4


def primitive_references(config, dest: Path) -> None:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2 import modeling_qwen2 as qwen2

    torch.manual_seed(0)
    row_scale_near_epsilon = 1e-3
    exp_overflow = 200.0
    overflowing_score_scale = 30
    unwritten_slot = 1e6

    table, ids = torch.randn(7, 896), [6, 0, 3, 3, 1]
    save_fixture(dest / "embed", {"ids": ids}, {"table": table, "out": F.embedding(torch.tensor(ids), table)})

    for name, rows, width in (("tiny", 3, 5), ("full", 33, 896)):
        x, other = torch.randn(rows, width), torch.randn(width)
        norm = qwen2.Qwen2RMSNorm(width, eps=config.rms_norm_eps)
        norm.weight.copy_(other)
        x[0] *= row_scale_near_epsilon
        shape = {"shape": [rows, width]}
        save_fixture(dest / f"rmsnorm.{name}", shape, {"x": x, "scale": other, "out": norm(x)})
        save_fixture(dest / f"add_bias.{name}", shape, {"x": x, "bias": other, "out": x + other})

        gate, up = 20 * torch.randn(rows, width), torch.randn(rows, width)
        gate[0, :2] = torch.tensor([-exp_overflow, exp_overflow])
        save_fixture(dest / f"add.{name}", {}, {"x": gate, "residual": up, "out": gate + up})
        save_fixture(dest / f"swiglu.{name}", {}, {"gate": gate, "up": up, "out": F.silu(gate) * up})

    rotary = qwen2.Qwen2RotaryEmbedding(config)
    for name, rows, start in (("offset", 5, 37), ("last", 33, 2015)):
        q, k = torch.randn(rows, 14, 64), torch.randn(rows, 2, 64)
        cos, sin = rotary(q, torch.arange(start, start + rows)[None])
        q_out, k_out = qwen2.apply_rotary_pos_emb(q[None], k[None], cos, sin, unsqueeze_dim=2)
        save_fixture(
            dest / f"rope.{name}", {"shape": [rows, start]}, {"q": q, "k": k, "q_out": q_out, "k_out": k_out}
        )

        kcache, vcache = torch.randn(2, 2, 2048, 64)
        arrays = {"k": k, "v": torch.randn(rows, 2, 64), "kcache": kcache.clone(), "vcache": vcache.clone()}
        kcache[:, start : start + rows] = k.transpose(0, 1)
        vcache[:, start : start + rows] = arrays["v"].transpose(0, 1)
        save_fixture(
            dest / f"store_kv.{name}", {"shape": [rows, start]}, arrays | {"kcache_out": kcache, "vcache_out": vcache}
        )

    attention = qwen2.Qwen2Attention(config, layer_idx=0).eval()
    for name, rows, start, scale in (
        ("offset", 5, 3, 1),
        ("full", 33, 0, 1),
        ("decode", 1, 2047, 1),
        ("large", 5, 300, overflowing_score_scale),
    ):
        keys = start + rows
        q = round_for_exact_dot_products(scale * torch.randn(rows, 14, 64))
        kcache = round_for_exact_dot_products(scale * torch.randn(2, 2048, 64))
        vcache = torch.randn(2, 2048, 64)
        kcache[:, keys:] = vcache[:, keys:] = unwritten_slot
        mask = torch.full((rows, keys), float("-inf")).triu(start + 1)
        out, _ = qwen2.eager_attention_forward(
            attention, q.transpose(0, 1)[None], kcache[None, :, :keys], vcache[None, :, :keys], mask, attention.scaling
        )
        save_fixture(
            dest / f"attention.{name}",
            {"shape": [rows, start]},
            {"q": q, "kcache": kcache, "vcache": vcache, "out": out},
        )

    for name, count, peaks in (("tiny", 3, [1, 2]), ("full", 151936, [1029, 5, 151935, 2053])):
        logits = torch.randn(count)
        logits[peaks] = 9.0
        save_fixture(dest / f"argmax.{name}", {"out": [smallest_argmax(logits)]}, {"logits": logits})


def references(model, tokenizer, dest: Path) -> None:
    primitive_references(model.config, dest)
    model_references(model, tokenizer, dest)


def main() -> None:
    if ARTIFACTS.exists():
        verify()
        print("artifacts/ is already complete and verified.")
        return

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inputs_before_export = input_identity()
    torch.set_grad_enabled(False)
    checkpoint = Path(
        snapshot_download(REPOSITORY, revision=REVISION, allow_patterns=["*.json", "merges.txt", "model.safetensors"])
    )
    config = json.loads((checkpoint / "config.json").read_text())
    if not ARCHITECTURE.items() <= config.items():
        raise ValueError("the checkpoint does not have the supported architecture")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if config["eos_token_id"] != tokenizer.eos_token_id:
        raise ValueError("config and tokenizer disagree on EOS")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32, attn_implementation="eager").eval()

    with tempfile.TemporaryDirectory(dir=ROOT, prefix="artifacts.") as temporary:
        dest = Path(temporary) / "artifacts"
        dest.mkdir()
        export(model, tokenizer, dest)
        check_export_against_checkpoint(checkpoint, dest)
        references(model, tokenizer, dest / "ref")
        metadata = {
            "inputs": inputs_before_export,
            "config": config,
            "eos": tokenizer.eos_token_id,
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "huggingface-hub", "safetensors", "numpy", "matplotlib")
            },
            "source": {"model.safetensors": sha256(checkpoint / "model.safetensors")},
            "files": payload_hashes(dest),
        }
        (dest / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
        dest.rename(ARTIFACTS)
    print("Wrote artifacts/.")


if __name__ == "__main__":
    main()
