import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "build" / "qwen"
RESULTS = ROOT / "results"
PARTIAL = ROOT / "results.partial"

MODES = ("cached", "uncached")
STREAMS, LENGTHS, PAIRS, COUNT = range(3), (32, 128, 512, 1024), range(10), 32
TIMINGS = ("prefill_ms", "decode_ms", "prefill_gpu_ms", "decode_gpu_ms")
SIZES = ("weight_bytes", "workspace_bytes", "cache_bytes", "history_bytes")
COLUMNS = ("stream", "length", "pair", "order", "mode", "replay", "status", *TIMINGS, *SIZES, "ids")


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ROOT / "artifacts" / "tokenizer")


def generate(text: str, count: int = 32, cache: bool = True) -> str:
    tokenizer = load_tokenizer()
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    command = [ENGINE, "generate", str(count)] + ([] if cache else ["--no-cache"])
    result = subprocess.run(
        command, input=" ".join(map(str, prompt)), stdout=subprocess.PIPE, text=True, cwd=ROOT, check=True
    )
    ids = [int(word) for word in result.stdout.split()]
    if any(id >= len(tokenizer) for id in ids):
        raise ValueError(f"the model chose an ID outside the tokenizer vocabulary: {ids}")
    return tokenizer.decode(ids, skip_special_tokens=True)


def load_pairs(path: Path) -> dict:
    pairs = defaultdict(dict)
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            for name in ("stream", "length", "pair", "replay", *SIZES):
                row[name] = int(row[name])
            for name in TIMINGS:
                row[name] = float(row[name])
            modes = pairs[row["stream"], row["length"], row["pair"], row["replay"]]
            valid = len(row["ids"].split()) == COUNT and all(0 < row[name] < math.inf for name in TIMINGS)
            if not valid or row["mode"] in modes:
                raise ValueError(f"malformed or duplicate row: {row}")
            modes[row["mode"]] = row

    expected = {(stream, length, pair, 0) for stream in STREAMS for length in LENGTHS for pair in PAIRS}
    for key, modes in pairs.items():
        if modes.keys() != set(MODES):
            raise ValueError(f"incomplete pair: {key}")
        status = "match" if modes["cached"]["ids"] == modes["uncached"]["ids"] else "mismatch"
        if any(row["status"] != status for row in modes.values()):
            raise ValueError(f"wrong status: {key}")
        *workload, replay = key
        if status == "mismatch" and not replay:
            expected.add((*workload, 1))
    if pairs.keys() != expected:
        raise ValueError("missing or unexpected pairs")
    return pairs


def summarize(pairs: dict) -> dict:
    summary = {}
    for length in LENGTHS:
        matched = [
            modes
            for (_, pair_length, _, replay), modes in pairs.items()
            if pair_length == length and not replay and modes["cached"]["status"] == "match"
        ]
        if matched:
            prefill = {mode: np.array([pair[mode]["prefill_ms"] for pair in matched]) for mode in MODES}
            decode = {mode: np.array([pair[mode]["decode_ms"] for pair in matched]) for mode in MODES}
            summary[length] = {
                "pairs": len(matched),
                "prefill_ms": {mode: np.median(prefill[mode]) for mode in MODES},
                "tokens_per_s": {mode: np.median(1000 * (COUNT - 1) / decode[mode]) for mode in MODES},
                "total_ms": {mode: np.median(prefill[mode] + decode[mode]) for mode in MODES},
                "decode_ratio_quartiles": np.percentile(decode["uncached"] / decode["cached"], [25, 50, 75]),
            }
    return summary


def print_report(pairs: dict, summary: dict) -> None:
    for length in LENGTHS:
        if length not in summary:
            print(f"{length} tokens: unavailable, no matched pairs")
            continue
        row = summary[length]
        low, middle, high = row["decode_ratio_quartiles"]
        print(
            f"{length} tokens: {row['pairs']}/{len(STREAMS) * len(PAIRS)} pairs matched, "
            f"uncached/cached decode time {middle:.2f} (IQR {low:.2f} to {high:.2f}), "
            f"total {row['total_ms']['cached']:.1f} ms cached and {row['total_ms']['uncached']:.1f} ms uncached"
        )
    longest = pairs[STREAMS[0], LENGTHS[-1], PAIRS[0], 0]["cached"]
    for name in SIZES:
        print(f"{name}: {longest[name] / 2**20:.1f} MiB")


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator
    from prepare import sha256

    run = json.loads((RESULTS / "run.json").read_text())
    if sha256(RESULTS / "timings.csv") != run["timings_sha256"]:
        raise SystemExit("results/timings.csv does not match results/run.json")
    pairs = load_pairs(RESULTS / "timings.csv")
    summary = summarize(pairs)
    print_report(pairs, summary)
    if not summary:
        raise SystemExit("no figure: every pair has mismatched IDs")

    styles = {
        "uncached": {"label": "Recompute prefix", "color": "#f47230", "marker": "s", "linewidth": 5, "ms": 10},
        "cached": {"label": "Reuse keys and values", "color": "#257de0", "marker": "o", "linewidth": 2, "ms": 7},
    }
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, metric, title in (
        (axes[0], "prefill_ms", "First token (ms, lower is better)"),
        (axes[1], "tokens_per_s", "Decoding (tokens/s, higher is better)"),
    ):
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Prompt tokens")
        for mode, style in styles.items():
            axis.plot(summary.keys(), [row[metric][mode] for row in summary.values()], **style)
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(LENGTHS, [f"{length:,}" for length in LENGTHS])
        axis.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.yaxis.set_major_formatter("{x:,g}")
        axis.minorticks_off()
        axis.grid(axis="y", color="#e5e5e5")
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False)
    figure.supxlabel(f"{run['gpu']['device']}. Medians of matched pairs, log scales.", fontsize=9)
    figure.savefig(RESULTS / "performance.png", dpi=200)


def require_passing_tests() -> list[str]:
    result = subprocess.run(
        ["ctest", "--test-dir", "build", "--output-on-failure"], cwd=ROOT, stdout=subprocess.PIPE, text=True
    )
    print(result.stdout, file=sys.stderr)
    passed = re.findall(r"Test +#\d+: (\w+) \.+ +Passed", result.stdout)
    if result.returncode or sorted(passed) != ["decode", "forward", "loader", "primitives"]:
        raise SystemExit("benchmark refused: all four test suites must pass")
    return passed


def benchmark() -> None:
    from prepare import sha256, verify

    for directory in (RESULTS, PARTIAL):
        if directory.exists():
            raise SystemExit(f"{directory.name}/ already exists. Move it aside first.")
    subprocess.run(["cmake", "--build", "build", "--parallel", "4"], cwd=ROOT, check=True, stdout=sys.stderr)
    build = json.loads((ROOT / "build" / "build.json").read_text())
    if build["type"] != "Release":
        raise SystemExit("benchmark refused: configure with -DCMAKE_BUILD_TYPE=Release")
    describe = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    code = subprocess.check_output(describe, cwd=ROOT, text=True).strip()
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    driver = subprocess.check_output(query, text=True).split()[0]
    artifacts = verify()
    tests = require_passing_tests()

    tokenizer = load_tokenizer()
    passages = (ROOT / "tests" / "prompts.txt").read_text(encoding="utf-8").splitlines()
    PARTIAL.mkdir()
    with open(PARTIAL / "timings.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        for stream in STREAMS:
            tokens = tokenizer(passages[stream], add_special_tokens=False)["input_ids"]
            for length in LENGTHS:
                print(f"stream {stream}, {length} tokens", file=sys.stderr)
                prompt = (tokens * length)[:length]
                with subprocess.Popen(
                    [ENGINE, "bench"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                ) as process:
                    process.stdin.write(" ".join(map(str, prompt)))
                    process.stdin.close()
                    for row in csv.DictReader(process.stdout):
                        gpu = {name: row.pop(name) for name in ("device", "cuda_driver", "cuda_runtime")}
                        writer.writerow({"stream": stream, "length": length} | row)
                        file.flush()
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, process.args)

    load_pairs(PARTIAL / "timings.csv")
    run = {
        "code": code,
        "gpu": gpu | {"driver": driver},
        "build": build,
        "tests_passed": tests,
        "inputs": artifacts["inputs"],
        "timings_sha256": sha256(PARTIAL / "timings.csv"),
    }
    (PARTIAL / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    PARTIAL.rename(RESULTS)
    plot()


def main() -> None:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("text", nargs="?", help="prompt to continue")
    action.add_argument("--bench", action="store_true", help="measure both modes and plot the results")
    action.add_argument("--plot", action="store_true", help="redraw the figure from results/")
    parser.add_argument("--new", type=int, default=32, metavar="N", help="maximum new tokens (default 32)")
    parser.add_argument("--no-cache", action="store_true", help="recompute the full prefix at every step")
    args = parser.parse_args()
    try:
        if args.bench:
            benchmark()
        elif args.plot:
            plot()
        else:
            print(generate(args.text, args.new, not args.no_cache))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


if __name__ == "__main__":
    main()
