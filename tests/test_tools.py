import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import prepare
import run


class Tools(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_artifacts_must_match_a_complete_manifest(self):
        def write_manifest(files, inputs):
            (self.directory / "model.json").write_text(json.dumps({"inputs": inputs, "files": files}))

        inputs = prepare.input_identity()
        with patch.object(prepare, "ARTIFACTS", self.directory):
            write_manifest({}, inputs)
            self.assertRaises(SystemExit, prepare.verify)

            for name in prepare.REQUIRED_FILES:
                (self.directory / name).parent.mkdir(parents=True, exist_ok=True)
                (self.directory / name).write_text(name)
            self.assertRaises(SystemExit, prepare.verify)

            files = prepare.payload_hashes(self.directory)
            write_manifest(files, inputs | {"revision": "another"})
            self.assertRaises(SystemExit, prepare.verify)

            write_manifest(files, inputs)
            (self.directory / ".DS_Store").write_text("")
            prepare.verify()

            (self.directory / "weights.bin").write_text("changed")
            self.assertRaises(SystemExit, prepare.verify)

    def write_table(self, rows):
        with open(self.directory / "timings.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, run.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def rows_with_one_mismatch(self):
        workloads = [(s, n, p, 0) for s in run.STREAMS for n in run.LENGTHS for p in run.PAIRS]
        rows = []
        for stream, length, pair, replay in [(0, 32, 3, 1), *workloads]:
            differs = (stream, length, pair, replay) == (0, 32, 3, 0)
            for mode, milliseconds, token in (("cached", 2.0, "8" if differs else "7"), ("uncached", 6.0, "7")):
                rows.append(
                    dict.fromkeys(run.TIMINGS, milliseconds)
                    | dict.fromkeys(run.SIZES, 1)
                    | {"stream": stream, "length": length, "pair": pair, "replay": replay, "mode": mode}
                    | {"status": "mismatch" if differs else "match", "ids": " ".join([token] * run.COUNT)}
                )
        return rows

    def test_mismatched_pairs_are_kept_but_not_summarized(self):
        self.write_table(self.rows_with_one_mismatch())
        pairs = run.load_pairs(self.directory / "timings.csv")
        summary = run.summarize(pairs)
        self.assertEqual(len(pairs), 121)
        self.assertEqual([row["pairs"] for row in summary.values()], [29, 30, 30, 30])
        self.assertEqual(summary[32]["decode_ratio_quartiles"].tolist(), [3.0, 3.0, 3.0])
        self.assertEqual(summary[32]["tokens_per_s"]["cached"], 15_500)

    def test_invalid_tables_are_rejected(self):
        replay_cached, replay_uncached, *greedy = self.rows_with_one_mismatch()
        replays = [replay_cached, replay_uncached]
        for name, rows in {
            "missing mode": replays + greedy[:-1],
            "missing pair": replays + greedy[:-2],
            "missing replay": greedy,
            "duplicate row": replays + greedy + greedy[-1:],
            "nonfinite time": replays + [greedy[0] | {"decode_ms": "nan"}] + greedy[1:],
            "unflagged mismatch": replays + [greedy[0] | {"ids": " ".join(["8"] * run.COUNT)}] + greedy[1:],
        }.items():
            with self.subTest(name):
                self.write_table(rows)
                with self.assertRaises(ValueError):
                    run.load_pairs(self.directory / "timings.csv")


if __name__ == "__main__":
    unittest.main()
