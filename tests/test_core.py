"""CPU checks for the frozen release. Run from the repository root with unittest."""
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.sft.prepare_sft import SOURCES, split_context

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def run(*args):
    return subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT,
                          text=True, encoding="utf-8", capture_output=True, check=True).stdout


class CoreTests(unittest.TestCase):
    def test_cli_help(self):
        for path in (ROOT / "scripts").rglob("*.py"):
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8"))
                self.assertIn("usage:", run(path, "--help"))

    def test_indices(self):
        for name, counts, pairs in [("music_avqa", (130, 257), (260, 513)),
                                    ("avqa", (35, 69), (67, 135))]:
            families = read(f"data/{name}_index.json")["families"]
            self.assertEqual(len({f["question"] for f in families}), sum(counts))
            for split, n, m in zip(("DEV_FACT", "CONF_FACT"), counts, pairs):
                sub = [f for f in families if f["split"] == split]
                self.assertEqual(len(sub), n)
                self.assertEqual(len({p["pair_id"] for f in sub for p in f["pairs"]}), m)

    def test_training_pool(self):
        cells = read("data/dmc_cells.json")
        self.assertEqual(len(cells), 6176)
        self.assertEqual(len({r["question"] for r in cells}), 643)
        self.assertEqual(len({r[k] for r in cells for k in ("correct", "wrong")}), 42)
        groups = defaultdict(dict)
        for r in cells:
            grid = groups[r["pair_uid"]]
            self.assertNotIn(r["cell"], grid)
            grid[r["cell"]] = r
        self.assertEqual(Counter(g["ii"]["modality"] for g in groups.values()),
                         {"Audio": 461, "Visual": 591, "Audio-Visual": 984})
        for g in groups.values():
            mod = g["ii"]["modality"]
            expected = {"ii", "jj"} if mod == "Audio-Visual" else {"ii", "ij", "ji", "jj"}
            self.assertEqual(set(g), expected)
            for cell, r in g.items():
                image, audio = g[cell[0] * 2], g[cell[1] * 2]
                self.assertEqual((r["image"], r["audio"]), (image["image"], audio["audio"]))
                self.assertEqual(r["correct"], (audio if mod == "Audio" else image)["correct"])
                self.assertNotEqual(r["correct"], r["wrong"])
                self.assertEqual({r["correct"], r["wrong"]}, {g["ii"]["correct"], g["jj"]["correct"]})

    def test_exclusions(self):
        cells = read("data/dmc_cells.json")
        families = read("data/music_avqa_index.json")["families"]
        self.assertFalse({c["question"] for c in cells} & {f["question"].strip().lower() for f in families})
        for key in ("audio", "image"):
            evaluation = {p[m][key] for f in families for p in f["pairs"] for m in ("M_i", "M_j")}
            self.assertFalse({c[key] for c in cells} & evaluation)

    def test_local_paths(self):
        with tempfile.TemporaryDirectory() as td:
            run("scripts/prepare_data.py", "--media-root", td, "--out-dir", td)
            for index in ("avqa", "music_avqa"):
                row = read(Path(td) / f"{index}_index.json")["families"][0]["pairs"][0]["M_i"]
                self.assertTrue(Path(row["audio"]).is_relative_to(td))
            self.assertEqual(len(read(Path(td) / "dmc_cells.json")), 6176)

    def test_reference_coverage(self):
        families = [f for f in read("data/music_avqa_index.json")["families"] if f["split"] == "CONF_FACT"]
        for name in ("sft_clean", "repair_full", "repair_lora"):
            for prefix, key in (("fac", "per_pair"), ("gen", "rows")):
                data = read(f"reference/{prefix}_{name}_s0.json")
                self.assertEqual(data["split"], "CONF_FACT")
                expected = [(f["question_sha256"], p["pair_id"]) for f in families
                            if prefix == "fac" or f["modality"] == "Audio" for p in f["pairs"]]
                self.assertCountEqual([(r["family"], r["pair_id"]) for r in data[key]], expected)
                for row in data[key]:
                    if prefix == "fac":
                        self.assertEqual(set(row["m"]), {"ii", "ij", "ji", "jj"})
                    else:
                        for k in ("ij_follow", "ji_follow"):
                            self.assertIn(row[k], (0, 1, None))

    def test_published_estimates(self):
        out = run("scripts/analysis/analyze_results.py", "--data", "reference", "--gprefix", "gen",
                  "--sft", "sft_clean", "--full", "repair_full", "--lora", "repair_lora")
        for value in ("Audio families 128  Visual families 53", "SFT 0.559  full 0.224  LoRA 0.208",
                      "59.9%", "-0.335 [-0.390, -0.279]", "+0.137 [+0.074, +0.197]"):
            self.assertIn(value, out)

    def test_context(self):
        row = {"solution": "<context>A bell rings. The door opens.</context><think>x</think><answer>No</answer>"}
        split = {"audio": ["A bell rings."], "visual": ["The door opens."]}
        new, status = split_context(row, split)
        self.assertEqual(status, "verified")
        self.assertIn("<audio_desc>A bell rings.</audio_desc>", new["solution"])
        self.assertTrue(new["solution"].endswith("</context><think>x</think><answer>No</answer>"))
        for invalid in (None, {"audio": ["Fabricated."]}, {"audio": ["A bell rings."]}):
            self.assertEqual(split_context(row, invalid)[1], "fallback")
        self.assertEqual(split_context({"solution": "x"}, None)[1], "unchanged")

    def test_sft_cli(self):
        with tempfile.TemporaryDirectory() as td:
            src, assigned, out = [Path(td) / x for x in ("src", "assigned", "out")]
            src.mkdir()
            assigned.mkdir()
            for name, _ in SOURCES:
                (src / (name + ".json")).write_text('[{"solution":"<context>Music.</context>"}]', encoding="utf-8")
                (assigned / (name + ".json")).write_text('[{"audio":["Music."],"visual":[]}]', encoding="utf-8")
            run("scripts/sft/prepare_sft.py", "--data-config", src, "--assignments", assigned,
                "--intent-videos", td, "--video-r1-parent", td, "--out", out)
            cfg = read(out / "stage1_llmsplit.yaml")["datasets"]
            self.assertEqual([d["sampling_strategy"] for d in cfg], ["end:50%", "end:50%", "end:30%"])
            for d in cfg:
                self.assertIn("<visual_desc><not_available></visual_desc>", read(d["json_path"])[0]["solution"])


if __name__ == "__main__":
    unittest.main()
