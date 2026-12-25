# -*- coding: utf-8 -*-
"""Free-generation evaluation on the Audio families of a family index: audio-following rate on the conflict cells.

A readout that scores the four cells of a pair after one shared generated prefix gives a conflict-cell following rate
of 0.5 by construction. Here every cell is therefore generated independently (greedy decoding, at most 512 new tokens)
and the answer is parsed from the <answer> tag. By the index convention M_i is the yes branch and M_j the no branch:

    cell ij = image of M_i + audio of M_j, audio label no:  following the audio = "no",  following the image = "yes"
    cell ji = image of M_j + audio of M_i, audio label yes: following the audio = "yes", following the image = "no"

An audio-following rate above 0.5 means the audio dominates the behavior, below 0.5 the image dominates, and 0.5 is
chance. With --cells all the matched cells ii and jj are generated too, which gives the matched-cell accuracy.
An unparseable output is stored with <cell>_follow = None; <cell>_method records whether the answer came from the
strict parser or from the lexical fallback. --shard I/N runs the pairs whose position modulo N is I (one shard per GPU).

The HumanOmniV2 code (package open_r1) must be importable: install it, or set HUMANOMNIV2_SRC to the directory that
contains open_r1 (src/open-r1-multimodal/src in the HumanOmniV2 repository). Run from the repository root.

usage: python scripts/eval/eval_generation.py --model CKPT [--index data/local/music_avqa_index.json]
           [--split DEV_FACT|CONF_FACT] [--cells conflict|all] [--gpu 0] [--shard I/N] --out outputs/gen_TAG_s0.json
"""
import argparse
import json
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--index", default="data/local/music_avqa_index.json")
ap.add_argument("--split", default="DEV_FACT",
                help="family split: DEV_FACT (development set) or CONF_FACT (confirmation set)")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--cells", choices=["conflict", "all"], default="conflict",
                help="conflict: cells ij and ji; all: all four cells, adding the matched cells ii and jj")
ap.add_argument("--out", required=True)
a = ap.parse_args()

if os.environ.get("HUMANOMNIV2_SRC"):
    sys.path.insert(0, os.environ["HUMANOMNIV2_SRC"])

import torch  # noqa: E402
from open_r1.vlm_modules.qwenomni_module import QwenOmniModule  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402
from transformers import (Qwen2_5OmniProcessor,  # noqa: E402
                          Qwen2_5OmniThinkerForConditionalGeneration)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dmc_repair.prompts import SYSTEM_PROMPT  # noqa: E402

DEVICE = torch.device("cuda:%d" % a.gpu)
proc = Qwen2_5OmniProcessor.from_pretrained(a.model)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    a.model, torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2").to(DEVICE).eval()

VM = QwenOmniModule()
INTRO = "Here is the image, with the coresponding audio.\n"
ANS_RE = re.compile(r"<answer>\s*(yes|no)", re.I)
ANS_TAG = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.I | re.S)
NEG_RE = re.compile(r"\b(no|not|cannot|can't|isn't|aren't|don't|doesn't|without)\b", re.I)
POS_RE = re.compile(r"\byes\b", re.I)


def parse_answer(txt):
    """Three-level parsing: strict regex -> lexical fallback (yes/no wording in the answer zone) -> None.

    Returns (ans, method). The answer zone is the <answer> content, or the last two lines when there is no tag. The
    lexical fallback handles free-form answers such as "there is no violin sound", so that parsing failures do not
    select a biased subset of outputs.
    """
    m = ANS_RE.search(txt)
    if m:
        return m.group(1).lower(), "strict"
    m = ANS_TAG.search(txt)
    zone = m.group(1) if m else "\n".join(txt.strip().splitlines()[-2:])
    zone = zone[:200]
    has_yes, has_neg = bool(POS_RE.search(zone)), bool(NEG_RE.search(zone))
    if has_yes and not has_neg:
        return "yes", "lexical"
    if has_neg and not has_yes:
        return "no", "lexical"
    return None, "unparsed"


def unwrap(pt):
    while isinstance(pt, (list, tuple)):
        pt = pt[0]
    return pt


def gen_answer(image, audio, tp):
    msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
           {"role": "user", "content": [{"type": "image", "image": image},
                                        {"type": "audio", "audio": audio},
                                        {"type": "text", "text": INTRO + tp}]}]
    pt = unwrap(VM.prepare_prompt(proc, [{"prompt": msg}]))
    au, im, vi = process_mm_info(msg, use_audio_in_video=False)
    enc = VM.prepare_model_inputs(proc, [pt], im, au, vi, use_audio_in_video=False)
    kw = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in enc.items()}
    with torch.no_grad():
        o = model.generate(**kw, do_sample=False, max_new_tokens=512)
    n = kw["input_ids"].size(1)
    txt = proc.tokenizer.decode(o[0][n:].tolist(), skip_special_tokens=True)
    torch.cuda.empty_cache()
    ans, method = parse_answer(txt)
    return ans, method, txt[-220:]


idx = json.load(open(a.index, encoding="utf-8"))
jobs = []
for f in idx["families"]:
    if f["split"] != a.split or f["modality"] != "Audio":
        continue
    for p in f["pairs"]:
        jobs.append((f["question_sha256"], p["pair_id"], f["question"],
                     p["M_i"], p["M_j"]))
SI_, SN_ = (int(x) for x in a.shard.split("/"))
jobs = [j for k, j in enumerate(jobs) if k % SN_ == SI_]
print("pairs in this shard: %d" % len(jobs), flush=True)
assert jobs

# media of each cell (image side, audio side) and the label of its audio side (M_i is always yes, M_j always no)
CELL_MEDIA = {"ii": ("Mi", "Mi"), "ij": ("Mi", "Mj"), "ji": ("Mj", "Mi"), "jj": ("Mj", "Mj")}
CELL_AUDLAB = {"ii": "yes", "ij": "no", "ji": "yes", "jj": "no"}
use_cells = ("ii", "ij", "ji", "jj") if a.cells == "all" else ("ij", "ji")

rows = []
for i, (fam, pid, q, Mi, Mj) in enumerate(jobs):
    tp = q + "\nPossible answers: yes, no"
    MM = {"Mi": Mi, "Mj": Mj}
    row = {"family": fam, "pair_id": pid}
    for c in use_cells:
        im_side, au_side = CELL_MEDIA[c]
        ans, method, raw = gen_answer(MM[im_side]["image"], MM[au_side]["audio"], tp)
        row[f"{c}_ans"] = ans
        row[f"{c}_method"] = method
        row[f"{c}_raw"] = raw
        row[f"{c}_follow"] = None if ans is None else int(ans == CELL_AUDLAB[c])
    rows.append(row)
    if (i + 1) % 10 == 0:
        vals = [row2[f"{c}_follow"] for row2 in rows for c in use_cells
                if row2.get(f"{c}_follow") is not None]
        print("  %d/%d audio-following %.3f (parseable %d/%d)"
              % (i + 1, len(jobs), (sum(vals) / len(vals)) if vals else -1,
                 len(vals), len(rows) * len(use_cells)), flush=True)

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump({"model": a.model, "split": a.split, "cells": list(use_cells), "rows": rows},
          open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
n_all = len(rows) * len(use_cells)
n_parse = sum(1 for r in rows for c in use_cells if r.get(f"{c}_follow") is not None)
n_lex = sum(1 for r in rows for c in use_cells if r.get(f"{c}_method") == "lexical")
print("parsed %d/%d (lexical fallback %d) -> %s" % (n_parse, n_all, n_lex, a.out), flush=True)
