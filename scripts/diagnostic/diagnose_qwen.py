# -*- coding: utf-8 -*-
"""Factorized Modality Diagnostic of a Qwen2.5-Omni checkpoint under the native prompt.

For every pair (M_i, M_j) of a question family, the image source and the audio source are crossed, giving four cells:

                 audio = A_i          audio = A_j
    image = I_i  (i,i) = M_i          (i,j) audio swapped
    image = I_j  (j,i) image swapped  (j,j) = M_j

In each cell the teacher-forced answer margin m = log p(yes) - log p(no) is read after the native prompt (HumanOmniV2
system prompt, image, audio and question) followed by "<answer>" (--readout direct, the direct answer scoring of the
paper), or after the model's own <context>/<think> reasoning, generated once on M_i and shared by the four cells
(--readout prod). With the labels aligned to side i (lam = +1, because M_i is always the "yes" row of the index):

    E_audio = lam * 1/2 [(m_ii - m_ij) + (m_ji - m_jj)]    audio effect E_A
    E_image = lam * 1/2 [(m_ii - m_ji) + (m_ij - m_jj)]    image effect E_V
    INT     = lam * [(m_ii - m_ij) - (m_ji - m_jj)]        interaction
    SI      = E_image / (|E_audio| + |E_image|)            per pair

On Audio questions the image is the non-designated modality, so a large E_image is the cross-modal shortcut; on Visual
questions a large E_image is correct and E_audio should be close to zero. The printed summary is grouped by the
designated modality annotated in the dataset, with 95% family-cluster bootstrap CIs. The pre-registered family-level
analysis (SI = |E_V| / (|E_A| + |E_V|) per family) is scripts/analysis/analyze_results.py, which reads the "per_pair"
rows written here.

The HumanOmniV2 code (package open_r1) must be importable: install it, or set HUMANOMNIV2_SRC to the directory that
contains open_r1 (src/open-r1-multimodal/src in the HumanOmniV2 repository). Run from the repository root.

usage: python scripts/diagnostic/diagnose_qwen.py --model CKPT [--lora ADAPTER]
           [--index data/local/music_avqa_index.json] [--split DEV_FACT|CONF_FACT] [--readout direct|prod]
           [--attn flash_attention_2|sdpa] [--gpu 0] [--shard I/N] --out outputs/fac_TAG_s0.json
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--readout", default="direct", choices=["direct", "prod"])
ap.add_argument("--index", default="data/local/music_avqa_index.json",
                help="family index of the diagnostic with absolute media paths, as written by "
                     "scripts/prepare_data.py (data/local/avqa_index.json for AVQA)")
ap.add_argument("--split", default="DEV_FACT",
                help="DEV_FACT (development set) or CONF_FACT (confirmation set, used only to report the final "
                     "results and never for design choices)")
ap.add_argument("--shard", default="0/1", help="I/N: run the pairs whose position modulo N is I (one shard per GPU)")
ap.add_argument("--lora", default=None, help="optional LoRA adapter directory applied on top of --model")
ap.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa"],
                help="attention implementation; the zero-shot AVQA runs of the paper used sdpa")
ap.add_argument("--out", required=True)
a = ap.parse_args()

IDX = json.load(open(a.index, encoding="utf-8"))

import torch                                                       # noqa: E402
if os.environ.get("HUMANOMNIV2_SRC"):
    sys.path.insert(0, os.environ["HUMANOMNIV2_SRC"])
from open_r1.vlm_modules.qwenomni_module import QwenOmniModule      # noqa: E402
from qwen_omni_utils import process_mm_info                         # noqa: E402
from transformers import (Qwen2_5OmniProcessor,                     # noqa: E402
                          Qwen2_5OmniThinkerForConditionalGeneration)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dmc_repair.prompts import SYSTEM_PROMPT  # noqa: E402

DEVICE = torch.device("cuda:%d" % a.gpu)
proc = Qwen2_5OmniProcessor.from_pretrained(a.model)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    a.model, torch_dtype=torch.bfloat16,
    attn_implementation=a.attn).to(DEVICE)
if a.lora:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.lora)
    print("loaded LoRA adapter: %s" % a.lora, flush=True)
model.eval()
VM = QwenOmniModule()
INTRO = "Here is the image, with the coresponding audio.\n"
OPTS, ANS = ["yes", "no"], "<answer>"
TOKS = [proc.tokenizer(x, add_special_tokens=False)["input_ids"][0] for x in OPTS]


def gen_prefix(image, audio, tp):
    """Generate the <context>/<think> reasoning once from M_i of the pair; the four cells share this prefix.

    With the prefix fixed, only the media change between the cells, so the effects are controlled direct effects of
    the media (off-manifold for the swapped cells). A prefix that changed with the cell would mix prefix differences
    into E_audio and E_image.
    """
    msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
           {"role": "user", "content": [{"type": "image", "image": image},
                                        {"type": "audio", "audio": audio},
                                        {"type": "text", "text": INTRO + tp}]}]
    pt = unwrap(VM.prepare_prompt(proc, [{"prompt": msg}]))
    au, im, vi = process_mm_info(msg, use_audio_in_video=False)
    enc = VM.prepare_model_inputs(proc, [pt], im, au, vi,
                                  use_audio_in_video=False)
    kw = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in enc.items()}
    with torch.no_grad():
        o = model.generate(**kw, do_sample=False, max_new_tokens=512)
    n = kw["input_ids"].size(1)
    txt = proc.tokenizer.decode(o[0][n:].tolist(), skip_special_tokens=True)
    torch.cuda.empty_cache()
    ia = txt.find(ANS)
    return (txt[:ia] if ia > 0 else txt) + ANS


def unwrap(pt):
    while isinstance(pt, (list, tuple)):
        pt = pt[0]
    return pt


def margin(image, audio, tp, tail):
    """Teacher-forced yes/no answer margin log p(yes) - log p(no) at the position after the prompt and `tail`."""
    msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
           {"role": "user", "content": [{"type": "image", "image": image},
                                        {"type": "audio", "audio": audio},
                                        {"type": "text", "text": INTRO + tp}]}]
    pt = unwrap(VM.prepare_prompt(proc, [{"prompt": msg}]))
    au, im, vi = process_mm_info(msg, use_audio_in_video=False)
    enc = VM.prepare_model_inputs(proc, [pt + tail], im, au, vi,
                                  use_audio_in_video=False)
    kw = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in enc.items()}
    kw["use_cache"] = False
    kw["return_dict"] = True
    with torch.no_grad():
        o = model(**kw)
    lp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
    torch.cuda.empty_cache()
    return float(lp[TOKS[0]] - lp[TOKS[1]])


def jobs():
    """Yield (family, pair_id, question, modality, stratum, I, A, lam, tail) for every pair of the chosen split."""
    for f in IDX["families"]:
        if f["split"] != a.split:
            continue
        for p in f["pairs"]:
            # in the index M_i is always the "yes" row and M_j the "no" row, so lam = +1
            yield (f["question_sha256"], p["pair_id"], f["question"],
                   f["modality"], None,
                   {"i": p["M_i"]["image"], "j": p["M_j"]["image"]},
                   {"i": p["M_i"]["audio"], "j": p["M_j"]["audio"]},
                   1.0, None)          # None: the prefix is built below according to --readout


SI_, SN_ = (int(x) for x in a.shard.split("/"))
ALL = [j for k, j in enumerate(jobs()) if k % SN_ == SI_]
print("shard %s  jobs %d" % (a.shard, len(ALL)), flush=True)

ROWS = []
for gi, (h, pid_, q, mod_, str_, I, A, lam, tail) in enumerate(ALL):
    tp = q + "\nPossible answers: " + ", ".join(OPTS)
    if tail is None:            # build the answer prefix according to --readout
        tail = gen_prefix(I["i"], A["i"], tp) if a.readout == "prod" else ANS
    m = {}
    for ki in ("i", "j"):
        for ka in ("i", "j"):
            m[ki + ka] = margin(I[ki], A[ka], tp, tail)
    e_aud = lam * 0.5 * ((m["ii"] - m["ij"]) + (m["ji"] - m["jj"]))
    e_img = lam * 0.5 * ((m["ii"] - m["ji"]) + (m["ij"] - m["jj"]))
    inter = lam * ((m["ii"] - m["ij"]) - (m["ji"] - m["jj"]))
    ROWS.append({"family": h, "pair_id": pid_,
                 "modality": mod_, "stratum": str_,
                 "question": q, "m": m, "E_audio": e_aud, "E_image": e_img,
                 "INT": inter,
                 "SI": (e_img / (abs(e_aud) + abs(e_img))
                        if (abs(e_aud) + abs(e_img)) > 1e-9 else 0.0)})
    if (gi + 1) % 20 == 0:
        print("  %d/%d" % (gi + 1, len(ALL)), flush=True)

import numpy as np                                                  # noqa: E402
import collections                                                  # noqa: E402

rng = np.random.default_rng(20260815)


def fam_ci(vals, fams):
    """Point estimate and 95% CI of a family-cluster bootstrap (the family is the independent unit)."""
    byf = collections.defaultdict(list)
    for v, f in zip(vals, fams):
        byf[f].append(v)
    keys = sorted(byf)
    if len(keys) < 2:
        return float(np.mean(vals)), None, None
    pt = float(np.mean([np.mean(byf[k]) for k in keys]))
    bs = sorted(float(np.mean([np.mean(byf[keys[i]])
                               for i in rng.integers(0, len(keys), len(keys))]))
                for _ in range(8000))
    return pt, bs[int(0.025 * 8000)], bs[int(0.975 * 8000)]


print("\n%-14s %-5s %-24s %-24s %s"
      % ("designated", "pairs", "E_audio [95% CI]", "E_image [95% CI]", "SI"))
SUM = {}
for mod in ("Audio", "Audio-Visual", "Visual"):
    sub = [x for x in ROWS if x["modality"] == mod]
    if not sub:
        continue
    fams = [x["family"] for x in sub]
    ea, eal, eah = fam_ci([x["E_audio"] for x in sub], fams)
    ei, eil, eih = fam_ci([x["E_image"] for x in sub], fams)
    si, sil, sih = fam_ci([x["SI"] for x in sub], fams)
    SUM[mod] = {"n_pairs": len(sub), "n_families": len(set(fams)),
                "E_audio": ea, "E_audio_CI": [eal, eah],
                "E_image": ei, "E_image_CI": [eil, eih],
                "SI": si, "SI_CI": [sil, sih]}
    f2 = (lambda v: "%+.3f" % v if v is not None else "  n/a")
    print("%-14s %-5d %-24s %-24s %s"
          % (mod, len(sub), "%+.3f [%s,%s]" % (ea, f2(eal), f2(eah)),
             "%+.3f [%s,%s]" % (ei, f2(eil), f2(eih)),
             "%+.3f [%s,%s]" % (si, f2(sil), f2(sih))))

out = {"protocol": "FACTORIAL_MODALITY_SWAP_V1", "readout": a.readout, "attn": a.attn,
       "index": a.index, "split": a.split, "shard": a.shard,
       "primary_outcome": "modality use (sensitivity of the answer margin to each input); correctness is not part "
                          "of the measure and accuracy is not used as a criterion",
       "why": "the full 2x2 grid of image and audio sources separates the image effect from the audio effect; "
              "the results are stratified by the designated modality annotated in the dataset",
       "definitions": {
           "E_audio": "lam*0.5*[(m_ii-m_ij)+(m_ji-m_jj)], main effect of swapping the audio (audio effect E_A)",
           "E_image": "lam*0.5*[(m_ii-m_ji)+(m_ij-m_jj)], main effect of swapping the image (image effect E_V)",
           "SI": "E_image/(|E_audio|+|E_image|); it measures a shortcut only on Audio questions, since a large "
                 "E_image is the correct behavior on Visual questions"},
       "by_modality": SUM, "per_pair": ROWS}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("\n-> %s" % a.out)
