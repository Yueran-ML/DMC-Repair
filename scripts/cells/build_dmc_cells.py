# -*- coding: utf-8 -*-
"""Build the DMC-Repair training cells (designated-modality counterfactuals) from MUSIC-AVQA.

Training samples that share a question but have different answers are paired (at most
--max-pairs-per-family pairs per question). Each pair (X, Y) of an Audio or Visual question yields the
complete 2x2 grid: the matched cells ii and jj are the original samples, and the counterfactual cells ij
and ji combine the image of one sample with the audio of the other. Each cell is labeled with the answer
of the sample that supplied its designated modality. Audio-Visual questions designate both modalities,
so only their matched cells ii and jj are kept. Every question and every media file of the family index
is excluded, so that no training cell shares content with the diagnostic.

Output rows: {question, modality, image, audio, correct, wrong, cell, pair_uid}; "correct" is the label
of the cell and "wrong" is the other answer of the pair (the negative of the hinge loss).

usage: python scripts/cells/build_dmc_cells.py --train-json /path/to/music_avqa2_omni_train.json \
           --media-dir /path/to/OmniInstruct/omni_music
"""
import argparse
import hashlib
import json
import os
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--train-json", required=True,
                help="MUSIC-AVQA training annotations of OmniInstruct (music_avqa2_omni_train.json)")
ap.add_argument("--media-dir", required=True,
                help="MUSIC-AVQA media folder of OmniInstruct, which contains image/ and audio/ "
                     "(<media-root of prepare_data.py>/OmniInstruct/omni_music)")
ap.add_argument("--index", default="data/music_avqa_index.json")
ap.add_argument("--max-pairs-per-family", type=int, default=6)
ap.add_argument("--out", default="outputs/dmc_cells.json")
a = ap.parse_args()

TR = json.load(open(a.train_json, encoding="utf-8"))
IDX = json.load(open(a.index, encoding="utf-8"))

banned_q, banned_media = set(), set()
for f in IDX["families"]:
    banned_q.add(f["question"].strip().lower())
    for p in f["pairs"]:
        for M in (p["M_i"], p["M_j"]):
            banned_media.add(os.path.basename(M["image"]))
            banned_media.add(os.path.basename(M["audio"]))

MEDIA_ROOT = a.media_dir


def fix_path(p):
    """Map a relative annotation path (.../<sub-folder>/<file>) into the media folder."""
    return os.path.join(MEDIA_ROOT, *p.split("/")[-2:])


byq = defaultdict(list)
for e in TR:
    q = e["question_content"].strip().lower()
    if q in banned_q:
        continue
    if os.path.basename(e["image"]) in banned_media or os.path.basename(e["audio"]) in banned_media:
        continue
    e = dict(e, image=fix_path(e["image"]), audio=fix_path(e["audio"]))
    if not (os.path.isfile(e["image"]) and os.path.isfile(e["audio"])):
        continue
    cat = e["category"]
    if isinstance(cat, str) and cat.startswith("["):
        cat = json.loads(cat)[0]
    byq[q].append({"image": e["image"], "audio": e["audio"],
                   "ans": str(e["answer"]).strip().lower(), "cat": cat})

random.seed(20260827)
rows, per_mod_cell = [], defaultdict(lambda: defaultdict(int))
n_fam = defaultdict(int)
for q, items in sorted(byq.items()):
    cat = items[0]["cat"]
    if cat not in ("Audio", "Visual", "Audio-Visual"):
        continue
    groups = defaultdict(list)
    for x in items:
        groups[x["ans"]].append(x)
    ks = sorted(groups)
    if len(ks) < 2:
        continue
    # sample pairs across answers (at most max_pairs_per_family per question)
    cand = []
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            A = random.sample(groups[ks[i]], min(3, len(groups[ks[i]])))
            B = random.sample(groups[ks[j]], min(3, len(groups[ks[j]])))
            for x in A:
                for y in B:
                    cand.append((x, y))
    random.shuffle(cand)
    cand = cand[: a.max_pairs_per_family]
    if not cand:
        continue
    n_fam[cat] += 1
    fam_id = hashlib.sha1(q.encode("utf-8")).hexdigest()[:12]
    for k, (X, Y) in enumerate(cand):
        uid = "%s#%d" % (fam_id, k)
        aX, aY = X["ans"], Y["ans"]
        # cell name: first letter = source of the image, second letter = source of the audio (i = X, j = Y)
        cells = {
            "ii": (X["image"], X["audio"]),
            "ij": (X["image"], Y["audio"]),
            "ji": (Y["image"], X["audio"]),
            "jj": (Y["image"], Y["audio"]),
        }
        if cat == "Audio":
            labels = {"ii": aX, "ij": aY, "ji": aX, "jj": aY}
            use = ("ii", "ij", "ji", "jj")
        elif cat == "Visual":
            labels = {"ii": aX, "ij": aX, "ji": aY, "jj": aY}
            use = ("ii", "ij", "ji", "jj")
        else:  # Audio-Visual: matched cells only
            labels = {"ii": aX, "jj": aY}
            use = ("ii", "jj")
        for c in use:
            img, aud = cells[c]
            correct = labels[c]
            wrong = aY if correct == aX else aX
            rows.append({"question": q, "modality": cat, "cell": c,
                         "image": img, "audio": aud,
                         "correct": correct, "wrong": wrong,
                         "pair_uid": uid})
            per_mod_cell[cat][c] += 1

print("families:", dict(n_fam), " total cells:", len(rows))
for m in per_mod_cell:
    print(" ", m, dict(per_mod_cell[m]))
# sanity check: no cell type may have a constant label, which a constant answer would fit
for m, cs in per_mod_cell.items():
    for c in cs:
        labs = set(r["correct"] for r in rows if r["modality"] == m and r["cell"] == c)
        assert len(labs) >= 2, "%s %s: degenerate labels" % (m, c)
assert len(rows) >= 3000, "cell pool is unexpectedly small"
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
print("->", a.out)
