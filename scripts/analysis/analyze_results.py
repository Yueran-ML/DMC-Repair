# -*- coding: utf-8 -*-
"""Pre-registered analysis: confirmation tests H1-H5, G1, G2 and the construction controls.

The script only reads result files. For each checkpoint it computes the family-level audio effect E_A, image effect
E_V and Shortcut Index SI = |E_V| / (|E_A| + |E_V|), and the audio-following rate on the conflict cells. All
comparisons are paired over the same families. Each bootstrap resample draws one set of families and recomputes every
composite statistic on it (the terms are not resampled separately). The tests run in a fixed order; after the first
test that fails, the remaining tests are reported as descriptive.

Diagnostic results: <prefix>_<tag>_s*.json from scripts/diagnostic/diagnose_qwen.py, "per_pair" rows
    {family, modality, m: {ii, ij, ji, jj}} (e.g. fac_<tag>_s*.json, or conf_fac_<tag>_s*.json on the confirmation set)
Generation results: <gprefix>_<tag>_s*.json from scripts/eval/eval_generation.py, rows
    {family, ij_ans, ij_method, ij_follow, ji_...} (e.g. genconf_<tag>_s*.json, or conf_gen_<tag>_s*.json)

usage: python scripts/analysis/analyze_results.py --data DIR --prefix fac --gprefix genconf --sft SFT_TAG
           --full REPAIR_TAG --rl RL_TAG [--lora LORA_TAG --onedir SINGLE_DIRECTION_TAG --mmlabel MISMATCH_TAG
           --dropout DROPOUT_TAG] [--gsft SFT_GENERATION_TAG]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--prefix", default="fac")
ap.add_argument("--gprefix", default="genconf")
ap.add_argument("--sft", required=True)
ap.add_argument("--full", required=True)
ap.add_argument("--rl", default="")
ap.add_argument("--lora", default="")
ap.add_argument("--onedir", default="")
ap.add_argument("--mmlabel", default="")
ap.add_argument("--dropout", default="")
ap.add_argument("--gsft", default="", help="tag of the SFT generation results, if different from --sft")
ap.add_argument("--nb", type=int, default=10000)
a = ap.parse_args()
rng = np.random.default_rng(20260826)


def load_fac(tag):
    rows = []
    for f in sorted(glob.glob(os.path.join(a.data, f"{a.prefix}_{tag}_s*.json"))):
        rows += json.load(open(f, encoding="utf-8"))["per_pair"]
    if not rows:
        ap.error(f"No diagnostic rows for {tag!r} in {a.data} (prefix {a.prefix!r})")
    return rows


def fam_stats(rows, mod):
    """Family level: E_A, E_V (signed) and V (unsigned image effect), each averaged over the pairs of the family"""
    d = defaultdict(list)
    for r in rows:
        if r["modality"] == mod:
            m = r["m"]
            EA = 0.5 * ((m["ii"] - m["ij"]) + (m["ji"] - m["jj"]))
            EV = 0.5 * ((m["ii"] - m["ji"]) + (m["ij"] - m["jj"]))
            V = 0.5 * (abs(m["ii"] - m["ji"]) + abs(m["ij"] - m["jj"]))
            d[r["family"]].append((EA, EV, V))
    return {k: tuple(float(np.mean([x[i] for x in v])) for i in range(3)) for k, v in d.items()}


def si_of(s):
    ea, ev = s[0], s[1]
    return abs(ev) / (abs(ea) + abs(ev)) if abs(ea) + abs(ev) > 0 else None


def load_gen(tag):
    """All-cells rule: each pre-specified conflict cell scores 1 (follows the audio) or 0 (anything else: follows the
    image, unparseable or a mismatch answer); the number of unparseable answers is also returned"""
    d = defaultdict(list)
    n_all = n_unp = 0
    for f in sorted(glob.glob(os.path.join(a.data, f"{a.gprefix}_{tag}_s*.json"))):
        j = json.load(open(f, encoding="utf-8"))
        rows = j["rows"] if isinstance(j, dict) else j
        for r in rows:
            for c in ("ij", "ji"):
                if f"{c}_follow" not in r:
                    continue
                n_all += 1
                v = r[f"{c}_follow"]
                if v is None:
                    n_unp += 1
                d[r["family"]].append((1 if v == 1 else 0, 0 if v is None else 1))
    per = {k: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for k, v in d.items()}
    return per, n_all, n_unp


def boot(fams, fn):
    """fn(list_of_families) -> scalar; resamples the given families and returns (point estimate, L95, U95)"""
    fams = list(fams)
    pt = fn(fams)
    idx = np.arange(len(fams))
    st = np.sort([fn([fams[i] for i in rng.integers(0, len(fams), len(fams))]) for _ in range(a.nb)])
    return pt, st[int(0.025 * a.nb)], st[int(0.975 * a.nb)]


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


F = {k: load_fac(v) for k, v in (("sft", a.sft), ("full", a.full), ("rl", a.rl), ("lora", a.lora),
                                  ("onedir", a.onedir), ("mmlabel", a.mmlabel), ("dropout", a.dropout)) if v}
S = {k: {mod: fam_stats(rows, mod) for mod in ("Audio", "Visual")} for k, rows in F.items()}
G = {}
for k, v in (("sft", a.gsft or a.sft), ("full", a.full), ("rl", a.rl), ("lora", a.lora), ("onedir", a.onedir),
             ("mmlabel", a.mmlabel), ("dropout", a.dropout)):
    if v:
        per, n_all, n_unp = load_gen(v)
        if per:
            G[k] = (per, n_all, n_unp)

SIA = {k: {f: si_of(s) for f, s in S[k]["Audio"].items() if si_of(s) is not None} for k in S}
SIV = {k: {f: si_of(s) for f, s in S[k]["Visual"].items() if si_of(s) is not None} for k in S}
fa = sorted(set(SIA["sft"]) & set(SIA["full"]) & (set(SIA["rl"]) if "rl" in SIA else set(SIA["sft"])))
fv = sorted(set(SIV["sft"]) & set(SIV["full"]))
print(f"Audio families {len(fa)}  Visual families {len(fv)}  models: {list(S)}  generation results: {list(G)}")
print(f"Audio SI point estimates: SFT {np.mean([SIA['sft'][f] for f in fa]):.3f}  full {np.mean([SIA['full'][f] for f in fa]):.3f}"
      + (f"  RL {np.mean([SIA['rl'][f] for f in fa]):.3f}" if "rl" in SIA else "")
      + (f"  LoRA {np.mean([SIA['lora'][f] for f in fa if f in SIA['lora']]):.3f}" if "lora" in SIA else ""))

if fa:
    initial = np.mean([SIA["sft"][f] for f in fa])
    repaired = np.mean([SIA["full"][f] for f in fa])
    if initial:
        print(f"Relative reduction in Audio SI: {100 * (initial - repaired) / initial:.1f}%")

seq_ok = True
def gate(name, ok, detail):
    global seq_ok
    status = ("PASS" if ok else "FAIL") if seq_ok else ("(descriptive) " + ("met" if ok else "not met"))
    print(f"  {name}: {status}   {detail}")
    if not ok:
        seq_ok = False

print("\n=== Pre-registered tests in fixed order ===")
# H1: Audio-question delta SI (full - sft), U95 < 0
h1 = boot(fa, lambda fs: np.mean([SIA["full"][f] - SIA["sft"][f] for f in fs]))
gate("H1  Audio delta SI (full-SFT)", h1[2] < 0, fmt(h1))
# G1: gain in audio-following under free generation (all-cells rule), delta p (full - sft), L95 > 0
if "full" in G and "sft" in G:
    gf = sorted(set(G["full"][0]) & set(G["sft"][0]))
    g1 = boot(gf, lambda fs: np.mean([G["full"][0][f][0] - G["sft"][0][f][0] for f in fs]))
    pS = np.mean([G["sft"][0][f][0] for f in gf]); pF = np.mean([G["full"][0][f][0] for f in gf])
    gate("G1  audio-following delta (full-SFT), all cells", g1[1] > 0, fmt(g1) + f"  p_S={pS:.3f} p_F={pF:.3f}  unparseable SFT {G['sft'][2]}/{G['sft'][1]} full {G['full'][2]}/{G['full'][1]}")
# G2: the RL endpoint retains >= 80% of the generation gain: L95[p_R - 0.8 p_F - 0.2 p_S] > 0
if "rl" in G and "full" in G and "sft" in G:
    gr = sorted(set(G["rl"][0]) & set(G["full"][0]) & set(G["sft"][0]))
    g2 = boot(gr, lambda fs: np.mean([G["rl"][0][f][0] - 0.8 * G["full"][0][f][0] - 0.2 * G["sft"][0][f][0] for f in fs]))
    pR = np.mean([G["rl"][0][f][0] for f in gr])
    gate("G2  RL generation retention [p_R-0.8p_F-0.2p_S]", g2[1] > 0, fmt(g2) + f"  p_R={pR:.3f}  unparseable RL {G['rl'][2]}/{G['rl'][1]}")
# H4: the RL endpoint retains >= 80% of the repair gain in SI: U95[D - 0.2 B] < 0, B=SI_sft-SI_full, D=SI_rl-SI_full
if "rl" in SIA:
    h4 = boot(fa, lambda fs: np.mean([(SIA["rl"][f] - SIA["full"][f]) - 0.2 * (SIA["sft"][f] - SIA["full"][f]) for f in fs]))
    dD = boot(fa, lambda fs: np.mean([SIA["rl"][f] - SIA["full"][f] for f in fs]))
    gate("H4  SI retention [D-0.2B]", h4[2] < 0, fmt(h4) + f"  (D={fmt(dD)})")
# H3: Visual-question delta SI (full - sft), L95 > -0.10
h3 = boot(fv, lambda fs: np.mean([SIV["full"][f] - SIV["sft"][f] for f in fs]))
gate("H3  Visual delta SI (full-SFT)", h3[1] > -0.10, fmt(h3))
# H2: two-sided equivalence of the Audio-question E_V, |E_V(full)| <= 0.10 |E_V(sft)| (joint bootstrap)
fe = sorted(set(S["sft"]["Audio"]) & set(S["full"]["Audio"]))
def ev_mean(k, fs): return np.mean([S[k]["Audio"][f][1] for f in fs])
def v_mean(k, fs): return np.mean([S[k]["Audio"][f][2] for f in fs])
h2u = boot(fe, lambda fs: ev_mean("full", fs) - 0.10 * abs(ev_mean("sft", fs)))
h2l = boot(fe, lambda fs: ev_mean("full", fs) + 0.10 * abs(ev_mean("sft", fs)))
gate("H2  Audio E_V equivalence (+/-10% of the SFT magnitude)", h2u[2] < 0 and h2l[1] > 0,
     f"E_V full={ev_mean('full', fe):+.3f} sft={ev_mean('sft', fe):+.3f}  upper test {fmt(h2u)}  lower test {fmt(h2l)}")
vr = boot(fe, lambda fs: v_mean("full", fs) / v_mean("sft", fs))
print(f"      (descriptive) ratio of the unsigned image effect, mean V(full) / mean V(SFT) = {fmt(vr)}")
# H5: LoRA variant (supporting test)
if "lora" in SIA:
    fl = sorted(set(SIA["lora"]) & set(SIA["sft"]))
    h5 = boot(fl, lambda fs: np.mean([SIA["lora"][f] - SIA["sft"][f] for f in fs]))
    gate("H5  Audio delta SI (LoRA-SFT) (supporting)", h5[2] < 0, fmt(h5))

print("\n=== Construction controls (paired against the LoRA reference; not gated) ===")
if "lora" in SIA:
    for k, name in (("onedir", "single-direction cells"), ("mmlabel", "mismatch labels"), ("dropout", "modality dropout")):
        if k in SIA:
            fk = sorted(set(SIA[k]) & set(SIA["lora"]))
            c = boot(fk, lambda fs: np.mean([SIA[k][f] - SIA["lora"][f] for f in fs]))
            print(f"  {name}: Audio SI({k})-SI(LoRA) = {fmt(c)}  predicted L95>0 -> {'met' if c[1] > 0 else 'not met'}")
    if "dropout" in G and "lora" in G:
        fg = sorted(set(G["dropout"][0]) & set(G["lora"][0]))
        c = boot(fg, lambda fs: np.mean([G["lora"][0][f][0] - G["dropout"][0][f][0] for f in fs]))
        print(f"  modality dropout, main comparison: audio-following (all cells) p_lora-p_dropout = {fmt(c)}  predicted L95>0 -> {'met' if c[1] > 0 else 'not met'}")
    if "mmlabel" in G:
        per, n_all, n_unp = G["mmlabel"]
        print(f"  mismatch labels: unparseable rate (including mismatch answers) {n_unp}/{n_all}, audio-following (all cells) {np.mean([v[0] for v in per.values()]):.3f}")
for k in G:
    per, n_all, n_unp = G[k]
    print(f"  [unparseable rate] {k}: {n_unp}/{n_all} = {n_unp / max(n_all, 1):.3f}")
