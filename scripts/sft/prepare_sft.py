"""Prepare HumanOmniV2 cold-start annotations from local sentence assignments.

No model calls are made here. The input lists are aligned by row, see docs/SFT_CLEAN.md.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

# Sampling is performed once, by HumanOmniV2's loader after conversion.
SOURCES = (("emer_rewrite", 50), ("social_iq_v2_rewrite", 50), ("Video-R1_rewrite", 30))
AUDIO = re.compile(r"\b(vocal|voices?|tones?|pitch|speech|speaks?|speaking|says|said|saying|"
                   r"sounds?|audio|music|loud|loudly|quiet|quietly|whispers?|shouts?|intonation|"
                   r"hears?|heard|hearing|utters?|accents?|rhythm|melody|noises?|sings?|singing)\b", re.I)
VISUAL = re.compile(r"\b(facial|expressions?|eyes?|brows?|smiles?|smiling|gestures?|postures?|"
                    r"wearing|clothes|uniforms?|background|scene|visual|appears?|looks?|seen|"
                    r"visible|images?|frames?|heads?|hands?|colors?|colours?|light|camera|screen)\b", re.I)


def normalize(text):
    return " ".join(text.split())


def verified(ctx, split):
    if not isinstance(split, dict):
        return None
    lines = []
    covered = set()
    for key in ("audio", "visual"):
        parts = split.get(key, [])
        if not isinstance(parts, list) or not all(isinstance(s, str) for s in parts):
            return None
        group = [normalize(x) for x in parts if x.strip()]
        for s in group:
            start = ctx.find(s)
            if start == -1:
                return None
            covered.update(range(start, start + len(s)))
        lines.append(group)
    return lines if len(covered) >= 0.85 * len(ctx) else None


def fallback(ctx):
    audio, visual = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", ctx):
        if not sentence:
            continue
        if AUDIO.search(sentence):
            audio.append(sentence)
            if not VISUAL.search(sentence):
                continue
        visual.append(sentence)
    return audio, visual


def split_context(row, selection):
    before, sep, rest = row["solution"].partition("<context>")
    ctx, end, after = rest.partition("</context>")
    if not sep or not end:
        return row, "unchanged"
    ctx = normalize(ctx)
    if "<audio_desc>" in ctx or "<visual_desc>" in ctx:
        raise ValueError("Expected the original unsplit context.")
    parts = verified(ctx, selection)
    audio, visual = parts if parts is not None else fallback(ctx)
    a = " ".join(audio) or "<not_available>"
    v = " ".join(visual) or "<not_available>"
    solution = (f"{before}<context>\n<audio_desc>{a}</audio_desc>\n"
                f"<visual_desc>{v}</visual_desc>\n</context>{after}")
    return dict(row, solution=solution), "verified" if parts is not None else "fallback"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", required=True, type=Path)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--intent-videos", required=True, type=Path)
    parser.add_argument("--video-r1-parent", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/sft_data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = []
    for name, fraction in SOURCES:
        filename = name + ".json"
        rows = json.loads((args.data_config / filename).read_text(encoding="utf-8"))
        splits = json.loads((args.assignments / filename).read_text(encoding="utf-8"))
        if not isinstance(splits, list) or len(rows) != len(splits):
            parser.error(f"{filename}: expected one assignment per source row ({len(rows)})")
        counts = Counter()
        converted = []
        for row, split in zip(rows, splits):
            result, status = split_context(row, split)
            counts[status] += 1
            converted.append(result)
        target = args.out / (name + ".llmsplit.json")
        target.write_text(json.dumps(converted, ensure_ascii=False), encoding="utf-8")
        media = args.video_r1_parent if name == "Video-R1_rewrite" else args.intent_videos
        config.append(dict(json_path=str(target.resolve()), data_root=str(media.resolve()),
                           sampling_strategy=f"end:{fraction}%"))
        print(name, dict(counts), "selected by loader:", (len(rows) * fraction + 99) // 100)
    # JSON syntax is accepted by the upstream YAML reader.
    (args.out / "stage1_llmsplit.yaml").write_text(
        json.dumps({"datasets": config}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
