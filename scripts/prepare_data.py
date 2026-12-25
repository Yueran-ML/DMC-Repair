"""Write local copies of the release data files with absolute media paths.

The files in data/ store media paths relative to a media root laid out as
    <media-root>/OmniInstruct/omni_music/audio/*.mp3, <media-root>/OmniInstruct/omni_music/image/*.jpeg   (MUSIC-AVQA)
    <media-root>/AVQA_R1/{train,valid}/...                                                               (AVQA)
This script joins every "audio" and "image" path with the media root and writes
    data/local/music_avqa_index.json, data/local/avqa_index.json, data/local/dmc_cells.json,
which are the defaults of the other scripts. Missing media files are reported.

usage: python scripts/prepare_data.py --media-root /path/to/media
"""
import argparse
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")

ap = argparse.ArgumentParser()
ap.add_argument("--media-root", required=True, help="directory that contains OmniInstruct/ and AVQA_R1/")
ap.add_argument("--out-dir", default=os.path.join(DATA, "local"))
a = ap.parse_args()
a.media_root = os.path.abspath(a.media_root)
os.makedirs(a.out_dir, exist_ok=True)


def absolute(path, counter):
    p = os.path.join(a.media_root, path)
    if not os.path.isfile(p):
        counter[0] += 1
    return p


for name in ("music_avqa_index.json", "avqa_index.json"):
    d = json.load(open(os.path.join(DATA, name), encoding="utf-8"))
    missing = [0]
    for fam in d["families"]:
        for pair in fam["pairs"]:
            for side in ("M_i", "M_j"):
                for k in ("audio", "image"):
                    pair[side][k] = absolute(pair[side][k], missing)
    json.dump(d, open(os.path.join(a.out_dir, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%-22s %4d families, %d missing media files" % (name, len(d["families"]), missing[0]))

cells = json.load(open(os.path.join(DATA, "dmc_cells.json"), encoding="utf-8"))
missing = [0]
for c in cells:
    for k in ("image", "audio"):
        c[k] = absolute(c[k], missing)
json.dump(cells, open(os.path.join(a.out_dir, "dmc_cells.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("%-22s %4d cells, %d missing media files" % ("dmc_cells.json", len(cells), missing[0]))
