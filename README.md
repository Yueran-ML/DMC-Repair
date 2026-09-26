# Seeing What Should Be Heard: Diagnosing and Repairing Cross-Modal Shortcuts in Omni-Modal LLMs

This repository contains the core scripts and data of the paper: the **Factorized Modality Diagnostic** (Section 3),
**DMC-Repair** (Section 4), and the evaluation and analysis of the main results (Section 5.2). The complete code,
including the construction controls, the MiniCPM-o-2.6 experiments, the AVHBench evaluation and the subsequent RL,
will be released upon acceptance.

## Method in brief

For a question q, the diagnostic takes an *own* sample with answer `yes` and a *partner* sample with answer `no`,
and evaluates the four combinations (*cells*) of the image of one of them with the audio of one of them.
With m_uv the teacher-forced margin log p(yes) - log p(no) after `<answer>` in the cell that takes the image of u
and the audio of v,

```
E_A = [(m_oo - m_ox) + (m_xo - m_xx)] / 2        audio main effect
E_V = [(m_oo - m_xo) + (m_ox - m_xx)] / 2        image main effect
SI  = |E_V| / (|E_A| + |E_V|)                    Shortcut Index
```

SI is the image's share of the answer effect. It is ideally 0 on Audio questions and 1 on Visual questions.
DMC-Repair builds the same 2x2 grids from training pairs, labels every cell with the answer of the sample that
supplied the designated modality, and minimizes a hinge loss on the gap between the length-normalized
log-likelihoods of the label and of the other answer of the pair.

In the code and data files, the own sample is `M_i` and the partner sample is `M_j`. A cell name gives the source of
the image and then the source of the audio: `ii` = (i_o, a_o), `ij` = (i_o, a_x), `ji` = (i_x, a_o), `jj` = (i_x, a_x).

## Contents

```
dmc_repair/prompts.py                 system prompt of HumanOmniV2 (the native prompt)
data/music_avqa_index.json            MUSIC-AVQA diagnostic families (130 development, 257 confirmation)
data/avqa_index.json                  AVQA diagnostic families (104, zero-shot)
data/dmc_cells.json                   DMC-Repair training cells used in the paper (6,176)
scripts/prepare_data.py               writes data/local/*.json with absolute media paths
scripts/diagnostic/diagnose_qwen.py   Factorized Modality Diagnostic
scripts/cells/build_dmc_cells.py      construction of the training cells
scripts/train/repair_qwen.py          DMC-Repair training (full fine-tuning or LoRA)
scripts/eval/eval_generation.py       free generation on the conflict and matched cells
scripts/analysis/analyze_results.py   Shortcut Index, main effects and Audio-Following with bootstrap CIs
```

Each family of the two index files has a `question`, its designated `modality` (Audio, Visual or Audio-Visual), a
`split` and two `pairs` of samples `M_i` and `M_j`. `DEV_FACT` marks the development set, which serves as the
validation set for all design choices, and `CONF_FACT` marks the confirmation set, which serves as the test set and
was evaluated only after all checkpoints were frozen. Each training cell has a `question`, `modality`, `cell`,
`image`, `audio`, the designated-modality label `correct`, and the other answer of its pair `wrong`.

## Setup

The scripts reuse the model wrapper of the HumanOmniV2 code base (package `open_r1`). Install the environment of
[HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2) (transformers 4.52.0, PyTorch 2.5.1, flash-attention), then

```bash
pip install -r requirements.txt
export HUMANOMNIV2_SRC=/path/to/HumanOmniV2/src/open-r1-multimodal/src   # the directory that contains open_r1
```

If importing `open_r1` fails with a `KeyError` for `API` or `API_KEY`, set these two environment variables to any
value; no script here calls a judge model. The models are Qwen2.5-Omni-7B (thinker), HumanOmniV2, and SFT_clean,
the starting checkpoint of the repair, which is trained on the cold-start data of HumanOmniV2 (Appendix A).

Place the media under one directory: MUSIC-AVQA as distributed with OmniInstruct in
`<media-root>/OmniInstruct/omni_music/{audio,image}/`, and, for the zero-shot diagnostic, the AVQA items of
`OmniInstruct_v1` in `<media-root>/AVQA_R1/{train,valid}/{audios,images}/`. Then run, from the repository root,

```bash
python scripts/prepare_data.py --media-root /path/to/media
mkdir -p outputs/dev outputs/conf outputs/avqa
```

## Usage

All GPU scripts accept `--gpu` and `--shard i/n`, and the paper runs four shards in parallel. `$CKPT` is a model
directory and `$TAG` a short name for it.

**Diagnostic.**

```bash
for s in 0 1 2 3; do
  python scripts/diagnostic/diagnose_qwen.py --model $CKPT --split DEV_FACT --readout direct \
      --gpu $s --shard $s/4 --out outputs/dev/fac_${TAG}_s$s.json &
done; wait
```

`--split CONF_FACT` evaluates the confirmation set, and `--readout prod` rescores the margin after the model's own
reasoning. For zero-shot AVQA, add `--index data/local/avqa_index.json --attn sdpa`, since the AVQA runs of the paper
used SDPA attention.

**Training cells.** `data/dmc_cells.json` is the pool used in the paper. It was built by

```bash
python scripts/cells/build_dmc_cells.py --train-json /path/to/music_avqa2_omni_train.json \
    --media-dir /path/to/media/OmniInstruct/omni_music --out outputs/dmc_cells.json
```

which excludes every question and media file of the diagnostic sets.

**DMC-Repair.** The repaired model of the paper is fully fine-tuned from SFT_clean, and the LoRA model is the
reference for the construction controls:

```bash
torchrun --nproc_per_node 4 scripts/train/repair_qwen.py --model $SFT_CLEAN \
    --full-param --lr 1e-5 --merge-out outputs/repair_full
torchrun --nproc_per_node 4 scripts/train/repair_qwen.py --model $SFT_CLEAN \
    --out outputs/repair_lora_adapter --merge-out outputs/repair_lora
```

Both train for three epochs on `data/local/dmc_cells.json` with the hinge threshold tau = 1.0.

**Free generation.**

```bash
for s in 0 1 2 3; do
  python scripts/eval/eval_generation.py --model $CKPT --split DEV_FACT --cells all \
      --gpu $s --shard $s/4 --out outputs/dev/gen_${TAG}_s$s.json &
done; wait
```

Audio-Following is the mean of `ij_follow` and `ji_follow` over the conflict cells of the Audio families, and
Matched-Cell Accuracy is the mean of `ii_follow` and `jj_follow`. Unparseable outputs (`null`) count as failures.

**Analysis.**

```bash
python scripts/analysis/analyze_results.py --data outputs/dev --prefix fac --gprefix gen \
    --sft sft_clean --full repair_full
```

It reports the Shortcut Index, the main effects and Audio-Following with 95% family-cluster bootstrap CIs over
10,000 resamples, paired between checkpoints.

## Acknowledgements

This code builds on [HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2) and Qwen2.5-Omni, and uses MUSIC-AVQA
and AVQA through OmniInstruct.
