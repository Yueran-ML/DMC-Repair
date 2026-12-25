<h1 align="center">DMC-Repair</h1>

<p align="center">
  <strong>Seeing What Should Be Heard:<br>
  Diagnosing and Repairing Cross-Modal Shortcuts in Omni-Modal LLMs</strong>
</p>

<p align="center">
  Yueran Ma<sup>1</sup> &nbsp; · &nbsp; Ronghao Lin<sup>2</sup><br>
  <sup>1</sup>The University of Queensland &nbsp; · &nbsp; <sup>2</sup>Shenzhen University
</p>

<p align="center">
  <strong>ICLR 2027</strong> &nbsp; | &nbsp;
  <a href="https://arxiv.org/abs/2609.36798">arXiv</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/pdf/2609.36798">Paper PDF</a> &nbsp; · &nbsp;
  <a href="#main-results">Results</a> &nbsp; · &nbsp;
  <a href="#reproduce-the-main-result-on-cpu">CPU quickstart</a> &nbsp; · &nbsp;
  <a href="#train-and-evaluate">Training</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

**You see a cello but hear a trumpet. Is there a cello sound?** The starting model answers *yes* and describes the cello's tone. After DMC-Repair, the same model answers *no* and identifies the trumpet.

![Two original clips yield four image and audio combinations. After training on all four, the model follows the trumpet audio despite the visible cello.](assets/fig_teaser.png)

When the picture and soundtrack agree, even a model that ignores the audio can answer correctly. We call this a **cross-modal shortcut**. Our **Factorized Modality Diagnostic** swaps the picture and soundtrack independently to measure which input drives the answer. **DMC-Repair** turns those swaps into training examples.

## Main results

On **128 held-out audio question families** from MUSIC-AVQA, full fine-tuning reduced the image's share of the answer effect by **59.9%**. When the image and audio disagreed, the model followed the audio **13.7 percentage points** more often.

| Qwen2.5-Omni checkpoint | Audio Shortcut Index ↓ | Audio-following ↑ |
|:---|---:|---:|
| SFT clean | 0.559 | 42.8% |
| DMC-Repair · Full | 0.224 | 56.4% |
| DMC-Repair · LoRA | **0.208** | **61.3%** |

The **Shortcut Index** is the image’s share of the combined audio and image effects on the model’s preference for *yes* over *no*. **Audio-following** measures how often the generated answer agrees with the sound. We average both metrics by question family and compute changes before rounding.

<details>
<summary>Paired confidence intervals for full fine-tuning</summary>

The change in Shortcut Index was −0.335 (95% CI −0.390 to −0.279). The change in audio-following was +13.7 percentage points (95% CI +7.4 to +19.7). We resampled question families in pairs across checkpoints for 10,000 bootstrap draws.

</details>

### What changes in the answers?

![On MUSIC-AVQA the repaired model hears a bagpipe despite the pictured flutes. On AVQA it hears a dog barking and rejects a human voice as the main sound.](assets/fig_qual_main.png)

In the first example, the model changes *no* to *yes* when it recognizes the bagpipe. In the second, it changes *yes* to *no* when it hears a dog barking. The last column shows these two answers after further reinforcement learning in the paper.

## How it works

**1. Diagnose the shortcut.** Take two clips with opposite answers to the same question. Cross the two images with the two soundtracks. Moving across a row changes only the audio. Moving down a column changes only the image.

![The factorized two-by-two design measures the audio effect across columns and the image effect across rows while holding the other input fixed.](assets/fig_factorized.png)

**2. Train on the same grid.** For an audio question, the answer follows the soundtrack in each column. For a visual question, it follows the image in each row. For questions that need both, we keep the two original clips. This yields [6,176 training cells](data/dmc_cells.json) from 643 questions.

We train the model to score the correct answer above the other clip’s answer using a hinge loss. Only the answer tokens need supervision.

**3. Check what the model learned.** [Direct scoring](scripts/diagnostic/diagnose_qwen.py) measures how the answer margin changes under each swap. [Free generation](scripts/eval/eval_generation.py) tests whether the model also follows the requested input when it writes its own answer.

## Reproduce the main result on CPU

Run the analysis on the [saved predictions](reference/) with Python 3.10+ and NumPy. You can check the main result without downloading weights or media. From the repository root, run

```bash
python -m pip install numpy
python -m unittest discover -s tests -v
python scripts/analysis/analyze_results.py --data reference --prefix fac --gprefix gen \
    --sft sft_clean --full repair_full --lora repair_lora
```

Look for **59.9%** in the analysis output and **+0.137** in test G1. Each checkpoint includes 513 pairs with four answer margins each. The 255 audio pairs contribute 510 independently generated answers on conflicting inputs. The files store the decisions without the generated text or media.

<details>
<summary>How to read the four cells and compute the Shortcut Index</summary>

For a pair with answers yes (i) and no (j), the first letter selects the image and the second selects the audio. For Audio or Visual questions the training label follows the designated input. Audio-Visual training uses only the two matched cells.

| Cell | Image | Audio | Audio label | Visual label |
|---|---|---|---|---|
| ii | i | i | yes | yes |
| ij | i | j | no | yes |
| ji | j | i | yes | no |
| jj | j | j | no | no |

With `m = log p(yes) − log p(no)`, compute each pair's effects, average the signed effects **within each family**, then compute the absolute share and average over families.

```text
E_A = [(m_ii − m_ij) + (m_ji − m_jj)] / 2
E_V = [(m_ii − m_ji) + (m_ij − m_jj)] / 2
SI  = |mean(E_V)| / (|mean(E_A)| + |mean(E_V)|)
```

The diagnostic also prints a signed per-pair statistic for each shard. Use [analyze_results.py](scripts/analysis/analyze_results.py) for the paper's family-level SI. The analysis pairs checkpoints by family and draws 10,000 family bootstrap samples. Audio-Following counts unparseable answers as failures. Only tests with the required inputs run. Omitting the later RL checkpoint skips the retention tests and changes the random draws for subsequent intervals, so their endpoints can differ slightly from the full analysis.

</details>

## Train and evaluate

To generate new predictions, follow the four steps below. For the starting checkpoint, see the [SFT clean guide](docs/SFT_CLEAN.md).

### 1. Set up the model

Use a Linux CUDA environment with [HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2), PyTorch 2.5.1, Transformers 4.52.0, TRL 0.16.1 and a compatible FlashAttention 2 installation. Install the upstream dependencies first. The additional packages are in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
export HOV2=/path/to/HumanOmniV2/src/open-r1-multimodal
export HUMANOMNIV2_SRC="$HOV2/src"
export SFT_CLEAN=/path/to/qwenomni-sft-llmsplit/checkpoint-4822
```

**Which checkpoint?** The repair starts from a Qwen2.5-Omni Thinker trained on rearranged HumanOmniV2 cold-start annotations. The [public HumanOmniV2 model](https://huggingface.co/PhilipC/HumanOmniV2) is a separate baseline. See [Obtaining or training SFT clean](docs/SFT_CLEAN.md) for the preprocessing, training command and limits of reproduction. Each model directory needs its processor and tokenizer.

The upstream Qwen wrapper reads `API` and `API_KEY` on import in some versions. If these variables are missing, use `export API=unused API_KEY=unused` in the shell running the core scripts. These scripts do not send judge requests.

### 2. Prepare the data

Obtain MUSIC-AVQA through [OmniInstruct](https://huggingface.co/datasets/m-a-p/OmniInstruct) and the AVQA items of OmniInstruct_v1. Follow each dataset's terms. Match the relative paths in the JSON files to this layout.

```text
MEDIA_ROOT/
  OmniInstruct/omni_music/{image,audio}/
  AVQA_R1/{train,valid}/{images,audios}/
```

```bash
export MEDIA_ROOT=/path/to/media
python scripts/prepare_data.py --media-root "$MEDIA_ROOT"
```

This creates absolute-path copies under `data/local/`. Check the missing-file counts for the dataset you plan to run. AVQA is only needed for the zero-shot evaluation.

| Included data | Contents |
|---|---|
| [music_avqa_index.json](data/music_avqa_index.json) | 130 development and 257 confirmation families |
| [avqa_index.json](data/avqa_index.json) | 35 development and 69 confirmation families |
| [dmc_cells.json](data/dmc_cells.json) | Frozen training pool of 6,176 cells from 643 questions, 2,036 pairs and 42 answers |

Use the supplied pool to reproduce the paper. To construct another pool from your own annotation and media snapshot, run

```bash
python scripts/cells/build_dmc_cells.py \
    --train-json "$MEDIA_ROOT/OmniInstruct/omni_music/music_avqa2_omni_train.json" \
    --media-dir "$MEDIA_ROOT/OmniInstruct/omni_music" --out outputs/rebuilt_cells.json
```

The builder excludes diagnostic questions and media, then samples pairs with different answers. It skips missing media. A prior reconstruction differed from the frozen pool in 127 cells across 16 questions. The cause is unresolved. The command above keeps the frozen pool intact. Pass `--v2-json outputs/rebuilt_cells.json` to train on the new pool.

### 3. Train Full or LoRA

Both commands start from SFT clean. The paper used four 80 GB GPUs, three epochs, four gradient accumulation steps and a unit hinge threshold on the difference in mean token log-likelihood. Full freezes the two perception encoders. LoRA trains rank-16 adapters and saves both the adapter and the merged checkpoint.

```bash
torchrun --nproc_per_node 4 scripts/train/repair_qwen.py --model "$SFT_CLEAN" \
    --full-param --lr 1e-5 --merge-out outputs/repair_full
torchrun --nproc_per_node 4 scripts/train/repair_qwen.py --model "$SFT_CLEAN" \
    --out outputs/repair_lora_adapter --merge-out outputs/repair_lora
```

### 4. Run the diagnostic and free generation

The following Bash example evaluates each model sequentially, with four shards per stage. For one GPU set `N=1`. Use a fresh output directory for each split, dataset and readout.

```bash
export N=4
bash scripts/evaluate.sh "$SFT_CLEAN" sft_clean CONF_FACT outputs/conf
bash scripts/evaluate.sh outputs/repair_full repair_full CONF_FACT outputs/conf
bash scripts/evaluate.sh outputs/repair_lora repair_lora CONF_FACT outputs/conf
python scripts/analysis/analyze_results.py --data outputs/conf --prefix fac --gprefix gen \
    --sft sft_clean --full repair_full --lora repair_lora
```

For development replace `CONF_FACT` with `DEV_FACT` and use `outputs/dev`. Use the confirmation split after model selection. To run only the single-GPU diagnostic on AVQA use

```bash
python scripts/diagnostic/diagnose_qwen.py --model "$SFT_CLEAN" \
    --index data/local/avqa_index.json --split CONF_FACT --attn sdpa \
    --readout direct --gpu 0 --shard 0/1 --out outputs/avqa/fac_sft_clean_s0.json
```

[Direct scoring](scripts/diagnostic/diagnose_qwen.py) reads the yes/no margin after the answer prefix. With `--readout prod`, one reasoning prefix generated on the original matched sample is shared across the four cells. [Free generation](scripts/eval/eval_generation.py) decodes each cell independently for Audio questions. Use `--cells all` to include the original matched cells. See [the shared prompt](dmc_repair/prompts.py).

## Release scope

The submission announced a full code release. This repository currently covers the core method and the Qwen confirmation analysis in Sections 3, 4 and 5.2 of the paper.

- **Included** — diagnostic indices, training cells, Full and LoRA training, free generation, reference measurements and bootstrap analysis.
- **Outside this release** — weights, media, the original cold-start sentence assignments, subsequent RL, cross-model experiments, external benchmark scorers and additional reviewer-requested experiments.

## Citation

```bibtex
@inproceedings{ma2027seeing,
  title     = {Seeing What Should Be Heard: Diagnosing and Repairing Cross-Modal Shortcuts in Omni-Modal {LLMs}},
  author    = {Ma, Yueran and Lin, Ronghao},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.36798}
}
```

See [CITATION.cff](CITATION.cff) for citation metadata.

## Acknowledgments

We build on [HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2) and [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni). We thank the MUSIC-AVQA, AVQA and [OmniInstruct](https://huggingface.co/datasets/m-a-p/OmniInstruct) teams for their datasets.

## License

The original DMC-Repair Python and shell code in `scripts/` and `tests/`, plus
`dmc_repair/__init__.py`, is available under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE).
This source-available license excludes Anthropic and the other parties defined
in Section 2. Section 1 requires the exclusion to be retained in derivatives.

The grant excludes third-party material, prompts, data, reference results,
documentation, the paper, its figures in [assets/](assets/) and external models. See [third-party notices](THIRD_PARTY_NOTICES.md)
for the HumanOmniV2 prompt and other upstream materials.
