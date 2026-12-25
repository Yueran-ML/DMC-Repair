# Obtaining or training SFT clean

DMC-Repair starts from **SFT clean**, the authors' cold-start checkpoint `qwenomni-sft-llmsplit/checkpoint-4822`. If you have this directory, set `SFT_CLEAN` to it and [continue with media preparation](../README.md#2-prepare-the-data).

## What comes from HumanOmniV2

Use [HumanMLLM/HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2) for the [cold-start annotations and sampling configuration](https://github.com/HumanMLLM/HumanOmniV2/blob/main/src/open-r1-multimodal/data_config/stage1.yaml), [training code](https://github.com/HumanMLLM/HumanOmniV2/blob/main/src/open-r1-multimodal/src/open_r1/sft.py) and [launch template](https://github.com/HumanMLLM/HumanOmniV2/blob/main/src/open-r1-multimodal/run_scripts/run_sft_qwenomni.sh). The upstream public model [PhilipC/HumanOmniV2](https://huggingface.co/PhilipC/HumanOmniV2) is evaluated separately in the paper. Running the default upstream launcher uses the original context and eight processes.

The authors retrained a [Qwen2.5-Omni-7B Thinker](https://huggingface.co/Tevatron/Qwen2.5-Omni-7B-Thinker) on the same sources after separating the audio and visual descriptions. We have no verified public download for the exact SFT clean weights or original sentence assignments. The steps below describe a reconstruction. A new split, row order or training run can change the checkpoint. Record those choices if comparing runs.

## 1. Prepare the inputs

Set the following absolute paths from the DMC-Repair repository root.

```bash
export HOV2=/path/to/HumanOmniV2/src/open-r1-multimodal
export THINKER=/path/to/Qwen2.5-Omni-7B-Thinker
export INTENT_VIDEOS=/path/to/IntentTrain/videos
export VIDEO_R1_PARENT=/path/containing/Video-R1-data
export ASSIGNMENTS=/path/to/sentence-assignments
export SFT_DATA="$PWD/outputs/sft_data"
export SFT_RUN="$PWD/outputs/qwenomni-sft-llmsplit"
```

Use the upstream training environment including DeepSpeed. Download the media from [IntentTrain](https://huggingface.co/datasets/PhilipC/IntentTrain) and [Video-R1](https://github.com/tulerfeng/Video-R1). Under `INTENT_VIDEOS`, the paths include `MER24/` and `social_iq/`. The Video-R1 annotations already include `Video-R1-data/`. Keep “Qwen” and “Omni” in the Thinker directory name for upstream model dispatch.

The model must load with both `Qwen2_5OmniThinkerForConditionalGeneration` and `Qwen2_5OmniProcessor`. If tokenizer or processor files are absent, supply the matching files from [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B). Preserve the Thinker model config, weights and weight index.

## 2. Separate the two descriptions

For each file below, read every row in the original file order and take the text inside the first `<context>...</context>` in `solution`. Collapse whitespace to single spaces. The paper used Qwen3.7-Plus to assign source sentences. The [prompt](split_prompt.txt) uses `%s` for this normalized context.

Store responses under `ASSIGNMENTS` as three UTF-8 JSON arrays with the same filenames and row order as the original annotations. Each element is a parsed object with two string lists, or null for a failed assignment. For example, given “A bell rings. The door opens.” a valid assignment is

```json
{"audio": ["A bell rings."], "visual": ["The door opens."]}
```

| Source in data_config | Source rows | Upstream tail sampling | Used |
|---|---:|---:|---:|
| emer_rewrite.json | 150 | 50% | 75 |
| social_iq_v2_rewrite.json | 2,737 | 50% | 1,369 |
| Video-R1_rewrite.json | 27,330 | 30% | 8,199 |
| Total | 30,217 | | 9,643 |

[prepare_sft.py](../scripts/sft/prepare_sft.py) works offline. It checks that each sentence is copied verbatim after normalization and that the union of its first matching character spans covers at least 85% of the context. A failed assignment uses the word-boundary fallback from the training pipeline. Inspect the printed counts. A run with only fallback assignments is a different data preparation. The converter preserves text outside the context and uses `<not_available>` for an empty description.

```bash
python scripts/sft/prepare_sft.py --data-config "$HOV2/data_config" \
    --assignments "$ASSIGNMENTS" --intent-videos "$INTENT_VIDEOS" \
    --video-r1-parent "$VIDEO_R1_PARENT" --out "$SFT_DATA"
```

The generated `stage1_llmsplit.yaml` points to the full converted files. The upstream loader applies tail sampling once. The release does not call a language model or supply its predictions.

## 3. Train from the Thinker

From the same shell, with four GPUs and a fresh output directory, run

```bash
(
  cd "$HOV2" || exit 1
  export PYTHONPATH="$HOV2/src:$HOV2:${PYTHONPATH:-}"
  torchrun --standalone --nproc_per_node 4 src/open_r1/sft.py \
      --deepspeed run_scripts/zero2.json --output_dir "$SFT_RUN" \
      --model_name_or_path "$THINKER" --dataset_name "$SFT_DATA/stage1_llmsplit.yaml" \
      --freeze_vision_modules true --use_audio_in_video true \
      --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
      --learning_rate 2e-5 --num_train_epochs 2 --data_seed 42 \
      --bf16 --torch_dtype bfloat16 --gradient_checkpointing true \
      --attn_implementation flash_attention_2 --report_to none \
      --logging_steps 1 --run_name qwenomni-sft-llmsplit \
      --save_steps 500 --save_total_limit 1 --save_only_model false
)
```

Confirm that the loader reports 75, 1,369 and 8,199 examples. With one sample per GPU per step, two epochs give `2 × ceil(9643 / 4) = 4822` optimizer steps. Verify completion in the training log and trainer state. Set `SFT_CLEAN` to the final step directory or the final exported model at `SFT_RUN`. If the step directory lacks processor files, use the matching tokenizer and processor from the training run. A checkpoint number alone does not establish model identity.
