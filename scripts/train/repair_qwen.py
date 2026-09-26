# -*- coding: utf-8 -*-
"""DMC-Repair training of a Qwen2.5-Omni thinker model (e.g. an SFT checkpoint on the HumanOmniV2 cold-start data).

Each row of the cell file is one cell of a designated-modality counterfactual grid:
{question, modality, image, audio, correct, wrong, cell, pair_uid}. A candidate answer is scored by its
length-normalized log-likelihood after "<answer>" (mean token log-probability under teacher forcing), and
the hinge loss relu(tau - (s(correct) - s(wrong))) is minimized. --loss ce trains the cross-entropy control
-s(correct) instead, without the wrong candidate.

By default, LoRA adapters are trained on all q/k/v/o/gate/up/down projection layers and merged into the
model when --merge-out is given; --full-param instead trains all parameters except the vision and audio
encoders. Data-parallel training with torchrun.

The HumanOmniV2 code (package open_r1) must be importable: install it, or set HUMANOMNIV2_SRC to the
directory that contains open_r1 (src/open-r1-multimodal/src in the HumanOmniV2 repository).
Run from the repository root.

usage: torchrun --nproc_per_node 4 scripts/train/repair_qwen.py --model CKPT \
           --out outputs/dmc_repair_lora --merge-out outputs/dmc_repair_merged
       full fine-tuning: add --full-param --lr 1e-5
"""
import argparse
import json
import os
import random
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--v2-json", default="data/local/dmc_cells.json")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--tau", type=float, default=1.0)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--lora-r", type=int, default=16)
ap.add_argument("--seed", type=int, default=20260827)
ap.add_argument("--loss", choices=["hinge", "ce"], default="hinge",
                help="ce = cross-entropy on the correct candidate only (control; no forward pass on the wrong one)")
ap.add_argument("--full-param", action="store_true",
                help="full fine-tuning of everything except the vision and audio encoders (bf16 Adam states); default is LoRA")
ap.add_argument("--out", default="outputs/dmc_repair_lora")
ap.add_argument("--merge-out", default="")
a = ap.parse_args()

if os.environ.get("HUMANOMNIV2_SRC"):
    sys.path.insert(0, os.environ["HUMANOMNIV2_SRC"])

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from open_r1.vlm_modules.qwenomni_module import QwenOmniModule  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402
from transformers import (Qwen2_5OmniProcessor,  # noqa: E402
                          Qwen2_5OmniThinkerForConditionalGeneration)
from peft import LoraConfig, get_peft_model  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dmc_repair.prompts import SYSTEM_PROMPT  # noqa: E402

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    dist.init_process_group("nccl")
DEVICE = torch.device("cuda:%d" % LOCAL)
torch.cuda.set_device(DEVICE)


def log(msg):
    if RANK == 0:
        print(msg, flush=True)


proc = Qwen2_5OmniProcessor.from_pretrained(a.model)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    a.model, torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2").to(DEVICE)
model.config.use_cache = False
if a.full_param:
    # full fine-tuning: freeze only the perception encoders (names containing "visual" or "audio_tower",
    # the same rule as freeze_vision_modules in HumanOmniV2) and train all other parameters
    n_frozen = n_train = 0
    for n, p in model.named_parameters():
        if ("visual" in n) or ("audio_tower" in n):
            p.requires_grad = False
            n_frozen += p.numel()
        else:
            p.requires_grad = True
            n_train += p.numel()
    if RANK == 0:
        print("full-parameter mode: trainable %.2fB, frozen (encoders) %.2fB"
              % (n_train / 1e9, n_frozen / 1e9), flush=True)
    assert 5e9 < n_train < 9e9, "unexpected number of trainable parameters: %d" % n_train
else:
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      bias="none")
    model = get_peft_model(model, lcfg)
    if RANK == 0:
        model.print_trainable_parameters()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert "lora" in n, "non-LoRA parameter is trainable: %s" % n
# two forward passes with gradients per step (correct and wrong candidate): gradient checkpointing is
# required to keep both activation graphs within 80 GB
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
ddp = torch.nn.parallel.DistributedDataParallel(
    model, device_ids=[LOCAL], find_unused_parameters=False,
    gradient_as_bucket_view=True) if WORLD > 1 else model

VM = QwenOmniModule()
INTRO = "Here is the image, with the coresponding audio.\n"
TAIL = "<answer>"

rows = json.load(open(a.v2_json, encoding="utf-8"))
GLOBAL_ANSWERS = sorted({r["correct"] for r in rows} | {r["wrong"] for r in rows})
OPTS_TXT = ", ".join(GLOBAL_ANSWERS)
log("training cells %d, loss=%s, answer vocabulary %d: %s" % (len(rows), a.loss, len(GLOBAL_ANSWERS), OPTS_TXT[:120]))


def unwrap(pt):
    while isinstance(pt, (list, tuple)):
        pt = pt[0]
    return pt


def seq_score(image, audio, tp, cand, grad):
    """Length-normalized score of a candidate: mean token log-probability under teacher forcing."""
    msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
           {"role": "user", "content": [{"type": "image", "image": image},
                                        {"type": "audio", "audio": audio},
                                        {"type": "text", "text": INTRO + tp}]}]
    pt = unwrap(VM.prepare_prompt(proc, [{"prompt": msg}]))
    au, im, vi = process_mm_info(msg, use_audio_in_video=False)
    # Locate the candidate span by the longest common prefix: appending the candidate can re-tokenize the
    # last tokens of the prompt at the BPE boundary (e.g. ">piano" merges), so the span starts where the
    # token sequences with and without the candidate diverge.
    base_ids = proc.tokenizer(pt + TAIL, add_special_tokens=False)["input_ids"]
    full_ids = proc.tokenizer(pt + TAIL + cand, add_special_tokens=False)["input_ids"]
    nb = len(base_ids)
    k = 0
    for x, y in zip(base_ids, full_ids):
        if x != y:
            break
        k += 1
    assert nb - 3 <= k <= nb and len(full_ids) > k, \
        "candidate span not found (k=%d, nb=%d): %r" % (k, nb, cand)
    cand_ids = full_ids[k:]
    enc = VM.prepare_model_inputs(proc, [pt + TAIL + cand], im, au, vi,
                                  use_audio_in_video=False)
    kw = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in enc.items()}
    kw["use_cache"] = False
    ids = kw["input_ids"][0]
    Lc = len(cand_ids)
    assert ids[-Lc:].tolist() == cand_ids, "candidate tokens are misaligned: %r" % cand
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = ddp(**kw) if grad else model(**kw)
        logits = out.logits[0]
        lp = torch.log_softmax(logits[-Lc - 1:-1].float(), dim=-1)
        tok_lp = lp[torch.arange(Lc), torch.tensor(cand_ids, device=DEVICE)]
        return tok_lp.mean()


assert not (a.full_param and a.lr > 5e-5), "learning rate %g is too high for full fine-tuning (use about 1e-5)" % a.lr
params = [p for p in model.parameters() if p.requires_grad]
# foreach=False for full fine-tuning: the foreach step allocates temporary buffers of the size of the
# parameters (a peak of about 15 GB)
opt = torch.optim.AdamW(params, lr=a.lr, foreach=not a.full_param)
step = 0
ema_loss, ema_sat = None, None
for ep in range(a.epochs):
    order = list(range(len(rows)))
    random.Random(a.seed + ep).shuffle(order)
    mine = order[RANK::WORLD]
    for i in mine:
        r = rows[i]
        tp = r["question"] + "\nPossible answers: " + OPTS_TXT
        s_pos = seq_score(r["image"], r["audio"], tp, r["correct"], grad=True)
        if a.loss == "ce":
            loss = -s_pos
        else:
            s_neg = seq_score(r["image"], r["audio"], tp, r["wrong"], grad=True)
            loss = torch.relu(a.tau - (s_pos - s_neg))
        (loss / a.grad_accum).backward()
        step += 1
        if step % a.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        li = float(loss.item())
        sat = float(li == 0.0)
        ema_loss = li if ema_loss is None else 0.98 * ema_loss + 0.02 * li
        ema_sat = sat if ema_sat is None else 0.98 * ema_sat + 0.02 * sat
        if step % 50 == 0:
            log("ep%d step%d (rank 0) loss(ema)=%.3f margin met(ema)=%.2f"
                % (ep, step, ema_loss, ema_sat))
        torch.cuda.empty_cache()
    if WORLD > 1:
        dist.barrier()

if RANK == 0:
    if a.full_param:
        dst = a.merge_out or a.out
        model.save_pretrained(dst, safe_serialization=True)
        proc.save_pretrained(dst)
        assert os.path.isfile(os.path.join(dst, "preprocessor_config.json"))
        log("merged -> %s (full-parameter model saved directly, with processor config)" % dst)
    else:
        os.makedirs(a.out, exist_ok=True)
        model.save_pretrained(a.out)
        log("LoRA -> %s" % a.out)
        if a.merge_out:
            merged = model.merge_and_unload()
            merged.save_pretrained(a.merge_out, safe_serialization=True)
            proc.save_pretrained(a.merge_out)
            assert os.path.isfile(os.path.join(a.merge_out, "preprocessor_config.json"))
            log("merged -> %s (with processor config)" % a.merge_out)
if WORLD > 1:
    dist.barrier()
    dist.destroy_process_group()
