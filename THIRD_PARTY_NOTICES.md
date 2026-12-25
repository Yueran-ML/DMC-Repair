# Third-party notices

## HumanOmniV2 system prompt

[`dmc_repair/prompts.py`](dmc_repair/prompts.py) contains the unchanged
`SYSTEM_PROMPT` from [HumanOmniV2's grpo_qwenomni.py](https://github.com/HumanMLLM/HumanOmniV2/blob/main/src/open-r1-multimodal/src/open_r1/grpo_qwenomni.py).
We extracted the string into a separate module. The upstream file carries
the following notice.

> Copyright 2025 The HuggingFace Team. All rights reserved.

The prompt remains under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt).
The DMC-Repair license does not apply to this module.

## Data, models and dependencies

The indices and training cells in [data/](data/) use MUSIC-AVQA and AVQA
material from OmniInstruct. The files in [reference/](reference/) contain
measurements from the confirmation split. Neither directory is licensed
under MITNC-1.0. Follow the original providers' terms for dataset content.

HumanOmniV2, Qwen2.5-Omni, external model weights and other dependencies
retain their own terms. The DMC-Repair license grants no rights to these
materials.
