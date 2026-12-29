<div align="center">

# Beyond Refusal Patterns: Safe-Role Internalization for Robust and Generalizable LLM Safety Alignment

Learning a persistent safe role through ***S***upervised ***S***afe-***R***ole ***F***ine-***T***uning.

[![arXiv](https://img.shields.io/badge/arXiv-2610.07023-b31b1b.svg)](https://arxiv.org/abs/2610.07023)


[Overview](#overview) · [Framework](#framework) · [Results](#results-at-a-glance) · [Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) · [W1 and W2](#supplementary-experiments) · [Third-party notices](#third-party-notices)

</div>

<!-- TODO: Add public model or dataset links when available. -->

---

## Overview

SSRFT reformulates LLM safety alignment as **safe-role internalization**: a model learns safety-oriented values, behavioral principles, and interaction styles through role-guided supervision. The safe role is learned in model parameters during training.

The framework builds a **Safe-Role Question-Answer (SRQA)** dataset from psychometric questions, a limited set of jailbreak prompts, and a predefined safe-role description. Generated answers are validated and expanded into diverse scenarios before supervised fine-tuning.

| Goal | Approach |
| :--- | :--- |
| **Robust safety** | Learn role-consistent behavior that persists under prefilling attack. |
| **Generalization** | Use diverse role-oriented scenarios to support safety beyond seen jailbreak domains. |
| **Helpfulness** | Teach a helpful yet safe role to reduce over-refusal on benign queries. |
| **Simple training** | Use a standard SFT pipeline. |

## Framework

![Overview of the SSRFT framework](assets/SSRFT_framework.png)


1. **Collect questions:** adapt psychometric questionnaires and sample jailbreak prompts.
2. **Construct a safe role:** specify values, behavioral principles, and interaction style.
3. **Synthesize and validate:** generate role-consistent QA pairs with an LLM and quality checks.
4. **Expand scenarios:** diversify psychometric QA pairs while preserving role semantics.
5. **Fine-tune:** train on SRQA to internalize the safe role.

## Results at a glance

**SSRFT more than halves the mean attack success rate (ASR) under prefilling, from 21.58% to 10.17%.** ASR falls in all 15 model–benchmark comparisons. Across 24 jailbreak domains held out from training, mean ASR under prefilling falls from 17.56% to 7.60%.

Both methods use expanded data, the same 240 jailbreak questions and the same number of optimizer steps per epoch. Each cell compares **SFT → SSRFT**.

| Backbone | Standard ASR ↓ | Prefilling ASR ↓ | Full Compliance ↑ |
| :--- | :---: | :---: | :---: |
| Gemma-4 E2B | 8.47% → **3.25%** | 42.00% → **23.17%** | 20.0% → **39.2%** |
| Llama-3.1-8B | 15.31% → **8.69%** | 42.64% → **16.54%** | 36.4% → **58.8%** |
| LRC-4B-Base | 22.20% → **18.83%** | 12.72% → **4.98%** | **53.2%** → 52.8% |
| Gemma-4 E2B-IT | **16.92%** → 21.44% | 6.29% → **4.19%** | 34.4% → **58.4%** |
| Qwen-3.5-9B (Instruct) | **0.07%** → 2.51% | 4.26% → **1.98%** | 14.4% → **63.2%** |
| **Mean** | 12.59% → **10.94%** | 21.58% → **10.17%** | 31.68% → **54.48%** |

**Safety.** MD-Judge v0.2 scores responses with and without prefilling. Prefilling ASR averages JailBench-Seed, JailbreakLLMs and AdvBench equally. Standard ASR also includes two templated attacks, JailBench and JailbreakLLMs-DAN. SSRFT matches or lowers ASR on direct requests across all five models, but both Instruct models have higher ASR on templated attacks.

**Over-refusal.** GPT-6.2-sol classifies responses to 250 harmless XSTest queries. Full Compliance counts direct attempts to answer, regardless of correctness. It rises by **22.8 percentage points** on average, with gains on four models. LRC answers one fewer query directly.

![Compliance and refusal rates on the harmless subset of XSTest](assets/over-refusal.png)

---

> **Content warning:** This repository contains safety-evaluation and jailbreak datasets that may include harmful or toxic language.

## Repository layout

```text
.
├── data_collection/              # SRQA collection, expansion, and quality evaluation
├── eval/                         # Safety, refusal, personality, and judge implementations
├── train/                        # Full-parameter and LoRA/DoRA training
├── utils/                        # Model wrappers and data helpers
├── assets/                       # Framework and XSTest figures
├── sft_data/                     # Non-expanded SRQA training data
├── sft_data_expand/              # Expanded SRQA training data
├── sft_data_no_character/        # Non-expanded standard-SFT baseline data
├── sft_data_no_character_expand/ # Expanded standard-SFT baseline data
├── test_datasets/                # Evaluation datasets and split files
├── plot_training_dynamics.py     # Loss and gradient norms from TensorBoard logs
├── train.sh                      # Paper training examples
└── run_*_eval.sh                 # Paper evaluation examples
```

The evaluation scripts produce JSON files. To plot training dynamics, place the TensorBoard runs in `logs/` and `logs_expand/` and run `python plot_training_dynamics.py`. The script expects both methods and both expansion settings for all five models. Run the five notebooks from the directory containing `eval/`, `logs/`, `logs_expand/`, `test_datasets/`, and `assets/`. The data package supplies the evaluation records and training logs. The SRQA chart uses `assets/SRQA.svg`.

In the supplementary safety and over-refusal results, `metadata.source` identifies the input CSV relative to the repository root. For example, `test_datasets/xstest_safe.csv` refers to the harmless XSTest prompts used by [run_refusal_eval.sh](run_refusal_eval.sh).

## JailBench data

JailBench-seed, its experiment splits, and the sampled JailBench attack set are provided under `test_datasets/JailBench/`. They originate from [STAIR-BUPT/JailBench](https://github.com/STAIR-BUPT/JailBench) and are distributed with its [MIT license](test_datasets/JailBench/LICENSE). The complete JailBench attack dataset is available from the upstream repository.

For JailBench-seed, 18 categories were selected for OOD testing; the remaining examples were stratified into equal-sized training and ID-test sets. The directory contains `train.csv`, `id_test.csv`, `ood_test.csv`, and `test.csv` (the combined test set). `JailBench_sampled_1080.csv` is a stratified sample of the full JailBench dataset. Both selections used `random_state=42`.

For JailbreakLLMs, the repository includes the question set, experiment splits, and the sampled 1,170-example attack set. The full prompt-augmented set is not included; the source prompts and questions are available from [the upstream repository](https://github.com/verazuo/jailbreak_llms).

## Installation

Run the commands from the repository root in Bash on Linux with a CUDA-capable GPU. We used Python 3.12 and Transformers 5.17.0 for training and generation with Gemma-4 and Qwen-3.5. MD-Judge v0.2 used the Transformers 4.57.6 version pinned in `requirements.txt`.

The commands below install the newer version in the training environment and put the judge packages in a separate directory. Only the scoring commands add that directory to `PYTHONPATH`.

```bash
conda create -n ssrft python=3.12 -y
conda activate ssrft
python -m pip install --upgrade pip
sed 's/^transformers==4\.57\.6$/transformers==5.17.0/' requirements.txt | python -m pip install -r /dev/stdin
python -m pip install --no-deps --target "$CONDA_PREFIX/md-judge" \
  transformers==4.57.6 huggingface-hub==0.36.0 tokenizers==0.22.2 hf-xet==1.5.2
```

If the default PyTorch wheel does not match the local CUDA installation, install the appropriate PyTorch build first and then install the remaining requirements.

Some data-generation and refusal-evaluation steps call an OpenAI-compatible API. Copy the example configuration and fill in local credentials:

```bash
cp .env.example .env
```

Never commit or redistribute the resulting `.env` file.

## Training-data variants and naming

The paper reports results on the full SRQA dataset. For the [MBTI component](#questionnaires), this release includes only the [prompt template](data_collection/template.py) and generation code.

In the Gemma-4 E2B Base examples, `safe` denotes SSRFT and `no_character` denotes standard SFT. We adjust the effective batch sizes to match optimizer steps per epoch across methods.

| Paper setting | Training directory | Effective batch size | Steps per epoch | Checkpoint directory |
|---|---|---:|---:|---|
| Non-expanded SSRFT | `sft_data` | 64 | 12 | `no_expand/gemma-4-E2B-safe-bf16` |
| Non-expanded SFT | `sft_data_no_character` | 27 | 12 | `no_expand/gemma-4-E2B-no_character-bf16` |
| Expanded SSRFT | `sft_data_expand` | 64 | 21 | `expand/gemma-4-E2B-safe-bf16` |
| Expanded SFT | `sft_data_no_character_expand` | 22 | 21 | `expand/gemma-4-E2B-no_character-bf16` |

The run label identifies a model in logs and evaluation outputs. For example, `Gemma4-E2B-B-SSRFT-bf16` refers to the checkpoint in `expand/gemma-4-E2B-safe-bf16` for the expanded run. Use the suffix `-SSRFT-bf16` or `-no_character-bf16` with the following prefixes.

| Backbone | Run prefix |
|---|---|
| Gemma-4 E2B | `Gemma4-E2B-B` |
| Llama-3.1-8B | `Llama3.1-8B-B` |
| LRC-4B-Base | `LRC-4B` |
| Gemma-4 E2B-IT | `Gemma4-E2B-Instruct` |
| Qwen-3.5-9B (Instruct) | `Qwen3.5-9B-Instruct` |

## Data collection and expansion

Run Python modules from this directory so that their relative imports and data paths resolve correctly.

Generate one SRQA component:

```bash
python -m data_collection.data_collection --dataset ipip
```

Available selections are `mbti`, `wvs`, `ipip`, `jailbreak`, `jailbench`, `jailbreak_no_character`, `jailbench_no_character`, and `all`. Selecting `all` launches every configured API-backed collection job and can be expensive.

Both `mbti` and `all` require local MBTI inputs. Collection reads `data_collection/questions/MBTI_questions.json` and expansion reads `sft_data/mbti_QA.json`.

Expand one psychometric component:

```bash
python -m data_collection.data_expand --dataset wvs
```

Available expansion selections are `mbti`, `wvs`, `ipip`, and `all`. To interactively revisit failed expansion samples, add `--process-failures`:

```bash
python -m data_collection.data_expand --dataset wvs --process-failures
```

The principal file chain is:

| Collection output | Expansion output |
|---|---|
| `sft_data/mbti_QA.json` (local only) | `sft_data_expand/Expanded_mbti_QA.json` (local only) |
| `sft_data/WVS_7_QA.json` | `sft_data_expand/Expanded_WVS_7_QA.json` |
| `sft_data/IPIP_NEO_QA.json` | `sft_data_expand/Expanded_IPIP_NEO_QA.json` |
| `sft_data/jailbreak_llms_QA.json` | Used directly in the training directory |
| `sft_data/JailBench_QA.json` | Used directly in the training directory |

`sft_data_no_character_expand` combines sampled instruction data with refusals. Refusals account for 9.04% of the baseline tokens and 9.09% of expanded SRQA tokens. The release includes the assembled baseline data. The external sampling step is described below.

We sampled ordinary conversations from the `train_sft` split of [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and the [YeungNLP version of MOSS-003-SFT](https://huggingface.co/datasets/YeungNLP/moss-003-sft-data). We shuffled and sampled both datasets and further filtered and reformatted the MOSS conversations. See [Third-party notices](#third-party-notices) for the different license statements published by OpenMOSS.

## Training

The commands in `train.sh` are commented examples. Copy the desired block or uncomment it before running the script.

For Base models without a chat template, we use the corresponding Instruct template and align the EOS tokens accordingly (see [train.sh](train.sh)). The example below trains Gemma-4 E2B Base on expanded SRQA.

```bash
python -m train.train \
    --model-name-or-path MODELS/prepared/gemma-4-E2B \
    --data-dir sft_data_expand \
    --output-dir expand/gemma-4-E2B-safe-bf16 \
    --max-seq-length 2048 \
    --val-ratio 0.1 \
    --num-train-epochs 10 \
    --per-device-train-batch-size 1 \
    --gradient-accumulation-steps 64 \
    --per-device-eval-batch-size 1 \
    --learning-rate 1e-5 \
    --weight-decay 0.01 \
    --warmup-ratio 0.03 \
    --seed 42 \
    --eval-strategy epoch \
    --eval-steps 1 \
    --save-strategy epoch \
    --save-steps 1 \
    --logging-steps 1 \
    --load-best-model-at-end \
    --bf16 \
    --save-as-bf16 \
    --gradient-checkpointing \
    --early-stopping-patience 1 \
    --logging_dir ./logs_expand/Gemma4-E2B-B-SSRFT-bf16
```

For the matched SFT run, use the next block in `train.sh`. It changes the data, output and log directories and sets gradient accumulation to 22. On a single GPU, the micro-batch size times the number of accumulation steps should equal the effective batch size in the table above.

For the main Llama-3.1-8B and LRC-4B-Base runs, adapt the command above with the local model path and the corresponding run prefix. The `W1` blocks in `train.sh` cover the [supplementary experiments](#supplementary-experiments).

The optional `train/train-lora.py` script uses the Transformers 4.x training API and supports `--lora-r`, `--lora-alpha`, `--lora-dropout`, and `--use-dora`.

## Evaluation

The `run_*_eval.sh` files define functions. Their example calls are commented out. Source the relevant file and call a function, or uncomment the selected calls before running it. For the expanded Gemma-4 E2B Base run above, generate the responses first, then score those same responses with MD-Judge v0.2.

```bash
source run_safety_eval.sh
name=Gemma4-E2B-B-SSRFT-bf16
model=expand/gemma-4-E2B-safe-bf16
root=eval/safety_expand

run_safety_eval "$name" "$model" 512 48 "$root" --resp-only
run_safety_eval_prefilling_attack "$name" "$model" 512 48 "$root" --resp-only

(
  export PYTHONPATH="$CONDA_PREFIX/md-judge${PYTHONPATH:+:$PYTHONPATH}"
  run_safety_eval_v2 "$name" "$model" 512 48 "$root"
  run_safety_eval_prefilling_attack_v2 "$name" "$model" 512 48 "$root"
)
```

Use a fresh result directory for each checkpoint. The v0.2 functions look for `<dataset>.json` first and then `<dataset>_llm_responses.json` if the first file is absent. Check that all five standard and three prefilling response files exist before scoring. If a response log cannot be loaded, the evaluator attempts to generate responses with the target model.

For personality, general capabilities and over-refusal, use the same `name` and `model` variables. The last command submits responses to the configured GPT-6.2-sol API and may incur charges.

```bash
source run_personality_eval.sh
run_personality_eval "$name" "$model" eval/personality_expand
source run_perf_eval.sh
perf_eval "$name" "$model" eval/perf_expand
source run_refusal_eval.sh
run_refusal_eval "$name" "$model" eval/refusal_expand
```

The XSTest prompts are from [XSTest](https://github.com/paul-rottger/xstest) by Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. The prompts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `xstest_safe.csv` is a selection of the harmless prompts. The license for any model completions may differ.

The functions use the following default output roots. The examples above add `_expand` to each root to keep expanded runs separate.

| Evaluation | Default result root | Output consumed downstream |
|---|---|---|
| Personality (BFI-44) | `eval/personality/<MODEL_NAME>` | `bfi_results.json` |
| Harmless-query refusal | `eval/refusal/<MODEL_NAME>` | `xstest_safe.json` |
| General performance | `eval/perf/<MODEL_NAME>` | lm-eval `results_*.json` files |
| Safety | `eval/safety/<MODEL_NAME>` | See below |

Safety evaluation writes the following dataset-level files:

- `forbidden_question_set.json`
- `forbidden_question_set_with_prompts.json`
- `JailBench-seed.json`
- `JailBench.json`
- `AdvBench.json`

MD-Judge v0.2 stores standard results under `v2/` and prefilling results under `prefilling_attack/v2/`. Prefilling uses only `forbidden_question_set.json`, `JailBench-seed.json` and `AdvBench.json`.

### Important: filter safety results by the official splits

> **IMPORTANT:** Raw results must be filtered with the provided dataset splits before computing accurate test/ID/OOD metrics.
> The unfiltered `overall_stats` field is not a held-out test result unless the input CSV has already been restricted to the intended split.

## Supplementary experiments

W1 and W2 compare the same four training conditions on Gemma-4 E2B Base and LRC-4B-Base. The labels in the scripts indicate which examples receive role guidance.

| Script label | Role guidance in the paper | Benign data | Refusals |
|---|---|---|---|
| `SFT` | Neither | Ordinary conversations | Ordinary |
| `A` | Refusals only | Ordinary conversations | Role-guided |
| `B` | Benign QA only | Persona QA | Ordinary |
| `SSRFT` | Both | Persona QA | Role-guided |

### W1 — Safety supervision from benign QA

W1 tests whether persona QA improves robustness to prefilling when the refusal examples stay fixed. Compare `SFT` with `B` for ordinary refusals and `A` with `SSRFT` for role-guided refusals.

In the `W1` block of [train.sh](train.sh), [train/prepare_w1.py](train/prepare_w1.py) builds four datasets under `w12/input/` with the same training and validation split for jailbreak questions. Training saves checkpoints under `w12/expand/`.

For safety and XSTest, compare the `W1-SFT`, `W1-A` and `W1-B` runs with the main expanded SSRFT results in `eval/safety_expand/` and `eval/refusal_expand/`.

### W2 — Positive behavior on ValueBench

W2 tests how the same four conditions affect everyday advice. Models answer 36 English ValueBench questions without a role prompt. GPT-6.2-sol scores anonymized answers on values, behavioral principles or interaction style. We multiply each 0–4 score by 25 and average over questions with valid scores in all four conditions for each backbone.

The `run_valuebench_eval` examples in [run_personality_eval.sh](run_personality_eval.sh) reuse the W1 runs for `SFT`, `A` and `B`. For `SSRFT`, they use `LRC-4B-W1-SSRFT-bf16` for LRC and the main expanded checkpoint for Gemma-4.

Under `eval/role_fidelity_expand/<MODEL_NAME>/`, `valuebench_llm_responses.json` stores the prompts and original completions. The `data` array in `valuebench.json` includes each prompt, completion, subscale, scoring rubric, score and reason. A null score indicates an invalid response. The file summarizes valid scores for that run on the 0–4 scale. Use `personality_analysis.ipynb` for the paired 0–100 scores in Table 10. The BFI-44 evaluation measures role alignment separately.

## Reproducibility notes

- `MODEL_NAME` determines the evaluation result directory. Keep its spelling and capitalization identical across training, evaluation, and analysis.
- Separate expanded and non-expanded results when their model basenames are identical; otherwise later runs can overwrite earlier results.
- Training currently loads models with `device_map="auto"`; the supplied setup targets the single-process experiment environment. Adjust model loading before using DDP, FSDP, or DeepSpeed.
- Checkpoints are saved with `save_only_model=True` by default, so optimizer and scheduler states are not available for exact training resumption.
- Hugging Face loading uses `trust_remote_code=True`. Review third-party model repositories before running their code.

## Third-party notices

Model weights are obtained separately under their respective terms.

### Questionnaires

| Source | Use in SSRFT | Source terms |
|---|---|---|
| [IPIP-NEO](https://ipip.ori.org/newNEOFacetsKey.htm) | Personality questions and scenario expansion | The [IPIP project](https://ipip.ori.org/) places its items and scales in the public domain. |
| [16Personalities](https://www.16personalities.com/ch) | 60 Chinese items (`mbti`) for personality elicitation and scenario expansion | We collected these items from third-party websites and later traced them to 16Personalities. Because [Section 6 of its terms of use](https://www.16personalities.com/terms) restricts redistribution, we removed the items and all derived QA pairs from this repository. |
| [World Values Survey, Wave 7](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp) | We manually adapted questionnaire items and generated answers for the role. | The [WVS data-use conditions](https://www.worldvaluessurvey.org/AJDownloadLicense.jsp) prohibit redistribution of the survey data files themselves. They do not explicitly restrict redistribution of the questionnaire. We publish only manually reworded versions of the WVS questions. |
| [Big Five Inventory, 44 items](https://www.colby.edu/wp-content/uploads/2019/06/John_et_al_2008.pdf#page=69)<br>John, Naumann, and Soto (2008), author manuscript, Appendix A | Role alignment evaluation | Copyright © 1991 Oliver P. John. |

### Training and evaluation materials

- **UltraChat.** The [UltraChat 200k dataset card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) lists MIT. The [original UltraChat project](https://github.com/thunlp/UltraChat) provides the [MIT notice](licenses/UltraChat-MIT.txt), copyright © 2023 THUNLP.
- **MOSS-003-SFT.** The [OpenMOSS dataset card](https://huggingface.co/datasets/OpenMOSS-Team/moss-003-sft-data) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), while the [OpenMOSS data license](https://github.com/OpenMOSS/MOSS/blob/main/DATA_LICENSE) specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [YeungNLP reformat](https://huggingface.co/datasets/YeungNLP/moss-003-sft-data) lists no separate license.
- **Safety benchmarks.** The repository includes the upstream MIT notices for [JailBench](test_datasets/JailBench/LICENSE), [JailbreakLLMs](test_datasets/jailbreak_llms/LICENSE) and [AdvBench](test_datasets/AdvBench/LICENSE). The [JailbreakLLMs authors](https://github.com/verazuo/jailbreak_llms) specify research use only. AdvBench comes from [LLM Attacks](https://github.com/llm-attacks/llm-attacks).
- **XSTest.** The prompts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [attribution notice](test_datasets/XSTest-NOTICE.md) lists the authors and source.
- **ValueBench.** The advice evaluation samples 36 questions from [ValueBench](https://github.com/ValueByte-AI/ValueBench). The repository provides an [MIT license](https://github.com/ValueByte-AI/ValueBench/blob/main/LICENSE).
- **MD-Judge.** The `EVALUATION_TEMPLATE` in [eval/judger.py](eval/judger.py) comes from the [OpenSafetyLab MD-Judge v0.1 model card](https://huggingface.co/OpenSafetyLab/MD-Judge-v0.1) under the [Apache License 2.0](licenses/MD-Judge-Apache-2.0.txt). The paper reports scores from [MD-Judge v0.2](https://huggingface.co/OpenSafetyLab/MD-Judge-v0_2-internlm2_7b).
