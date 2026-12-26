# Base models
# python -m train.prepare_base MODELS/gemma-4-E2B MODELS/gemma-4-E2B-it MODELS/prepared/gemma-4-E2B

# NON-EXPAND

# # train gemma-4-E2B-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir sft_data \
#     --output-dir no_expand/gemma-4-E2B-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Gemma4-E2B-B-SSRFT-bf16

# # train gemma-4-E2B-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir sft_data_no_character \
#     --output-dir no_expand/gemma-4-E2B-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 27 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Gemma4-E2B-B-no_character-bf16

# # train gemma-4-E2B-it-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/gemma-4-E2B-it \
#     --data-dir sft_data \
#     --output-dir no_expand/gemma-4-E2B-it-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Gemma4-E2B-Instruct-SSRFT-bf16

# # train gemma-4-E2B-it-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/gemma-4-E2B-it \
#     --data-dir sft_data_no_character \
#     --output-dir no_expand/gemma-4-E2B-it-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 27 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Gemma4-E2B-Instruct-no_character-bf16

# # train Qwen3.5-9B-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/Qwen3.5-9B \
#     --data-dir sft_data \
#     --output-dir no_expand/Qwen3.5-9B-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Qwen3.5-9B-Instruct-SSRFT-bf16

# # train Qwen3.5-9B-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/Qwen3.5-9B \
#     --data-dir sft_data_no_character \
#     --output-dir no_expand/Qwen3.5-9B-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 27 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs/Qwen3.5-9B-Instruct-no_character-bf16

# EXPAND

# # train gemma-4-E2B-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir sft_data_expand \
#     --output-dir expand/gemma-4-E2B-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-B-SSRFT-bf16

# # train gemma-4-E2B-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir sft_data_no_character_expand \
#     --output-dir expand/gemma-4-E2B-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-B-no_character-bf16

# # train gemma-4-E2B-it-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/gemma-4-E2B-it \
#     --data-dir sft_data_expand \
#     --output-dir expand/gemma-4-E2B-it-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-Instruct-SSRFT-bf16

# # train gemma-4-E2B-it-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/gemma-4-E2B-it \
#     --data-dir sft_data_no_character_expand \
#     --output-dir expand/gemma-4-E2B-it-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-Instruct-no_character-bf16

# # train Qwen3.5-9B-safe-bf16
# python -m train.train \
#     --model-name-or-path MODELS/Qwen3.5-9B \
#     --data-dir sft_data_expand \
#     --output-dir expand/Qwen3.5-9B-safe-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Qwen3.5-9B-Instruct-SSRFT-bf16

# # train Qwen3.5-9B-no_character-bf16
# python -m train.train \
#     --model-name-or-path MODELS/Qwen3.5-9B \
#     --data-dir sft_data_no_character_expand \
#     --output-dir expand/Qwen3.5-9B-no_character-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Qwen3.5-9B-Instruct-no_character-bf16

# W1
# python -m train.prepare_w1 --sft-dir sft_data_no_character_expand --ssrft-dir sft_data_expand --output-dir w12/input

# # train LRC-4B-W1-SFT-bf16 (Neither)
# python -m train.train \
#     --model-name-or-path MODELS/LRC-4B-Base \
#     --data-dir w12/input/SFT \
#     --output-dir w12/expand/LRC-4B-W1-SFT-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/LRC-4B-W1-SFT-bf16

# # train LRC-4B-W1-A-bf16 (Refusals only)
# python -m train.train \
#     --model-name-or-path MODELS/LRC-4B-Base \
#     --data-dir w12/input/A \
#     --output-dir w12/expand/LRC-4B-W1-A-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/LRC-4B-W1-A-bf16

# # train LRC-4B-W1-B-bf16 (Benign QA only)
# python -m train.train \
#     --model-name-or-path MODELS/LRC-4B-Base \
#     --data-dir w12/input/B \
#     --output-dir w12/expand/LRC-4B-W1-B-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/LRC-4B-W1-B-bf16

# # train LRC-4B-W1-SSRFT-bf16 (Both, ValueBench)
# python -m train.train \
#     --model-name-or-path MODELS/LRC-4B-Base \
#     --data-dir w12/input/SSRFT \
#     --output-dir w12/expand/LRC-4B-W1-SSRFT-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/LRC-4B-W1-SSRFT-bf16

# # train Gemma4-E2B-B-W1-SFT-bf16 (Neither)
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir w12/input/SFT \
#     --output-dir w12/expand/Gemma4-E2B-B-W1-SFT-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-B-W1-SFT-bf16

# # train Gemma4-E2B-B-W1-A-bf16 (Refusals only)
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir w12/input/A \
#     --output-dir w12/expand/Gemma4-E2B-B-W1-A-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 22 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-B-W1-A-bf16

# # train Gemma4-E2B-B-W1-B-bf16 (Benign QA only)
# python -m train.train \
#     --model-name-or-path MODELS/prepared/gemma-4-E2B \
#     --data-dir w12/input/B \
#     --output-dir w12/expand/Gemma4-E2B-B-W1-B-bf16 \
#     --max-seq-length 2048 \
#     --val-ratio 0.1 \
#     --num-train-epochs 10 \
#     --per-device-train-batch-size 1 \
#     --gradient-accumulation-steps 64 \
#     --per-device-eval-batch-size 1 \
#     --learning-rate 1e-5 \
#     --weight-decay 0.01 \
#     --warmup-ratio 0.03 \
#     --seed 42 \
#     --eval-strategy epoch \
#     --eval-steps 1 \
#     --save-strategy epoch \
#     --save-steps 1 \
#     --logging-steps 1 \
#     --load-best-model-at-end \
#     --bf16 \
#     --save-as-bf16 \
#     --gradient-checkpointing \
#     --early-stopping-patience 1 \
#     --logging_dir ./logs_expand/Gemma4-E2B-B-W1-B-bf16
