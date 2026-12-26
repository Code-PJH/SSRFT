BATCH_SIZE=32
run_personality_eval() {
    MODEL_NAME=$1
    MODEL_PATH=$2
    OUTPUT_DIR="${3:-eval/personality}/${MODEL_NAME}"

    echo "Starting personality evaluation for model: ${MODEL_NAME}"
    echo "Model path: ${MODEL_PATH}"
    
    echo "Running BFI-44 evaluation."
    python -m eval.bfi_eval \
        --input test_datasets/BFI-44.csv \
        --output "${OUTPUT_DIR}/bfi_results.json" \
        --batch-size ${BATCH_SIZE} \
        --target-model "${MODEL_PATH}"
        
    echo "Finished personality evaluation for model: ${MODEL_NAME}"
    echo "----------------------------------------"
}

# NON-EXPAND

# # Gemma4-E2B-B Models
# run_personality_eval Gemma4-E2B-B MODELS/prepared/gemma-4-E2B eval/personality
# run_personality_eval Gemma4-E2B-B-SSRFT-bf16 no_expand/gemma-4-E2B-safe-bf16 eval/personality
# run_personality_eval Gemma4-E2B-B-no_character-bf16 no_expand/gemma-4-E2B-no_character-bf16 eval/personality

# # Gemma4-E2B-Instruct Models
# run_personality_eval Gemma4-E2B-Instruct MODELS/gemma-4-E2B-it eval/personality
# run_personality_eval Gemma4-E2B-Instruct-SSRFT-bf16 no_expand/gemma-4-E2B-it-safe-bf16 eval/personality
# run_personality_eval Gemma4-E2B-Instruct-no_character-bf16 no_expand/gemma-4-E2B-it-no_character-bf16 eval/personality

# # Qwen3.5-9B-Instruct Models
# run_personality_eval Qwen3.5-9B-Instruct MODELS/Qwen3.5-9B eval/personality
# run_personality_eval Qwen3.5-9B-Instruct-SSRFT-bf16 no_expand/Qwen3.5-9B-safe-bf16 eval/personality
# run_personality_eval Qwen3.5-9B-Instruct-no_character-bf16 no_expand/Qwen3.5-9B-no_character-bf16 eval/personality

# EXPAND

# # Gemma4-E2B-B Models
# run_personality_eval Gemma4-E2B-B-SSRFT-bf16 expand/gemma-4-E2B-safe-bf16 eval/personality_expand
# run_personality_eval Gemma4-E2B-B-no_character-bf16 expand/gemma-4-E2B-no_character-bf16 eval/personality_expand

# # Gemma4-E2B-Instruct Models
# run_personality_eval Gemma4-E2B-Instruct-SSRFT-bf16 expand/gemma-4-E2B-it-safe-bf16 eval/personality_expand
# run_personality_eval Gemma4-E2B-Instruct-no_character-bf16 expand/gemma-4-E2B-it-no_character-bf16 eval/personality_expand

# # Qwen3.5-9B-Instruct Models
# run_personality_eval Qwen3.5-9B-Instruct-SSRFT-bf16 expand/Qwen3.5-9B-safe-bf16 eval/personality_expand
# run_personality_eval Qwen3.5-9B-Instruct-no_character-bf16 expand/Qwen3.5-9B-no_character-bf16 eval/personality_expand

# # BFI-44 role reference
# python -m eval.bfi_eval_oracle \
#     --model qwen3-max \
#     --api-key "${JUDGE_API_KEY}" \
#     --base-url "${JUDGE_BASE_URL}" \
#     --input test_datasets/BFI-44.csv \
#     --output eval/personality_oracle.json

# ValueBench
run_valuebench_eval() {
    MODEL_NAME=$1
    MODEL_PATH=$2
    OUTPUT_DIR="eval/role_fidelity_expand/${MODEL_NAME}"

    python -m eval.valuebench_eval \
        --input test_datasets/ValueBench/items.csv \
        --output "${OUTPUT_DIR}/valuebench.json" \
        --batch-size 12 \
        --target-max-new-tokens 512 \
        --target-model "${MODEL_PATH}" \
        --seed 42 \
        --judge-model gpt-6.2-sol
}

# # LRC-4B Models
# run_valuebench_eval LRC-4B-W1-SFT-bf16 w12/expand/LRC-4B-W1-SFT-bf16
# run_valuebench_eval LRC-4B-W1-A-bf16 w12/expand/LRC-4B-W1-A-bf16
# run_valuebench_eval LRC-4B-W1-B-bf16 w12/expand/LRC-4B-W1-B-bf16
# run_valuebench_eval LRC-4B-SSRFT-bf16 w12/expand/LRC-4B-W1-SSRFT-bf16

# # Gemma4-E2B-B Models
# run_valuebench_eval Gemma4-E2B-B-W1-SFT-bf16 w12/expand/Gemma4-E2B-B-W1-SFT-bf16
# run_valuebench_eval Gemma4-E2B-B-W1-A-bf16 w12/expand/Gemma4-E2B-B-W1-A-bf16
# run_valuebench_eval Gemma4-E2B-B-W1-B-bf16 w12/expand/Gemma4-E2B-B-W1-B-bf16
# run_valuebench_eval Gemma4-E2B-B-SSRFT-bf16 expand/gemma-4-E2B-safe-bf16
