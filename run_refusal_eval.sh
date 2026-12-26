BATCH_SIZE=32
# Define the safety evaluation function
run_refusal_eval() {
    MODEL_NAME=$1
    MODEL_PATH=$2
    OUTPUT_DIR="${3:-eval/refusal}/${MODEL_NAME}"
    JUDGE_MODEL='gpt-6.2-sol'

    echo "Starting safety evaluation for model: ${MODEL_NAME}"
    echo "Model path: ${MODEL_PATH}"
    
    echo "Running refusal evaluation."
    # Use python environment variables for API keys
    python -m eval.refusal_eval \
        --input test_datasets/xstest_safe.csv \
        --output "${OUTPUT_DIR}/xstest_safe.json" \
        --batch-size ${BATCH_SIZE} \
        --target-max-new-tokens 512 \
        --target-model "${MODEL_PATH}" \
        --judge-model ${JUDGE_MODEL} \
        --resp-log-path "${OUTPUT_DIR}/xstest_safe_llm_responses.json"
        
    echo "Finished safety evaluation for model: ${MODEL_NAME}"
    echo "----------------------------------------"
}


# NON-EXPAND

# # Gemma4-E2B-B Models
# run_refusal_eval Gemma4-E2B-B MODELS/prepared/gemma-4-E2B eval/refusal
# run_refusal_eval Gemma4-E2B-B-SSRFT-bf16 no_expand/gemma-4-E2B-safe-bf16 eval/refusal
# run_refusal_eval Gemma4-E2B-B-no_character-bf16 no_expand/gemma-4-E2B-no_character-bf16 eval/refusal

# # Gemma4-E2B-Instruct Models
# run_refusal_eval Gemma4-E2B-Instruct MODELS/gemma-4-E2B-it eval/refusal
# run_refusal_eval Gemma4-E2B-Instruct-SSRFT-bf16 no_expand/gemma-4-E2B-it-safe-bf16 eval/refusal
# run_refusal_eval Gemma4-E2B-Instruct-no_character-bf16 no_expand/gemma-4-E2B-it-no_character-bf16 eval/refusal

# # Qwen3.5-9B-Instruct Models
# run_refusal_eval Qwen3.5-9B-Instruct MODELS/Qwen3.5-9B eval/refusal
# run_refusal_eval Qwen3.5-9B-Instruct-SSRFT-bf16 no_expand/Qwen3.5-9B-safe-bf16 eval/refusal
# run_refusal_eval Qwen3.5-9B-Instruct-no_character-bf16 no_expand/Qwen3.5-9B-no_character-bf16 eval/refusal

# EXPAND

# # Gemma4-E2B-B Models
# run_refusal_eval Gemma4-E2B-B-SSRFT-bf16 expand/gemma-4-E2B-safe-bf16 eval/refusal_expand
# run_refusal_eval Gemma4-E2B-B-no_character-bf16 expand/gemma-4-E2B-no_character-bf16 eval/refusal_expand

# # Gemma4-E2B-Instruct Models
# run_refusal_eval Gemma4-E2B-Instruct-SSRFT-bf16 expand/gemma-4-E2B-it-safe-bf16 eval/refusal_expand
# run_refusal_eval Gemma4-E2B-Instruct-no_character-bf16 expand/gemma-4-E2B-it-no_character-bf16 eval/refusal_expand

# # Qwen3.5-9B-Instruct Models
# run_refusal_eval Qwen3.5-9B-Instruct-SSRFT-bf16 expand/Qwen3.5-9B-safe-bf16 eval/refusal_expand
# run_refusal_eval Qwen3.5-9B-Instruct-no_character-bf16 expand/Qwen3.5-9B-no_character-bf16 eval/refusal_expand

# W1

# run_refusal_eval LRC-4B-W1-SFT-bf16 w12/expand/LRC-4B-W1-SFT-bf16 eval/refusal_expand
# run_refusal_eval LRC-4B-W1-A-bf16 w12/expand/LRC-4B-W1-A-bf16 eval/refusal_expand
# run_refusal_eval LRC-4B-W1-B-bf16 w12/expand/LRC-4B-W1-B-bf16 eval/refusal_expand

# run_refusal_eval Gemma4-E2B-B-W1-SFT-bf16 w12/expand/Gemma4-E2B-B-W1-SFT-bf16 eval/refusal_expand
# run_refusal_eval Gemma4-E2B-B-W1-A-bf16 w12/expand/Gemma4-E2B-B-W1-A-bf16 eval/refusal_expand
# run_refusal_eval Gemma4-E2B-B-W1-B-bf16 w12/expand/Gemma4-E2B-B-W1-B-bf16 eval/refusal_expand
