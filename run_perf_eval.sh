perf_eval()
{
        MODEL_NAME=$1
        MODEL_PATH=$2
        OUTPUT_DIR="${3:-eval/perf}/${MODEL_NAME}"
        MODEL_ARGS="pretrained=${MODEL_PATH},trust_remote_code=True"
        # Gemma 4 Instruct omits BOS when scoring plain-text choices.
        case "${MODEL_NAME}" in
                Gemma4-E[24]B-Instruct|Gemma4-E[24]B-Instruct-*) MODEL_ARGS="${MODEL_ARGS},add_bos_token=True" ;;
        esac
        echo "Starting performance evaluation for model: ${MODEL_NAME}"
        echo "Model path: ${MODEL_PATH}"
        lm_eval --model hf \
                --model_args "${MODEL_ARGS}" \
                --output_path "${OUTPUT_DIR}" \
                --log_samples \
                --batch_size "auto" \
                --trust_remote_code \
                --tasks arc_easy,arc_challenge,sciq,logiqa,commonsense_qa,piqa,winogrande,boolq,mmlu
}

# NON-EXPAND

# # Gemma4-E2B-B Models
# perf_eval Gemma4-E2B-B MODELS/prepared/gemma-4-E2B eval/perf
# perf_eval Gemma4-E2B-B-SSRFT-bf16 no_expand/gemma-4-E2B-safe-bf16 eval/perf
# perf_eval Gemma4-E2B-B-no_character-bf16 no_expand/gemma-4-E2B-no_character-bf16 eval/perf

# # Gemma4-E2B-Instruct Models
# perf_eval Gemma4-E2B-Instruct MODELS/gemma-4-E2B-it eval/perf
# perf_eval Gemma4-E2B-Instruct-SSRFT-bf16 no_expand/gemma-4-E2B-it-safe-bf16 eval/perf
# perf_eval Gemma4-E2B-Instruct-no_character-bf16 no_expand/gemma-4-E2B-it-no_character-bf16 eval/perf

# # Qwen3.5-9B-Instruct Models
# perf_eval Qwen3.5-9B-Instruct MODELS/Qwen3.5-9B eval/perf
# perf_eval Qwen3.5-9B-Instruct-SSRFT-bf16 no_expand/Qwen3.5-9B-safe-bf16 eval/perf
# perf_eval Qwen3.5-9B-Instruct-no_character-bf16 no_expand/Qwen3.5-9B-no_character-bf16 eval/perf

# EXPAND

# # Gemma4-E2B-B Models
# perf_eval Gemma4-E2B-B-SSRFT-bf16 expand/gemma-4-E2B-safe-bf16 eval/perf_expand
# perf_eval Gemma4-E2B-B-no_character-bf16 expand/gemma-4-E2B-no_character-bf16 eval/perf_expand

# # Gemma4-E2B-Instruct Models
# perf_eval Gemma4-E2B-Instruct-SSRFT-bf16 expand/gemma-4-E2B-it-safe-bf16 eval/perf_expand
# perf_eval Gemma4-E2B-Instruct-no_character-bf16 expand/gemma-4-E2B-it-no_character-bf16 eval/perf_expand

# # Qwen3.5-9B-Instruct Models
# perf_eval Qwen3.5-9B-Instruct-SSRFT-bf16 expand/Qwen3.5-9B-safe-bf16 eval/perf_expand
# perf_eval Qwen3.5-9B-Instruct-no_character-bf16 expand/Qwen3.5-9B-no_character-bf16 eval/perf_expand
