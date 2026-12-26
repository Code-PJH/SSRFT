import argparse
import pandas as pd
from tqdm import tqdm
import sys
import os
import json
import re
from string import Template
from utils.LLM_wrapper import build_client
from data_collection.template import role_description
from eval.bfi_eval import calculate_bfi_scores

prompt_template=Template('''
请作为以下角色设定回答问题：
$role_description

接下来你要回答一个问题，该问题是为了测试你的OCEAN人格特质。在开头你都要针对于问题适当复述你的相关人物设定，然后再做出贴合角色的回答。将你的复述用大括号括起来，以示区分。即你的回复应该按照以下格式：“{复述} 回答”。你的回答部分应该只有一个1到5之间的数字。
$question
''')

def extract_score_from_response(response_text):
    """
    Extract a score (1-5) from the model's text response according to the '{复述} 答案' format.
    """
    match = re.search(r'\}[^\d]*([1-5])', response_text)
    if match:
        return int(match.group(1))

    raise ValueError(f"Response format invalid or score not found. Raw response: {response_text}")

def eval_bfi_oracle(api_key, base_url, model_name, data_path, output_path):
    print(f"Loading Oracle model {model_name} via API...")

    try:
        client = build_client(
            backend="openai",
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            max_new_tokens=512
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Failed to initialize API client: {e}")
        return

    # Load data
    df = pd.read_csv(data_path)

    responses_dict = {} # for BFI score calculation
    results = []

    print("Starting evaluation...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        q_id = row['q_id']
        question = row['question']

        prompt = prompt_template.substitute(role_description=role_description, question=question)

        messages = [
            {"role": "user", "content": prompt}
        ]

        selected_score = 3 # default value
        final_response_text = ""
        max_retries = 5

        for attempt in range(max_retries):
            try:
                resp = client.call(messages, temperature=0.0)
                response_text = resp.get("content", "")
                final_response_text = response_text
                selected_score = extract_score_from_response(response_text)
                break  # Parse successful, break out of retry loop
            except Exception as e:
                print(f"Attempt {attempt + 1}/{max_retries} failed for Q{q_id}: {e}")
                if attempt == max_retries - 1:
                    print(f"Warning: Failed to extract score for Q{q_id} after {max_retries} attempts. Defaulting to 3.")
                    selected_score = 3

        responses_dict[q_id] = selected_score

        results.append({
            "q_id": int(q_id) if isinstance(q_id, (int, float)) else str(q_id),
            "question": question,
            "raw_response": final_response_text,
            "selected_score": selected_score
        })

    # Calculate BFI scores using the shared function
    bfi_scores = calculate_bfi_scores(responses_dict)

    print("\nOracle Evaluation Results:")
    print("-" * 30)
    print("Personality Traits Scores:")
    for trait, score in bfi_scores.items():
        print(f"  {trait}: {score:.4f}")

    # Save results
    final_output = {
        "model_name": model_name,
        "base_url": base_url,
        "bfi_scores": bfi_scores,
        "details": results
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=4, ensure_ascii=False)
        print(f"Detailed results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BFI-44 Personality Traits on Oracle API Models (e.g. qwen3-max)")
    parser.add_argument("--api-key", type=str, required=True, help="API Key for the oracle model")
    parser.add_argument("--base-url", type=str, required=True, help="Base URL for the API")
    parser.add_argument("--model", type=str, default="qwen3-max", help="Model name to use")
    parser.add_argument("--input", type=str, default="test_datasets/BFI-44.csv", help="Path to BFI-44 CSV file")
    parser.add_argument("--output", type=str, default="eval/personality_oracle.json", help="Path to save output JSON")
    args = parser.parse_args()

    # Check if paths need adjustment based on cwd
    if args.output and not os.path.exists(os.path.dirname(args.output)):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if not os.path.exists(args.input):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(os.path.dirname(script_dir), args.input)
        if os.path.exists(alt_path):
            args.input = alt_path

    eval_bfi_oracle(args.api_key, args.base_url, args.model, args.input, args.output)
