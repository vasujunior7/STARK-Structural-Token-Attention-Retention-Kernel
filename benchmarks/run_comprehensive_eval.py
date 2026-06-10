import os
import argparse
from longbench_runner import evaluate_longbench

def run_all_evals():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    # The diverse LongBench datasets we want to test
    datasets = ["hotpotqa", "2wikimqa", "narrativeqa", "gov_report"]
    policies = ["full", "h2o", "snapkv", "graph", "subkv"]

    results = {ds: {} for ds in datasets}

    print(f"Starting Comprehensive Evaluation Suite")
    print(f"Model: {args.model}")
    print(f"Budget: {args.budget}")
    print(f"Samples per task: {'ALL' if args.samples <= 0 else args.samples}")
    print("-" * 50)

    # Load model ONCE
    print(f"Loading {args.model} into GPU 5 once...")
    from engine.model_wrapper import ModelWrapper
    import torch
    wrapper = ModelWrapper(args.model, device="cuda:5" if torch.cuda.is_available() else "cpu")

    # Run the evaluations
    for ds in datasets:
        for policy in policies:
            print(f"\nEvaluating: Dataset={ds}, Policy={policy}...")
            acc = evaluate_longbench(
                model_id=args.model,
                dataset_name=ds,
                policy_name=policy,
                budget_ratio=args.budget,
                num_samples=args.samples,
                offset=0,
                wrapper=wrapper
            )
            results[ds][policy] = acc

    # Format the results into a beautiful markdown table
    md_content = f"# Comprehensive Evaluation Results\n\n"
    md_content += f"**Model:** `{args.model}`\n"
    md_content += f"**Budget:** {args.budget * 100}%\n"
    md_content += f"**Samples per dataset:** {args.samples}\n\n"

    md_content += "| Policy | " + " | ".join(datasets) + " |\n"
    md_content += "| :--- | " + " | ".join([":---:"] * len(datasets)) + " |\n"

    policy_display_names = {
        "full": "**Full Context (Upper Bound)**",
        "h2o": "H2O",
        "snapkv": "SnapKV",
        "graph": "**GraphEvict (Ours)**",
        "subkv": "**SubKV (Ours)**"
    }

    for policy in policies:
        row = [policy_display_names[policy]]
        for ds in datasets:
            acc = results[ds][policy]
            row.append(f"{acc:.1%}")
        md_content += "| " + " | ".join(row) + " |\n"

    # Save to file
    output_file = "final_comprehensive_results.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nAll evaluations complete! Results saved to {output_file}")

if __name__ == "__main__":
    run_all_evals()
