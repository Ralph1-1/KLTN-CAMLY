import os
import pandas as pd
from evaluate import Evaluator
import visualize

def main():
    print("--- Automated Text Annotation System using LLM ---")
    
    # We use a small number of samples to avoid excessive API costs by default
    # The user can increase this number if they want a full evaluation
    num_eval_samples = 827
    
    print(f"Initializing Evaluator with {num_eval_samples} samples from SST-2 validation set...")
    evaluator = Evaluator(model_name="gpt-4o", num_samples=num_eval_samples)
    
    print("\nStarting evaluation across all strategies...")
    results_df = evaluator.run_all()
    
    # Ensure output directory exists
    os.makedirs("results", exist_ok=True)
    
    output_path = "results/strategy_metrics.csv"
    results_df.to_csv(output_path, index=False)
    
    print("\nEvaluation Complete! Here are the metrics:")
    print(results_df.to_markdown())
    print(f"\nResults saved to {output_path}")

    print("\nGenerating Figures...")
    visualize.main()

if __name__ == "__main__":
    # Note: Requires OPENAI_API_KEY environment variable to be set.
    main()
