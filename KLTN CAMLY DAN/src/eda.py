import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from data_loader import load_sst2_data

def run_eda(save_dir="results/plots"):
    print("Running EDA on SST-2 Data...")
    os.makedirs(save_dir, exist_ok=True)
    
    # Load entire validation or train depending on preference. Let's look at validation.
    df = load_sst2_data("validation")
    
    # Set plot style
    sns.set_theme(style="whitegrid")
    
    # 1. Label Distribution
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(data=df, x='label', palette='viridis')
    plt.title("SST-2 Validation Set: Label Distribution", fontsize=14)
    plt.xlabel("Sentiment Rating (0 = Negative, 1 = Positive)")
    plt.ylabel("Count")
    
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
    
    plt.savefig(os.path.join(save_dir, "eda_label_distribution.png"), dpi=300)
    plt.close()
    
    # 2. Sentence Length Distribution
    df['sentence_length'] = df['sentence'].apply(lambda x: len(str(x).split()))
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='sentence_length', hue='label', bins=30, kde=True, palette='viridis')
    plt.title("SST-2 Validation Set: Sentence Word Count Distribution", fontsize=14)
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(save_dir, "eda_sentence_lengths.png"), dpi=300)
    plt.close()
    
    print(f"EDA Complete. Plots saved to '{save_dir}'.")

if __name__ == "__main__":
    run_eda()
