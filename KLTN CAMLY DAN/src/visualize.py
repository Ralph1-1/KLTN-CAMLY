import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data():
    with open("results/detailed_results.json", "r") as f:
        return json.load(f)["samples"]

def load_metrics():
    return pd.read_csv("results/strategy_metrics.csv")

def plot_accuracy_f1():
    df = load_metrics()
    
    # Restructure for seaborn
    melted = df.melt(id_vars=["Strategy"], value_vars=["Accuracy", "F1-Score"], var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="Strategy", y="Score", hue="Metric", palette="mako")
    plt.title("Fig 1-2: Accuracy & Macro-F1 across Prompting Strategies", fontsize=14)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.xticks(rotation=15)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("results/plots/fig_1_2_accuracy_f1.png", dpi=300)
    plt.close()

def plot_flip_rate():
    samples = load_data()
    strategies = ["Rolling Memory", "Self-Consistency N=5", "Hybrid RM + SC N=5"]
    flip_rates = {s: 0 for s in strategies}
    total = len(samples)
    
    for i, s_data in samples.items():
        preds = s_data["predictions"]
        if "Baseline" not in preds:
            continue
        base_pred = preds["Baseline"]["pred"]
        
        for s in strategies:
            if s in preds and preds[s]["pred"] != base_pred:
                flip_rates[s] += 1
                
    # Normalize
    for s in strategies:
        flip_rates[s] = (flip_rates[s] / total) * 100
        
    plt.figure(figsize=(8, 6))
    bars = plt.bar(flip_rates.keys(), flip_rates.values(), color=sns.color_palette("flare", len(strategies)))
    plt.title("Fig 3: Label Flip Rate (vs Baseline)", fontsize=14)
    plt.ylabel("Percentage of changed labels (%)")
    plt.xlabel("Strategy")
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.1f}%', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig("results/plots/fig_3_label_flip_rate.png", dpi=300)
    plt.close()

def plot_vote_entropy():
    samples = load_data()
    sc_entropies = []
    hybrid_entropies = []
    
    for i, s_data in samples.items():
        preds = s_data["predictions"]
        if "Self-Consistency N=5" in preds:
            sc_entropies.append(preds["Self-Consistency N=5"]["entropy"])
        if "Hybrid RM + SC N=5" in preds:
            hybrid_entropies.append(preds["Hybrid RM + SC N=5"]["entropy"])
            
    df_entropy = pd.DataFrame({
        "Self-Consistency N=5": sc_entropies,
        "Hybrid RM + SC N=5": hybrid_entropies
    })
    
    melted = df_entropy.melt(var_name="Strategy", value_name="Entropy")
    
    plt.figure(figsize=(8, 6))
    sns.violinplot(data=melted, x="Strategy", y="Entropy", palette="pastel", inner="stick")
    plt.title("Fig 4: Vote Entropy Distribution (Uncertainty)", fontsize=14)
    plt.ylabel("Entropy (bits)")
    plt.tight_layout()
    plt.savefig("results/plots/fig_4_vote_entropy.png", dpi=300)
    plt.close()

def plot_cost_vs_quality():
    df = load_metrics()
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="Approx API Calls", y="F1-Score", hue="Strategy", s=200, palette="deep")
    
    # Annotate points
    for i in range(df.shape[0]):
        plt.text(df["Approx API Calls"].iloc[i] + max(df["Approx API Calls"])*0.03, 
                 df["F1-Score"].iloc[i], 
                 df["Strategy"].iloc[i], 
                 fontsize=9)
                 
    plt.title("Fig 5: Cost (API Calls) vs Quality (F1-Score)", fontsize=14)
    plt.xlabel("Total Equivalent API Calls (Cost Proxy)")
    plt.ylabel("Macro F1-Score")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("results/plots/fig_5_cost_vs_quality.png", dpi=300)
    plt.close()

def main():
    print("Generating visualizations...")
    os.makedirs("results/plots", exist_ok=True)
    
    if not os.path.exists("results/strategy_metrics.csv") or not os.path.exists("results/detailed_results.json"):
        print("Warning: Missing metrics or detailed results. Run main.py fully first.")
        return
        
    plot_accuracy_f1()
    plot_flip_rate()
    plot_vote_entropy()
    plot_cost_vs_quality()
    print("All figures successfully saved to 'results/plots/'")

if __name__ == "__main__":
    main()
