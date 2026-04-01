from sklearn.metrics import accuracy_score, f1_score
from annotator import Annotator
from data_loader import load_sst2_data
import pandas as pd
import json
import os
import math

class Evaluator:
    def __init__(self, model_name="gpt-4o", num_samples=100):
        self.num_samples = num_samples
        self.dataset = load_sst2_data(num_samples=num_samples)
        self.detailed_results = {"samples": {}}
        
    def evaluate_strategy(self, strategy_func, name):
        print(f"[{name}] Starting Evaluation on {self.num_samples} samples...")
        y_true = self.dataset['label'].tolist()
        texts = self.dataset['sentence'].tolist()
        
        y_pred = []
        for i, text in enumerate(texts):
            pred, votes = strategy_func(text)
            y_pred.append(pred)
            
            # Save detail for plots
            if i not in self.detailed_results["samples"]:
                self.detailed_results["samples"][i] = {
                    "text": text,
                    "true_label": y_true[i],
                    "predictions": {}
                }
            
            # Calculate Entropy
            entropy = 0.0
            if votes:
                counts = pd.Series(votes).value_counts()
                for v in counts:
                    p = v / len(votes)
                    entropy -= p * math.log2(p)
                    
            self.detailed_results["samples"][i]["predictions"][name] = {
                "pred": pred,
                "votes": votes,
                "entropy": entropy
            }

            if (i+1) % 10 == 0:
                print(f"[{name}] Processed {i+1}/{self.num_samples} samples.")
                
        valid_indices = [i for i, x in enumerate(y_pred) if x != -1]
        valid_y_true = [y_true[i] for i in valid_indices]
        valid_y_pred = [y_pred[i] for i in valid_indices]
        
        if not valid_y_pred:
            print(f"[{name}] All predictions failed.")
            return None
            
        acc = accuracy_score(valid_y_true, valid_y_pred)
        f1 = f1_score(valid_y_true, valid_y_pred, average='weighted')
        
        return {
            "Strategy": name,
            "Total Processed": len(valid_indices),
            "Accuracy": acc,
            "F1-Score": f1,
        }

    def run_all(self):
        results = []
        os.makedirs("results", exist_ok=True)
        
        annotator_base = Annotator()
        res_base = self.evaluate_strategy(annotator_base.annotate_base, "Baseline")
        if res_base:
            res_base["Approx API Calls"] = self.num_samples
            results.append(res_base)
            
        annotator_rm = Annotator()
        res_rm = self.evaluate_strategy(annotator_rm.annotate_rolling_memory, "Rolling Memory")
        if res_rm:
            res_rm["Approx API Calls"] = self.num_samples
            results.append(res_rm)
            
        annotator_sc = Annotator()
        def sc_wrapper(text):
            return annotator_sc.annotate_self_consistency(text, N=5)
        res_sc = self.evaluate_strategy(sc_wrapper, "Self-Consistency N=5")
        if res_sc:
            res_sc["Approx API Calls"] = self.num_samples * 5
            results.append(res_sc)
            
        annotator_hybrid = Annotator()
        def rsc_wrapper(text):
            return annotator_hybrid.annotate_rm_sc(text, N=5)
        res_rsc = self.evaluate_strategy(rsc_wrapper, "Hybrid RM + SC N=5")
        if res_rsc:
            res_rsc["Approx API Calls"] = self.num_samples * 5
            results.append(res_rsc)
            
        df = pd.DataFrame(results)
        
        # Save detailed results for visualizations
        with open("results/detailed_results.json", "w") as f:
            json.dump(self.detailed_results, f, indent=4)
            
        return df
