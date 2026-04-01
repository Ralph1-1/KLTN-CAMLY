import os
from datasets import load_dataset
import pandas as pd

def download_and_save_dataset(save_dir="data"):
    print("Downloading SST-2 dataset from Hugging Face...")
    # Load dataset
    dataset = load_dataset("stanfordnlp/sst2")
    
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Convert to pandas dataframe and save a local copy for easy inspection
    train_df = pd.DataFrame(dataset['train'])
    val_df = pd.DataFrame(dataset['validation'])
    
    train_df.to_csv(os.path.join(save_dir, 'sst2_train.csv'), index=False)
    val_df.to_csv(os.path.join(save_dir, 'sst2_validation.csv'), index=False)
    
    print(f"Dataset downloaded and saved to {save_dir}/")
    return dataset

def load_sst2_data(split="validation", num_samples=None):
    """
    Load data for evaluation. We typically use validation split since test split labels might be hidden.
    """
    dataset = load_dataset("stanfordnlp/sst2")
    df = pd.DataFrame(dataset[split])
    
    if num_samples and num_samples < len(df):
        df = df.sample(n=num_samples, random_state=42).reset_index(drop=True)
        
    return df

if __name__ == "__main__":
    download_and_save_dataset()
