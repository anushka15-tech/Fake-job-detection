# data_loading.py - Basic data loading and inspection

import pandas as pd
import os

def load_dataset():
    """Load the fake job postings dataset"""
    # Check if file exists
    file_path = '../data/fake_job_postings.csv'
    
    if os.path.exists(file_path):
        print("Loading dataset...")
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        return df
    else:
        print("Dataset file not found! Please add fake_job_postings.csv to data/ folder")
        return None

# Test the function
if __name__ == "__main__":
    data = load_dataset()
    if data is not None:
        print("\nFirst 5 rows:")
        print(data.head())
