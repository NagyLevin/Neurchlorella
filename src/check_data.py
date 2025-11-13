import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data"

train_df = pd.read_csv(data_dir / "train.csv")
#test_df = pd.read_csv(data_dir / "test.csv")

print("Train shape:", train_df.shape)
#print("Test shape :", test_df.shape)
print(train_df.head())
print(train_df["TARGET"].value_counts())
