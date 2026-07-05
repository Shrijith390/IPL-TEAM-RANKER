# check_columns.py
import pandas as pd

df = pd.read_csv('data/raw/ipl_data.csv', nrows=5)
print("Columns in your ipl_data.csv:")
print(df.columns.tolist())
print("\nFirst row sample:")
print(df.iloc[0].to_dict())