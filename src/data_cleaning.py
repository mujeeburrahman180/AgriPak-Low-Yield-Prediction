
import pandas as pd
import os

PROJECT = "/content/AgriPak-Low-Yield-Prediction"

# Load dataset
data_path = os.path.join(PROJECT, "data", "crop_data.csv")
df = pd.read_csv(data_path)

print("Original dataset shape:", df.shape)

# Remove duplicate rows
df = df.drop_duplicates()

# Handle missing values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in df.select_dtypes(include=["int64", "float64"]).columns:
    df[col] = df[col].fillna(df[col].median())

# Clean column names
df.columns = df.columns.str.strip()

# Save cleaned dataset
output_path = os.path.join(
    PROJECT, "data", "processed", "cleaned_data.csv"
)

df.to_csv(output_path, index=False)

print("Cleaning completed successfully!")
print("Cleaned dataset shape:", df.shape)
print("Saved at:", output_path)
