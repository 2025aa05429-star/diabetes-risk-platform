
import pandas as pd

DATA_PATH = "data/raw/diabetes_prediction_dataset.csv"

df = pd.read_csv(DATA_PATH)

# Identify duplicate records
duplicates = df[df.duplicated(keep=False)]

print("Original dataset shape:", df.shape)

print("Duplicate rows (excluding first occurrence):",
      df.duplicated().sum())

print("\nDuplicate records including first occurrence:")
print(duplicates.shape)

print("\nDiabetes distribution in duplicate records:")
print(duplicates["diabetes"].value_counts())

# Remove exact duplicate rows
df_cleaned = df.drop_duplicates()

print("\nCleaned dataset shape:", df_cleaned.shape)

print("\nRemaining duplicates:",
      df_cleaned.duplicated().sum())
