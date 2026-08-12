import pandas as pd

# Load dataset
file_path = "data/diabetes_binary_health_indicators_BRFSS2015.csv"
df = pd.read_csv(file_path)

# Basic information
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column names
print("\n========== COLUMN NAMES ==========")
for column in df.columns:
    print(column)

# First 5 rows
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate rows
print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# Target distribution
print("\n========== TARGET DISTRIBUTION ==========")
print(df["Diabetes_binary"].value_counts())

# Target percentage
print("\n========== TARGET PERCENTAGE ==========")
print(df["Diabetes_binary"].value_counts(normalize=True) * 100)

