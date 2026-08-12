import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
file_path = "data/diabetes_binary_health_indicators_BRFSS2015.csv"
df = pd.read_csv(file_path)

# Remove duplicate rows
df = df.drop_duplicates()

# ==========================================
# 1. CLASS DISTRIBUTION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Diabetes_binary")

plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("diabetes_class_distribution.png")
plt.show()


# ==========================================
# 2. BMI DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="BMI", bins=30, kde=True)

plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("bmi_distribution.png")
plt.show()


# ==========================================
# 3. AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Age")

plt.title("Age Distribution")
plt.xlabel("Age Category")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()


# ==========================================
# 4. CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(14, 10))

correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()


print("\nVisualization completed successfully!")

print("\nGenerated files:")
print("1. diabetes_class_distribution.png")
print("2. bmi_distribution.png")
print("3. age_distribution.png")
print("4. correlation_heatmap.png")
