import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("titanic.csv")

print("Shape (rows, columns):", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nInfo:")
print(df.info())

print("\nDuplicate rows before:", df.duplicated().sum())
df = df.drop_duplicates()

print("\nMissing values before:\n", df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

if "Cabin" in df.columns:
    df = df.drop(columns=["Cabin"])

print("\nMissing values after:\n", df.isnull().sum())
print("Shape after cleaning:", df.shape)

print("\n--- Descriptive Statistics ---")
print(df.describe())

print("\nOverall Survival Rate:", round(df["Survived"].mean() * 100, 2), "%")

print("\nSurvival Rate by Sex (%):")
print((df.groupby("Sex")["Survived"].mean() * 100).round(2))

print("\nSurvival Rate by Pclass (%):")
print((df.groupby("Pclass")["Survived"].mean() * 100).round(2))

print("\nEmbarked Counts:\n", df["Embarked"].value_counts())


print("\n--- Correlation Analysis ---")
df_corr = df.copy()
df_corr["Sex_num"] = df_corr["Sex"].map({"male": 0, "female": 1})

numeric_cols = df_corr.select_dtypes(include=[np.number])
corr_matrix = numeric_cols.corr()

print("Correlation with Survived (sorted):")
print(corr_matrix["Survived"].sort_values(ascending=False).round(3))

# Chart 1: Survival Count
plt.figure(figsize=(6, 4))
counts = df["Survived"].value_counts().sort_index()
plt.bar(["Did Not Survive (0)", "Survived (1)"], counts.values, color=["#d9534f", "#5cb85c"])
plt.title("Passenger Survival Count")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.show()

# Chart 2: Survival Rate by Sex
plt.figure(figsize=(6, 4))
sex_rates = df.groupby("Sex")["Survived"].mean() * 100
plt.bar(sex_rates.index, sex_rates.values, color=["#4a90e2", "#e94e77"])
plt.title("Survival Rate by Sex (%)")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()

# Chart 3: Survival Rate by Passenger Class
plt.figure(figsize=(6, 4))
class_rates = df.groupby("Pclass")["Survived"].mean() * 100
plt.bar(["1st Class", "2nd Class", "3rd Class"], class_rates.values, color=["#2c7bb6", "#abd9e9", "#fdae61"])
plt.title("Survival Rate by Passenger Class (%)")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()

# Chart 4: Age Distribution
plt.figure(figsize=(7, 4))
plt.hist(df["Age"], bins=25, color="#5bc0de", edgecolor="black")
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Chart 5: Correlation Matrix Heatmap
plt.figure(figsize=(8, 6))
plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Pearson Correlation")
plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=45, ha="right")
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)
plt.title("Correlation Matrix (Numeric Features)")

for i in range(len(corr_matrix.columns)):
    for j in range(len(corr_matrix.columns)):
        plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

plt.tight_layout()
plt.show()