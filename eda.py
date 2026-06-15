from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import TARGET, engineer_features, load_raw_data


OUTPUT_DIR = Path("outputs/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = load_raw_data()
featured = engineer_features(df)

print("Lima data pertama:")
print(featured.head())
print("\nUkuran data:", featured.shape)
print("\nTipe data:")
featured.info()
print("\nMissing values:", featured.isnull().sum().sum())
print("Duplicate:", df.duplicated().sum())
print("\nDistribusi target (%):")
print(featured[TARGET].value_counts(normalize=True).mul(100).round(2))

sns.set_theme(style="whitegrid")

plt.figure(figsize=(6, 4))
sns.countplot(x=TARGET, data=featured)
plt.title("Distribusi Status Default")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4))
sns.histplot(
    data=featured,
    x="AGE",
    hue=TARGET,
    bins=30,
    multiple="stack",
)
plt.title("Distribusi Umur Berdasarkan Status Default")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "age_distribution.png", dpi=150)
plt.close()

correlation_columns = [
    "LIMIT_BAL",
    "AGE",
    "AVG_PAY_STATUS",
    "MAX_PAY_STATUS",
    "AVG_BILL_AMT",
    "AVG_PAY_AMT",
    "CREDIT_UTILIZATION",
    "PAYMENT_RATIO",
    TARGET,
]
plt.figure(figsize=(10, 7))
sns.heatmap(
    featured[correlation_columns].corr(),
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
)
plt.title("Correlation Matrix Fitur Utama")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=150)
plt.close()

featured.to_csv("data/credit_card_featured.csv", index=False)
print("\nData hasil feature engineering disimpan ke data/credit_card_featured.csv")
print(f"Grafik EDA disimpan ke {OUTPUT_DIR}")

