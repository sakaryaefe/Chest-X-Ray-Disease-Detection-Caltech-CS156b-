import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PATH = "/resnick/groups/CS156b/from_central/data/student_labels/train2023.csv"
df = pd.read_csv(PATH)

# Output directory for saved plots
OUT_DIR = "./chexpert_plots"
os.makedirs(OUT_DIR, exist_ok=True)

def save(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")

# pathology columns
pathology_cols = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices'
]

sex_col  = 'Sex'
view_col = 'Frontal/Lateral'
age_col  = 'Age'

pathology_counts = df[pathology_cols].sum().sort_values(ascending=False)
print(pathology_counts)

plt.figure()
sns.barplot(x=pathology_counts.values, y=pathology_counts.index)
plt.title("Pathology Counts")
plt.xlabel("Count")
plt.ylabel("Pathology")
save("01_pathology_counts.png")

sex_counts = df[sex_col].value_counts()
print(sex_counts)

plt.figure()
sns.countplot(x=sex_col, data=df)
plt.title("Sex Distribution")
save("02_sex_distribution.png")

view_counts = df[view_col].value_counts()
print(view_counts)

plt.figure()
sns.countplot(x=view_col, data=df)
plt.title("View Position Distribution")
save("03_view_distribution.png")

print(df[age_col].describe())

plt.figure()
sns.histplot(df[age_col].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
save("04_age_distribution.png")

corr_matrix = df[pathology_cols].corr()
print(corr_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Pathology Correlation Matrix")
save("05_pathology_correlation.png")

label_distribution = {}
for col in pathology_cols:
    label_distribution[col] = {
        'Positive (1)':  (df[col] == 1).sum(),
        'Uncertain (0)': (df[col] == 0).sum(),
        'Negative (-1)': (df[col] == -1).sum(),
        'NaN':           df[col].isna().sum(),
    }

dist_df = pd.DataFrame(label_distribution).T
print(dist_df)

dist_df[['Positive (1)', 'Uncertain (0)', 'Negative (-1)', 'NaN']].plot(
    kind='bar',
    stacked=True,
    figsize=(12, 6),
    color=['steelblue', 'orange', 'tomato', 'lightgray']
)
plt.title("Label Distribution per Pathology")
plt.xlabel("Pathology")
plt.ylabel("Count")
plt.xticks(rotation=45, ha='right')
plt.legend(loc='upper right')
save("06_label_distribution.png")

nan_counts = df[pathology_cols].isna().sum().sort_values(ascending=False)
nan_pct    = (nan_counts / len(df) * 100).round(2)
nan_summary = pd.DataFrame({'NaN Count': nan_counts, 'NaN %': nan_pct})
print(nan_summary)

plt.figure(figsize=(10, 4))
sns.heatmap(
    df[pathology_cols].isna().T,
    cbar=False,
    xticklabels=False,
    yticklabels=pathology_cols,
    cmap='Greys'
)
plt.title("NaN Pattern Across Dataset (black = NaN)")
plt.xlabel("Images")
save("07_nan_heatmap.png")

print(f"\nAll plots saved to: {os.path.abspath(OUT_DIR)}")