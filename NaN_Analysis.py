# NaN Strategy Comparison

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PATH = "/resnick/groups/CS156b/from_central/data/student_labels/train2023.csv"
df = pd.read_csv(PATH)

OUT_DIR = "./NaN strategies plot"
os.makedirs(OUT_DIR, exist_ok=True)

def save(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")

pathology_cols = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices'
]

sex_col  = 'Sex'
view_col = 'Frontal/Lateral'
age_col  = 'Age'

total = len(df)
rows = []

for col in pathology_cols:
    pos     = (df[col] == 1).sum()
    unc     = (df[col] == 0).sum()
    neg     = (df[col] == -1).sum()
    nan     = df[col].isna().sum()
    labeled = pos + unc + neg

    # Strategy 1: mask NaN
    masked_rate = pos / labeled if labeled > 0 else 0

    # Strategy 2: fill NaN with per-column average of labeled values
    col_mean       = df[col].mean()
    filled         = df[col].fillna(col_mean)
    mean_fill_rate = (filled == 1).sum() / total

    # Strategy 3: guess 1 everywhere for NaN
    guess1_rate = (pos + nan) / total

    rows.append({
        'Pathology':      col,
        'NaN %':          round(nan / total * 100, 1),
        'Masked %':       round(masked_rate * 100, 1),
        'Mean fill %':    round(mean_fill_rate * 100, 1),
        'Guess-1 %':      round(guess1_rate * 100, 1),
        'Mean fill Δ pp': round((mean_fill_rate - masked_rate) * 100, 1),
        'Guess-1 Δ pp':   round((guess1_rate - masked_rate) * 100, 1),
    })

strategy_df = pd.DataFrame(rows).set_index('Pathology')
print(strategy_df.to_string())

# Plot: grouped bar chart 
x = np.arange(len(pathology_cols))
w = 0.25

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - w, strategy_df['Masked %'],    width=w, label='Masked',    color='#1D9E75')
ax.bar(x,     strategy_df['Mean fill %'], width=w, label='Mean fill', color='#378ADD')
ax.bar(x + w, strategy_df['Guess-1 %'],  width=w, label='Guess 1',   color='#E24B4A')

ax.set_xticks(x)
ax.set_xticklabels(pathology_cols, rotation=45, ha='right')
ax.set_ylabel("Effective positive rate (%)")
ax.set_title("NaN strategy comparison — effective positive rate per pathology")
ax.legend()
save("NaN_strategy_comparison.png")
