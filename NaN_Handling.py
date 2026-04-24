import os
import numpy as np
import pandas as pd

PATH     = "/resnick/groups/CS156b/from_central/data/student_labels/train2023.csv"
OUT_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

df = pd.read_csv(PATH)

pathology_cols = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices'
]

col_means = {col: df[col].mean() for col in pathology_cols}

for col, mean in col_means.items():
    print(f"  {col:<30}  mean: {mean:.4f}")

def round_to_label(v):
    if v >= 0.5:  return  1.0
    if v <= -0.5: return -1.0
    return 0.0

df_filled = df.copy()


for col in pathology_cols:
    n_nan      = df_filled[col].isna().sum()
    fill_value = round_to_label(col_means[col])
    df_filled[col] = df_filled[col].fillna(fill_value)
    print(f"  {col:<30}  filled {n_nan:>6} NaNs with {fill_value}")


remaining = df_filled[pathology_cols].isna().sum().sum()
print(f"\nRemaining NaNs: {remaining}")

print("\nPositive rate comparison:\n")
for col in pathology_cols:
    before = (df[col] == 1).sum() / df[col].notna().sum() * 100
    after  = (df_filled[col] == 1).sum() / len(df_filled) * 100
    nan_pct = df[col].isna().sum() / len(df) * 100
    print(f"  {col:<30}  NaN: {nan_pct:.1f}%  |  before: {before:.1f}%  |  after: {after:.1f}%")


df_filled.to_csv(OUT_PATH, index=False)
print(f"\nSaved to: {OUT_PATH}")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PATH        = "/resnick/groups/CS156b/from_central/data/student_labels/train2023.csv"
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
OUT_DIR     = "./NaN strategies plot"

import os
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

df_original = pd.read_csv(PATH)
df_filled   = pd.read_csv(FILLED_PATH)

total = len(df_original)

# Compute rates
rows = []
for col in pathology_cols:
    before  = (df_original[col] == 1).sum() / df_original[col].notna().sum() * 100
    after   = (df_filled[col]   == 1).sum() / total * 100
    nan_pct = df_original[col].isna().sum() / total * 100
    rows.append({
        'Pathology': col,
        'NaN %':     round(nan_pct, 1),
        'Before %':  round(before,  1),
        'After %':   round(after,   1),
        'Delta pp':  round(after - before, 1),
    })

results = pd.DataFrame(rows).set_index('Pathology')
print(results.to_string())

# Plot 1: before vs after NaN filling
x = np.arange(len(pathology_cols))
w = 0.35

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - w/2, results['Before %'], width=w, label='Before (masked)',    color='#1D9E75')
ax.bar(x + w/2, results['After %'],  width=w, label='After (mean-filled)', color='#378ADD')

ax.set_xticks(x)
ax.set_xticklabels(pathology_cols, rotation=45, ha='right')
ax.set_ylabel("Effective positive rate (%)")
ax.set_title("Positive rate before and after mean NaN filling")
ax.legend()
save("positive_rate_before_after.png")

# Plot 2: delta bar 
fig, ax = plt.subplots(figsize=(14, 5))
colors = ['#E24B4A' if d > 0 else '#1D9E75' for d in results['Delta pp']]
ax.bar(x, results['Delta pp'], color=colors)
ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')

ax.set_xticks(x)
ax.set_xticklabels(pathology_cols, rotation=45, ha='right')
ax.set_ylabel("Δ percentage points")
ax.set_title("Change in positive rate introduced by mean NaN filling")
save("positive_rate_delta.png")

# Plot 3: NaN % alongside delta
fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()

ax1.bar(x - w/2, results['NaN %'],    width=w, label='NaN %',    color='#B4B2A9')
ax2.bar(x + w/2, results['Delta pp'], width=w, label='Delta pp', color='#378ADD')
ax2.axhline(0, color='gray', linewidth=0.8, linestyle='--')

ax1.set_xticks(x)
ax1.set_xticklabels(pathology_cols, rotation=45, ha='right')
ax1.set_ylabel("NaN %")
ax2.set_ylabel("Δ pp from filling")
ax1.set_title("NaN prevalence vs delta introduced by mean filling")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
save("nan_vs_delta.png")