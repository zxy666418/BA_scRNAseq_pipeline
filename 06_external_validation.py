"""
06_external_validation.py
External validation of BA DEGs + 14-gene signature in GSE46960 microarray cohort.
Partners DEG findings from scRNA-seq (GSE176189) with independent bulk microarray
data to assess classification power.
Input:  data/GSE46960/GSE46960_series_matrix.txt.gz
        data/GSE46960/GPL6244.annot.gz
        results/tables/DEG_fibroblasts_BA_vs_Control.csv
        results/tables/DEG_cholangiocytes_BA_vs_Control.csv
Output: results/figures/Fig6A_boxplot_validation.png
        results/figures/Fig6B_ROC_validation.png
        results/tables/GSE46960_validation_results.csv
"""

import os
import gzip
import re
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold

matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 300})

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")
DATA = "data/GSE46960"
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# ============================================================================
# Step 1: Load DEG genes and build validation gene list
# ============================================================================

print("[1/5] Building validation gene list ...")

BA_SIGNATURE_14 = [
    "COL1A1", "ACTA2", "TGFB1", "TIMP1", "LOXL1", "SFRP4",
    "C1QTNF5", "PLOD1", "LGALS4", "EDIL3", "KIF7", "ABHD4",
    "DPY30", "HSF2",
]

def load_top10_degs(csv_path, label):
    """Load DEG CSV, filter p_adj < 0.05, return top 10 by |logfoldchanges|."""
    df = pd.read_csv(os.path.join(TABLES, csv_path))
    df_sig = df[df["pvals_adj"] < 0.05].copy()
    df_sig["abs_logFC"] = df_sig["logfoldchanges"].abs()
    top10 = df_sig.nlargest(10, "abs_logFC")["names"].tolist()
    print(f"  {label}: {len(df_sig)} sig DEGs → top 10 by |logFC|: {top10}")
    return top10

fibro_top10 = load_top10_degs("DEG_fibroblasts_BA_vs_Control.csv", "Fibroblast")
chola_top10 = load_top10_degs("DEG_cholangiocytes_BA_vs_Control.csv", "Cholangiocyte")

# Merge and deduplicate
all_genes = list(dict.fromkeys(fibro_top10 + chola_top10 + BA_SIGNATURE_14))
print(f"  Combined validation list: {len(all_genes)} genes")

# Track source for each gene
gene_sources = {}
for g in fibro_top10:
    gene_sources.setdefault(g, set()).add("Fibroblast_DEG")
for g in chola_top10:
    gene_sources.setdefault(g, set()).add("Cholangiocyte_DEG")
for g in BA_SIGNATURE_14:
    gene_sources.setdefault(g, set()).add("14gene_signature")

# ============================================================================
# Step 2: Parse GSE46960 series matrix
# ============================================================================

print("\n[2/5] Parsing GSE46960 series matrix ...")

with gzip.open(f"{DATA}/GSE46960_series_matrix.txt.gz", "rt", encoding="utf-8") as f:
    content = f.read()
lines = content.split("\n")

# Parse GSM IDs and conditions
gsm_line = lines[36]
gsm_ids_all = re.findall(r'"([^"]+)"', gsm_line)

cond_line = lines[45]
conditions_all = re.findall(r'"condition: ([^"]+)"', cond_line)

# Build sample metadata: keep BA and Diseased control only
sample_meta = {}
for gsm, cond in zip(gsm_ids_all, conditions_all):
    if cond == "Biliary Atresia":
        sample_meta[gsm] = "BA"
    elif cond == "Diseased control":
        sample_meta[gsm] = "Disease_Control"

keep_gsms = list(sample_meta.keys())
print(f"  Total: {len(gsm_ids_all)} → {len(keep_gsms)} retained "
      f"(BA={sum(v == 'BA' for v in sample_meta.values())}, "
      f"Disease_Control={sum(v == 'Disease_Control' for v in sample_meta.values())})")

# Parse expression matrix
print("  Parsing expression matrix ...")
matrix_header_line = 74
header_parts = lines[matrix_header_line].strip().split("\t")
header_gsms = [h.strip('"') for h in header_parts[1:]]

# Identify columns for kept samples
col_indices = [0]  # ID_REF is always col 0
col_gsms = []
for j, gsm in enumerate(header_gsms):
    if gsm in sample_meta:
        col_indices.append(j + 1)
        col_gsms.append(gsm)

# Read data rows
data_rows = []
for i in range(75, 28944):  # matrix data range
    line = lines[i]
    if not line.strip() or line.startswith("!"):
        break
    parts = line.strip().split("\t")
    if len(parts) < len(col_indices):
        continue
    probe_id = parts[0].strip('"')
    values = [probe_id] + [float(parts[ci]) for ci in col_indices[1:]]
    data_rows.append(values)

expr_df = pd.DataFrame(data_rows, columns=["probe_id"] + col_gsms)
expr_df.set_index("probe_id", inplace=True)
print(f"  Expression matrix: {expr_df.shape[0]} probes × {expr_df.shape[1]} samples")

# ============================================================================
# Step 3: Map probe IDs to gene symbols
# ============================================================================

print("  Mapping probes to gene symbols via GPL6244 annotation ...")

ANNOT_URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6244/annot/GPL6244.annot.gz"
ANNOT_FILE = f"{DATA}/GPL6244.annot.gz"

if not os.path.exists(ANNOT_FILE):
    print("    Downloading annotation ...")
    urllib.request.urlretrieve(ANNOT_URL, ANNOT_FILE)

probe_to_symbol = {}
with gzip.open(ANNOT_FILE, "rt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or line.startswith("^") or line.startswith("!"):
            continue
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        pid = parts[0].strip('"')
        symbol = parts[2].strip('"')
        if symbol:
            # Take first symbol if multiple (/// separated)
            symbol_clean = symbol.split("///")[0].strip()
            probe_to_symbol[pid] = symbol_clean

# Map probes to genes and average duplicate probes per gene
expr_df["gene"] = expr_df.index.map(lambda p: probe_to_symbol.get(p, ""))
expr_df = expr_df[expr_df["gene"] != ""].copy()

# For genes with multiple probes, take the mean
expr_by_gene = expr_df.groupby("gene").mean()
print(f"  After gene mapping: {expr_by_gene.shape[0]} unique genes")

# ============================================================================
# Step 4: Extract validation genes and run MWU tests
# ============================================================================

print("\n[3/5] Running Mann-Whitney U tests on validation genes ...")

# Subset to validation genes present in this platform
valid_genes_present = [g for g in all_genes if g in expr_by_gene.index]
missing = [g for g in all_genes if g not in expr_by_gene.index]
if missing:
    print(f"  Missing genes (not on platform): {missing}")

# Build sample group labels aligned with expression matrix columns
group_labels = pd.Series(
    {gsm: sample_meta[gsm] for gsm in col_gsms if gsm in sample_meta}
)
groups_series = group_labels[expr_by_gene.columns]
ba_mask = (groups_series == "BA").values
dc_mask = (groups_series == "Disease_Control").values
groups = groups_series.values

print(f"  Validation genes on platform: {len(valid_genes_present)}/{len(all_genes)}")
print(f"  BA samples: {ba_mask.sum()}, Disease_Control: {dc_mask.sum()}")

# Run MWU per gene
results = []
for gene in valid_genes_present:
    vals = expr_by_gene.loc[gene].values
    ba_vals = vals[ba_mask]
    dc_vals = vals[dc_mask]
    stat, pval = mannwhitneyu(ba_vals, dc_vals, alternative="two-sided")
    log2fc = ba_vals.mean() - dc_vals.mean()
    sources = ";".join(sorted(gene_sources.get(gene, {"Unknown"})))
    results.append({
        "gene": gene,
        "BA_mean": ba_vals.mean(),
        "Disease_Control_mean": dc_vals.mean(),
        "log2FC_BA_vs_DC": log2fc,
        "MWU_statistic": stat,
        "MWU_pvalue": pval,
        "significant": pval < 0.05,
        "source": sources,
    })

res_df = pd.DataFrame(results).sort_values("MWU_pvalue")

# Benjamini-Hochberg FDR correction
_, fdr_vals, _, _ = multipletests(res_df["MWU_pvalue"].values, method="fdr_bh")
res_df["FDR"] = fdr_vals
res_df["fdr_significant"] = res_df["FDR"] < 0.05

res_df.to_csv(os.path.join(TABLES, "GSE46960_validation_results.csv"), index=False)
print(f"  Saved -> results/tables/GSE46960_validation_results.csv")

n_sig_nominal = res_df["significant"].sum()
n_sig_fdr = res_df["fdr_significant"].sum()
print(f"  Significant genes in GSE46960: nominal P<0.05: {n_sig_nominal}/{len(res_df)}; FDR<0.05: {n_sig_fdr}/{len(res_df)}")

# ============================================================================
# Step 5: Fig6A – Boxplot grid
# ============================================================================

print("\n[4/5] Plotting Fig6A: boxplot validation ...")

# Take top 10 significant + include any remaining, layout 4x3 or similar
plot_genes = res_df.head(min(12, len(res_df)))["gene"].tolist()
n_genes = len(plot_genes)
n_cols = 4
n_rows = int(np.ceil(n_genes / n_cols))

fig6a, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3))
axes = axes.flatten()

for idx, gene in enumerate(plot_genes):
    ax = axes[idx]
    vals = expr_by_gene.loc[gene].values
    ba_vals = vals[ba_mask]
    dc_vals = vals[dc_mask]

    bp = ax.boxplot(
        [ba_vals, dc_vals],
        tick_labels=["BA", "DC"],
        patch_artist=True,
        widths=0.5,
    )
    bp["boxes"][0].set_facecolor("#d62728")
    bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor("#1f77b4")
    bp["boxes"][1].set_alpha(0.5)

    # Overlay individual points
    for i, (v, color) in enumerate(zip([ba_vals, dc_vals], ["#d62728", "#1f77b4"])):
        jitter = np.random.default_rng(42).normal(0, 0.04, len(v))
        ax.scatter(np.full_like(v, i + 1) + jitter, v, c=color, alpha=0.5,
                   s=15, zorder=5, edgecolors="none")

    # Significance annotation
    pval = res_df[res_df["gene"] == gene]["MWU_pvalue"].values[0]
    if pval < 0.001:
        sig_str = "p < 0.001"
    elif pval < 0.01:
        sig_str = "p < 0.01"
    elif pval < 0.05:
        sig_str = "p < 0.05"
    else:
        sig_str = f"p={pval:.3f}"

    y_max = max(ba_vals.max(), dc_vals.max())
    y_min = min(ba_vals.min(), dc_vals.min())
    y_range = y_max - y_min
    ax.set_ylim(top=y_max + y_range * 0.18)
    ax.text(0.5, 0.96, sig_str, transform=ax.transAxes,
            ha="center", va="top", fontsize=8, fontweight="bold")

    sources = res_df[res_df["gene"] == gene]["source"].values[0]
    source_short = sources.replace("Fibroblast_DEG", "Fibro").replace(
        "Cholangiocyte_DEG", "Chola").replace("14gene_signature", "14gene")
    ax.set_title(f"{gene} [{source_short}]", fontsize=9)
    ax.set_ylabel("Expression (log2)")

# Hide empty subplots
for idx in range(n_genes, len(axes)):
    axes[idx].set_visible(False)

fig6a.suptitle("GSE46960: Validation gene expression (BA vs Disease Control)",
               fontsize=13, fontweight="bold")
fig6a.tight_layout(rect=[0, 0, 1, 0.94])
fig6a.savefig(os.path.join(FIGURES, "Fig6A_boxplot_validation.png"), dpi=300)
plt.close(fig6a)
print("  Saved -> results/figures/Fig6A_boxplot_validation.png")

# ============================================================================
# Step 6: Fig6B – ROC curve with LogisticRegression + StratifiedKFold
# ============================================================================

print("\n[5/5] Plotting Fig6B: ROC validation ...")

# Use all validation genes as features
X = expr_by_gene.loc[valid_genes_present].T.values
y = (groups == "BA").astype(int)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fig6b, ax = plt.subplots(figsize=(7, 7))

mean_fpr = np.linspace(0, 1, 100)
tprs = []
aucs = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                               max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    tprs.append(interp_tpr)
    fold_auc = auc(fpr, tpr)
    aucs.append(fold_auc)

    ax.plot(fpr, tpr, alpha=0.3, lw=1.5,
            label=f"Fold {fold + 1} (AUC={fold_auc:.3f})")

# Mean ROC
mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = auc(mean_fpr, mean_tpr)
std_auc = np.std(aucs)

ax.plot(mean_fpr, mean_tpr, "k-", lw=2.5,
        label=f"Mean ROC (AUC={mean_auc:.3f} ± {std_auc:.3f})")

# Chance line
ax.plot([0, 1], [0, 1], "gray", linestyle="--", alpha=0.6, label="Chance")

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(f"GSE46960: BA vs Disease Control\n"
             f"{len(valid_genes_present)} genes, Logistic Regression, 5-fold CV")
ax.legend(fontsize=7.5, loc="lower right")
ax.set_aspect("equal")

fig6b.tight_layout()
fig6b.savefig(os.path.join(FIGURES, "Fig6B_ROC_validation.png"), dpi=300)
plt.close(fig6b)
print("  Saved -> results/figures/Fig6B_ROC_validation.png")

# ── Done ─────────────────────────────────────────────────────────────────

print("\nDone.")
print(f"Validation genes: {len(valid_genes_present)} tested, {n_sig_nominal} nominal P<0.05, {n_sig_fdr} FDR<0.05")
print(f"Mean ROC AUC: {mean_auc:.3f} ± {std_auc:.3f}")
print(f"Missing from platform: {missing}")
print(f"Sources: Fibroblast_DEG={len([g for g in valid_genes_present if 'Fibroblast_DEG' in gene_sources.get(g, set())])}, "
      f"Cholangiocyte_DEG={len([g for g in valid_genes_present if 'Cholangiocyte_DEG' in gene_sources.get(g, set())])}, "
      f"14gene_signature={len([g for g in valid_genes_present if '14gene_signature' in gene_sources.get(g, set())])}")
for _, row in res_df.iterrows():
    sig_nom = " *" if row["significant"] else ""
    sig_fdr = " [FDR]" if row["fdr_significant"] else ""
    print(f"  {row['gene']:15s} log2FC={row['log2FC_BA_vs_DC']:+7.3f} "
          f"p={row['MWU_pvalue']:.2e}{sig_nom} FDR={row['FDR']:.2e}{sig_fdr}  [{row['source']}]")
