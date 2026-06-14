"""
07_external_validation1.py
External validation of BA DEGs + 14-gene signature in GSE15235 (GPL570).
GSE15235 contains 47 BA liver biopsies classified into molecular subtypes:
Fibrosis (n=26), Inflammation (n=17), Unclassified (n=4).
This script tests whether the validation gene panel can distinguish
Fibrosis-dominant from Inflammation-dominant BA, validating specificity
of the fibrosis signature beyond disease status.
Input:  data/GSE15235/GSE15235_series_matrix.txt.gz
        data/GSE15235/GPL570.annot.gz
        results/tables/DEG_fibroblasts_BA_vs_Control.csv
        results/tables/DEG_cholangiocytes_BA_vs_Control.csv
Output: results/figures/Fig7A_boxplot_GSE15235.png
        results/figures/Fig7B_ROC_GSE15235.png
        results/tables/GSE15235_validation_results.csv
"""

import os
import gzip
import re
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold

matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 300})

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")
DATA = "data/GSE15235"
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# ============================================================================
# Step 1: Build validation gene list (same as 06 script)
# ============================================================================

print("[1/6] Building validation gene list ...")

BA_SIGNATURE_14 = [
    "COL1A1", "ACTA2", "TGFB1", "TIMP1", "LOXL1", "SFRP4",
    "C1QTNF5", "PLOD1", "LGALS4", "EDIL3", "KIF7", "ABHD4",
    "DPY30", "HSF2",
]

def load_top10_degs(csv_path, label):
    df = pd.read_csv(os.path.join(TABLES, csv_path))
    df_sig = df[df["pvals_adj"] < 0.05].copy()
    df_sig["abs_logFC"] = df_sig["logfoldchanges"].abs()
    top10 = df_sig.nlargest(10, "abs_logFC")["names"].tolist()
    print(f"  {label}: {len(df_sig)} sig DEGs -> top 10 by |logFC|: {top10}")
    return top10

fibro_top10 = load_top10_degs("DEG_fibroblasts_BA_vs_Control.csv", "Fibroblast")
chola_top10 = load_top10_degs("DEG_cholangiocytes_BA_vs_Control.csv", "Cholangiocyte")

all_genes = list(dict.fromkeys(fibro_top10 + chola_top10 + BA_SIGNATURE_14))
print(f"  Combined validation list: {len(all_genes)} genes")

gene_sources = {}
for g in fibro_top10:
    gene_sources.setdefault(g, set()).add("Fibroblast_DEG")
for g in chola_top10:
    gene_sources.setdefault(g, set()).add("Cholangiocyte_DEG")
for g in BA_SIGNATURE_14:
    gene_sources.setdefault(g, set()).add("14gene_signature")

# ============================================================================
# Step 2: Parse GSE15235 series matrix
# ============================================================================

print("\n[2/6] Parsing GSE15235 series matrix ...")

with gzip.open(f"{DATA}/GSE15235_series_matrix.txt.gz", "rt", encoding="utf-8") as f:
    content = f.read()
lines = content.split("\n")

# Parse GSM IDs and molecular groups
gsm_line = None
group_line = None
for line in lines:
    if line.startswith("!Sample_geo_accession"):
        gsm_line = line
    if line.startswith("!Sample_characteristics_ch1") and "molecular group" in line:
        group_line = line

gsm_ids_all = re.findall(r'"([^"]+)"', gsm_line)
groups_all = re.findall(r'"molecular group: ([^"]+)"', group_line)

# Keep only Fibrosis and Inflammation (exclude Unclassified)
sample_meta = {}
for gsm, grp in zip(gsm_ids_all, groups_all):
    if grp == "Fibrosis":
        sample_meta[gsm] = "Fibrosis"
    elif grp == "Inflammation":
        sample_meta[gsm] = "Inflammation"

keep_gsms = list(sample_meta.keys())
print(f"  Total: {len(gsm_ids_all)} -> {len(keep_gsms)} retained "
      f"(Fibrosis={sum(v == 'Fibrosis' for v in sample_meta.values())}, "
      f"Inflammation={sum(v == 'Inflammation' for v in sample_meta.values())})")

# Parse expression matrix
for i, line in enumerate(lines):
    if "matrix_table_begin" in line.lower():
        matrix_header_line = i + 1
        break

header_parts = lines[matrix_header_line].strip().split("\t")
header_gsms = [h.strip('"') for h in header_parts[1:]]

# Find matrix end
for i in range(matrix_header_line + 1, len(lines)):
    if "matrix_table_end" in lines[i].lower():
        matrix_end_line = i
        break

# Identify columns for kept samples
col_indices = [0]
col_gsms = []
for j, gsm in enumerate(header_gsms):
    if gsm in sample_meta:
        col_indices.append(j + 1)
        col_gsms.append(gsm)

# Read data rows (GPL570 has ~54675 probes)
data_rows = []
for i in range(matrix_header_line + 1, matrix_end_line):
    line = lines[i]
    if not line.strip():
        continue
    parts = line.strip().split("\t")
    if len(parts) < len(col_indices):
        continue
    probe_id = parts[0].strip('"')
    values = [probe_id] + [float(parts[ci]) for ci in col_indices[1:]]
    data_rows.append(values)

expr_df = pd.DataFrame(data_rows, columns=["probe_id"] + col_gsms)
expr_df.set_index("probe_id", inplace=True)
print(f"  Expression matrix: {expr_df.shape[0]} probes x {expr_df.shape[1]} samples")

# ============================================================================
# Step 3: Map probe IDs to gene symbols (GPL570)
# ============================================================================

print("  Mapping probes to gene symbols via GPL570 annotation ...")

ANNOT_URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"
ANNOT_FILE = f"{DATA}/GPL570.annot.gz"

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
            symbol_clean = symbol.split("///")[0].strip()
            probe_to_symbol[pid] = symbol_clean

print(f"  Probe-to-symbol mappings: {len(probe_to_symbol)}")

# Map probes to genes and average duplicate probes per gene
expr_df["gene"] = expr_df.index.map(lambda p: probe_to_symbol.get(p, ""))
expr_df = expr_df[expr_df["gene"] != ""].copy()

expr_by_gene = expr_df.groupby("gene").mean()
print(f"  After gene mapping: {expr_by_gene.shape[0]} unique genes")

# ============================================================================
# Step 4: Run MWU tests
# ============================================================================

print("\n[3/6] Running Mann-Whitney U tests on validation genes ...")

valid_genes_present = [g for g in all_genes if g in expr_by_gene.index]
missing = [g for g in all_genes if g not in expr_by_gene.index]
if missing:
    print(f"  Missing genes (not on platform): {missing}")

print(f"  Validation genes on platform: {len(valid_genes_present)}/{len(all_genes)}")

groups_series = pd.Series({gsm: sample_meta[gsm] for gsm in col_gsms})
ba_mask = (groups_series[expr_by_gene.columns] == "Fibrosis").values
dc_mask = (groups_series[expr_by_gene.columns] == "Inflammation").values
groups = groups_series[expr_by_gene.columns].values

print(f"  Fibrosis: {ba_mask.sum()}, Inflammation: {dc_mask.sum()}")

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
        "Fibrosis_mean": ba_vals.mean(),
        "Inflammation_mean": dc_vals.mean(),
        "log2FC_Fibrosis_vs_Inflammation": log2fc,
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

res_df.to_csv(os.path.join(TABLES, "GSE15235_validation_results.csv"), index=False)
print(f"  Saved -> results/tables/GSE15235_validation_results.csv")

n_sig_nominal = res_df["significant"].sum()
n_sig_fdr = res_df["fdr_significant"].sum()
print(f"  Significant genes in GSE15235: nominal P<0.05: {n_sig_nominal}/{len(res_df)}; FDR<0.05: {n_sig_fdr}/{len(res_df)}")

# ============================================================================
# Step 5: Fig7A - Boxplot grid
# ============================================================================

print("\n[4/6] Plotting Fig7A: boxplot validation ...")

plot_genes = res_df.head(min(12, len(res_df)))["gene"].tolist()
n_genes = len(plot_genes)
n_cols = 4
n_rows = int(np.ceil(n_genes / n_cols))

fig7a, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3))
axes = axes.flatten()

for idx, gene in enumerate(plot_genes):
    ax = axes[idx]
    vals = expr_by_gene.loc[gene].values
    ba_vals = vals[ba_mask]
    dc_vals = vals[dc_mask]

    bp = ax.boxplot(
        [ba_vals, dc_vals],
        tick_labels=["Fibrosis", "Inflamm"],
        patch_artist=True,
        widths=0.5,
    )
    bp["boxes"][0].set_facecolor("#d62728")
    bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor("#1f77b4")
    bp["boxes"][1].set_alpha(0.5)

    for i, (v, color) in enumerate(zip([ba_vals, dc_vals], ["#d62728", "#1f77b4"])):
        jitter = np.random.default_rng(42).normal(0, 0.04, len(v))
        ax.scatter(np.full_like(v, i + 1) + jitter, v, c=color, alpha=0.5,
                   s=15, zorder=5, edgecolors="none")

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

for idx in range(n_genes, len(axes)):
    axes[idx].set_visible(False)

fig7a.suptitle("GSE15235: Validation genes (Fibrosis vs Inflammation BA subtypes)",
               fontsize=13, fontweight="bold")
fig7a.tight_layout(rect=[0, 0, 1, 0.94])
fig7a.savefig(os.path.join(FIGURES, "Fig7A_boxplot_GSE15235.png"), dpi=300)
plt.close(fig7a)
print("  Saved -> results/figures/Fig7A_boxplot_GSE15235.png")

# ============================================================================
# Step 6: Fig7B - ROC curve
# ============================================================================

print("\n[5/6] Plotting Fig7B: ROC validation ...")

X = expr_by_gene.loc[valid_genes_present].T.values
y = (groups == "Fibrosis").astype(int)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fig7b, ax = plt.subplots(figsize=(7, 7))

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

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = auc(mean_fpr, mean_tpr)
std_auc = np.std(aucs)

ax.plot(mean_fpr, mean_tpr, "k-", lw=2.5,
        label=f"Mean ROC (AUC={mean_auc:.3f} +/- {std_auc:.3f})")

ax.plot([0, 1], [0, 1], "gray", linestyle="--", alpha=0.6, label="Chance")

ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(f"GSE15235: Fibrosis vs Inflammation BA subtypes\n"
             f"{len(valid_genes_present)} genes, Logistic Regression, 5-fold CV")
ax.legend(fontsize=7.5, loc="lower right")
ax.set_aspect("equal")

fig7b.tight_layout()
fig7b.savefig(os.path.join(FIGURES, "Fig7B_ROC_GSE15235.png"), dpi=300)
plt.close(fig7b)
print("  Saved -> results/figures/Fig7B_ROC_GSE15235.png")

# ── Done ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Done - GSE15235 external validation")
print(f"Validation genes: {len(valid_genes_present)} tested, {n_sig_nominal} nominal P<0.05, {n_sig_fdr} FDR<0.05")
print(f"Mean ROC AUC: {mean_auc:.3f} +/- {std_auc:.3f}")
print(f"Missing from platform: {missing}")
print(f"Comparison: Fibrosis (n={ba_mask.sum()}) vs Inflammation (n={dc_mask.sum()})")
print(f"Note: All 47 samples are BA; validation tests fibrosis-signature specificity.")
for _, row in res_df.iterrows():
    sig_nom = " *" if row["significant"] else ""
    sig_fdr = " [FDR]" if row["fdr_significant"] else ""
    print(f"  {row['gene']:15s} log2FC={row['log2FC_Fibrosis_vs_Inflammation']:+7.3f} "
          f"p={row['MWU_pvalue']:.2e}{sig_nom} FDR={row['FDR']:.2e}{sig_fdr}  [{row['source']}]")
