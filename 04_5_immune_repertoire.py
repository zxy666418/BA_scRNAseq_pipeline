"""
04_5_immune_repertoire.py
TCR/BCR immune repertoire analysis using Scirpy.
Clonal expansion, diversity, and V(D)J gene usage in BA vs Control.
Input:  results/GSE176189_processed.h5ad
        data/GSE176189/*TCR_filtered_contig_annotations.csv.gz
        data/GSE176189/*BCR_filtered_contig_annotations.csv.gz
Output: results/figures/FigX_clonal_expansion.png
        results/figures/FigY_VDJ_usage.png
        results/tables/TCR_BCR_analysis_summary.csv
"""

import os
import glob
import numpy as np
import pandas as pd
import scanpy as sc
import scirpy as scr
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, entropy as shannon_entropy
from collections import Counter

matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 300})
sc.settings.verbosity = 1

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")
DATA = "data/GSE176189"
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# ── Step 1: Load processed data & map samples ───────────────────────────────

print("[1/7] Loading processed data and building sample map ...")
adata = sc.read(os.path.join(RESULTS, "GSE176189_processed.h5ad"))

# Map sample letter to group and GSM IDs
sample_groups = {
    "A": "BA", "B": "BA", "C": "BA", "D": "BA", "E": "BA",
    "F": "Control", "G": "Control", "H": "Control",
    "I": "BA", "J": "BA", "K": "BA", "L": "BA",
}

# Build TCR/BCR file mapping and CELL-GSM-to-letter mapping
tcr_files = sorted(glob.glob(f"{DATA}/*TCR_filtered_contig_annotations.csv.gz"))
bcr_files = sorted(glob.glob(f"{DATA}/*BCR_filtered_contig_annotations.csv.gz"))
cell_folders = sorted(glob.glob(f"{DATA}/*CELL_filtered_feature_bc_matrix"))

# Map sample letter → CELL GSM ID (for barcode prefix matching)
letter_to_cell_gsm = {}
for cf in cell_folders:
    name = os.path.basename(cf)
    gsm = name.split("_")[0]
    letter = name.split("_")[1]
    letter_to_cell_gsm[letter] = gsm

# Map sample letter → {tcr_file, tcr_gsm, bcr_file, bcr_gsm, cell_gsm}
sample_map = {}
for f in tcr_files:
    name = os.path.basename(f)
    gsm = name.split("_")[0]
    letter = name.split("_")[1]
    sample_map.setdefault(letter, {})["tcr_gsm"] = gsm
    sample_map.setdefault(letter, {})["tcr_file"] = f
    sample_map.setdefault(letter, {})["cell_gsm"] = letter_to_cell_gsm.get(letter, gsm)
for f in bcr_files:
    name = os.path.basename(f)
    gsm = name.split("_")[0]
    letter = name.split("_")[1]
    sample_map.setdefault(letter, {})["bcr_gsm"] = gsm
    sample_map.setdefault(letter, {})["bcr_file"] = f
    sample_map.setdefault(letter, {})["cell_gsm"] = letter_to_cell_gsm.get(letter, gsm)

# ── Step 2: Read all TCR/BCR data ───────────────────────────────────────────

print("[2/7] Reading TCR and BCR data for all samples ...")
import anndata

vdj_adatas = []
for letter, info in sorted(sample_map.items()):
    group = sample_groups[letter]
    cell_gsm = info["cell_gsm"]
    sample_vdjs = []

    for vdj_type in ["tcr", "bcr"]:
        file_path = info.get(f"{vdj_type}_file")
        if file_path is None:
            continue
        try:
            vdj = scr.io.read_10x_vdj(file_path)
        except Exception as e:
            print(f"  WARNING: failed to read {os.path.basename(file_path)}: {e}")
            continue

        # Prefix barcodes with CELL GSM ID to match processed data
        vdj.obs_names = [f"{cell_gsm}_{bc}" for bc in vdj.obs_names]
        vdj.obs["sample_id"] = cell_gsm
        vdj.obs["sample_letter"] = letter
        vdj.obs["group"] = group
        vdj.obs["receptor_type"] = "TCR" if vdj_type == "tcr" else "BCR"
        sample_vdjs.append(vdj)

    # Merge TCR + BCR within this sample:
    # Keep all TCR entries; for BCR, keep only barcodes not already in TCR
    if len(sample_vdjs) == 0:
        continue
    elif len(sample_vdjs) == 1:
        merged = sample_vdjs[0]
    else:
        tcr_ad, bcr_ad = sample_vdjs[0], sample_vdjs[1]
        # Take all TCR cells, plus BCR cells not already in TCR
        bcr_only = bcr_ad[~bcr_ad.obs_names.isin(tcr_ad.obs_names)].copy()
        if len(bcr_only) > 0:
            merged = anndata.concat([tcr_ad, bcr_only], index_unique=None)
        else:
            merged = tcr_ad

    n_tcr = merged.obs["receptor_type"].eq("TCR").sum() if "receptor_type" in merged.obs else 0
    n_bcr = merged.obs["receptor_type"].eq("BCR").sum() if "receptor_type" in merged.obs else 0
    print(f"  {letter} ({group}): {merged.n_obs} VDJ cells (TCR={n_tcr}, BCR={n_bcr})")
    vdj_adatas.append(merged)

# Concatenate across samples (indices already unique per sample)
vdj_combined = anndata.concat(vdj_adatas, index_unique=None)
print(f"  Total VDJ cells: {vdj_combined.n_obs}")

# ── Step 3: Subset processed data to immune cells, merge VDJ ────────────────

print("[3/7] Merging VDJ data with processed AnnData ...")
immune_mask = adata.obs["cell_type"].str.contains(
    "T cell|B cell|Plasma", case=False, regex=True, na=False
)
adata_imm = adata[immune_mask].copy()
print(f"  Immune cells in processed data: {adata_imm.n_obs}")
print(f"  Cell types:\n{adata_imm.obs['cell_type'].value_counts()}")

# Find intersection of barcodes between processed immune cells and VDJ data
common_barcodes = adata_imm.obs_names.intersection(vdj_combined.obs_names)
print(f"  Cells with both expression + VDJ data: {len(common_barcodes)}")

# Subset both to common barcodes
adata_imm = adata_imm[common_barcodes].copy()
vdj_matched = vdj_combined[common_barcodes].copy()

# Transfer AIRR data to immune AnnData
adata_imm.obsm["airr"] = vdj_matched.obsm["airr"]
adata_imm.obs["sample_letter"] = vdj_matched.obs["sample_letter"].values
adata_imm.obs["receptor_type"] = vdj_matched.obs["receptor_type"].values

# ── Step 4: Index chains and define clonotypes ──────────────────────────────

print("[4/7] Indexing chains and defining clonotypes ...")
try:
    scr.pp.index_chains(adata_imm)
    scr.tl.define_clonotypes(adata_imm)
    scr.tl.clonal_expansion(adata_imm, expanded_in=None, key_added="clonal_expansion")
    n_clonotypes = adata_imm.obs["clone_id"].nunique()
    print(f"  Clonotypes defined: {n_clonotypes} unique")
except Exception as e:
    print(f"  ERROR in clonotype analysis: {e}")
    raise

# ── Step 5: Clonal expansion & diversity analysis ──────────────────────────

print("[5/7] Clonal expansion and diversity analysis ...")

# Summarize clonal expansion by sample
# clonal_expansion values are categories like "1", "2", ">2" based on breakpoints
exp_summary = adata_imm.obs.groupby("sample_id").agg(
    n_cells=("clone_id", "count"),
    n_clonotypes=("clone_id", "nunique"),
    max_clone_size=("clone_id_size", "max"),
    pct_expanded=("clone_id_size", lambda x: (x > 1).mean() * 100),
).reset_index()

# Map sample → group
sample_to_group = (
    adata_imm.obs[["sample_id", "group"]]
    .drop_duplicates()
    .set_index("sample_id")["group"]
)
exp_summary["group"] = exp_summary["sample_id"].map(sample_to_group)

# Mann-Whitney U test for expanded proportion between BA and Control
ba_pct = exp_summary[exp_summary["group"] == "BA"]["pct_expanded"].dropna()
ctrl_pct = exp_summary[exp_summary["group"] == "Control"]["pct_expanded"].dropna()
pval = np.nan
if len(ba_pct) > 0 and len(ctrl_pct) > 0:
    stat, pval = mannwhitneyu(ba_pct, ctrl_pct, alternative="two-sided")
    print(f"  BA expanded%: {ba_pct.mean():.1f} ± {ba_pct.std():.1f}")
    print(f"  Control expanded%: {ctrl_pct.mean():.1f} ± {ctrl_pct.std():.1f}")
    print(f"  Mann-Whitney U: stat={stat:.2f}, p={pval:.4f}")

# Alpha diversity: manual Shannon entropy per sample
# Shannon entropy H = -sum(p_i * log(p_i)), normalized by log(N_clonotypes)
print("  Computing alpha diversity per sample ...")

diversity_records = []
for sid in sorted(adata_imm.obs["sample_id"].unique()):
    mask = adata_imm.obs["sample_id"] == sid
    n_cells = mask.sum()
    if n_cells == 0:
        continue
    # Count cells per clonotype → distribution
    unique_clones, counts = np.unique(
        adata_imm.obs.loc[mask, "clone_id"].values, return_counts=True
    )
    probs = counts / counts.sum()
    raw_entropy = shannon_entropy(probs, base=np.e)
    n_clones = len(unique_clones)
    # Normalized Shannon entropy: raw / log(n_clones)
    norm_entropy = raw_entropy / np.log(n_clones) if n_clones > 1 else 0.0
    diversity_records.append({
        "sample_id": sid,
        "normalized_shannon_entropy": norm_entropy,
        "raw_shannon_entropy": raw_entropy,
        "n_clonotypes": n_clones,
        "n_cells": n_cells,
    })

div_df = pd.DataFrame(diversity_records).set_index("sample_id")
div_df["group"] = div_df.index.map(sample_to_group)

ba_div = div_df[div_df["group"] == "BA"]["normalized_shannon_entropy"].dropna()
ctrl_div = div_df[div_df["group"] == "Control"]["normalized_shannon_entropy"].dropna()
pval_d = np.nan
if len(ba_div) > 0 and len(ctrl_div) > 0:
    stat_d, pval_d = mannwhitneyu(ba_div, ctrl_div, alternative="two-sided")
    print(f"  BA Shannon: {ba_div.mean():.3f} ± {ba_div.std():.3f}")
    print(f"  Control Shannon: {ctrl_div.mean():.3f} ± {ctrl_div.std():.3f}")
    print(f"  Mann-Whitney U: stat={stat_d:.2f}, p={pval_d:.4f}")

# ── Step 6: FigX – Clonal expansion visualization ───────────────────────────

print("[6/7] Plotting FigX: clonal expansion ...")
fig = plt.figure(figsize=(16, 12))

# Panel A: UMAP of immune cells colored by clonal expansion
ax1 = fig.add_subplot(2, 2, 1)
sc.pl.umap(
    adata_imm,
    color="clonal_expansion",
    ax=ax1,
    title="Clonal expansion (T/B/Plasma cells)",
    show=False,
    frameon=False,
)

# Panel B: UMAP split by group
ax2 = fig.add_subplot(2, 2, 2)
sc.pl.umap(
    adata_imm,
    color="group",
    ax=ax2,
    title="Group (BA vs Control)",
    show=False,
    frameon=False,
)

# Panel C: Boxplot of % expanded per sample, by group
ax3 = fig.add_subplot(2, 2, 3)
box_data = [ba_pct.values, ctrl_pct.values] if len(ba_pct) > 0 and len(ctrl_pct) > 0 else []
bp = ax3.boxplot(box_data, tick_labels=["BA", "Control"], patch_artist=True)
for patch, color in zip(bp["boxes"], ["#d62728", "#1f77b4"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.5)
# Overlay individual points
for i, (vals, color) in enumerate(zip(box_data, ["#d62728", "#1f77b4"])):
    jitter = np.random.default_rng(42).normal(0, 0.04, len(vals))
    ax3.scatter(np.full_like(vals, i + 1) + jitter, vals, c=color, alpha=0.7, s=30, zorder=5)
ax3.set_ylabel("% Expanded (clone size > 1)")
ax3.set_title(f"Clonal expansion by group\n(MWU p={pval:.4f})" if len(ba_pct) > 0 else "Clonal expansion by group")

# Panel D: Boxplot of Shannon entropy per sample
ax4 = fig.add_subplot(2, 2, 4)
if div_df is not None and len(ba_div) > 0 and len(ctrl_div) > 0:
    box_data_div = [ba_div.values, ctrl_div.values]
    bp2 = ax4.boxplot(box_data_div, tick_labels=["BA", "Control"], patch_artist=True)
    for patch, color in zip(bp2["boxes"], ["#d62728", "#1f77b4"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    for i, (vals, color) in enumerate(zip(box_data_div, ["#d62728", "#1f77b4"])):
        jitter = np.random.default_rng(42).normal(0, 0.04, len(vals))
        ax4.scatter(np.full_like(vals, i + 1) + jitter, vals, c=color, alpha=0.7, s=30, zorder=5)
    ax4.set_ylabel("Normalized Shannon entropy")
    ax4.set_title(f"Clonotype diversity by group\n(MWU p={pval_d:.4f})" if not np.isnan(pval_d) else "Clonotype diversity")
else:
    ax4.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax4.transAxes)

fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "FigX_clonal_expansion.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/FigX_clonal_expansion.png")

# ── Step 7: FigY – V(D)J gene usage ─────────────────────────────────────────

print("[7/7] Plotting FigY: V(D)J gene usage ...")

# Extract V gene calls per cell from AIRR data
v_calls_per_cell = adata_imm.obsm["airr"]["v_call"]  # awkward array: list of V calls per cell
groups = adata_imm.obs["group"].values
sample_letters = adata_imm.obs["sample_letter"].values

# Count V gene usage by group
v_counts_ba = Counter()
v_counts_ctrl = Counter()
for i in range(len(adata_imm)):
    grp = groups[i]
    v_calls = v_calls_per_cell[i]
    target = v_counts_ba if grp == "BA" else v_counts_ctrl
    for vc in v_calls:
        vc_str = str(vc)
        if vc_str and vc_str not in ("None", "nan", ""):
            target[vc_str] += 1

# Get top V genes across groups
all_top = set([g for g, _ in v_counts_ba.most_common(20)] + [g for g, _ in v_counts_ctrl.most_common(20)])
v_gene_list = sorted(all_top, key=lambda g: -v_counts_ba.get(g, 0) - v_counts_ctrl.get(g, 0))[:20]

# Build a frequency matrix (normalize per group)
ba_total = sum(v_counts_ba.values())
ctrl_total = sum(v_counts_ctrl.values())
freq_data = []
for vg in v_gene_list:
    freq_data.append({
        "V_gene": vg,
        "BA": v_counts_ba.get(vg, 0) / ba_total * 100 if ba_total > 0 else 0,
        "Control": v_counts_ctrl.get(vg, 0) / ctrl_total * 100 if ctrl_total > 0 else 0,
    })
freq_df = pd.DataFrame(freq_data).set_index("V_gene")

# Plot
fig2, axes2 = plt.subplots(1, 2, figsize=(16, 8))

# Panel A: Grouped bar chart comparing BA vs Control
ax_a = axes2[0]
x = np.arange(len(freq_df))
w = 0.35
ax_a.bar(x - w/2, freq_df["BA"], w, label="BA", color="#d62728", alpha=0.8, edgecolor="white")
ax_a.bar(x + w/2, freq_df["Control"], w, label="Control", color="#1f77b4", alpha=0.8, edgecolor="white")
ax_a.set_xticks(x)
ax_a.set_xticklabels(freq_df.index, rotation=45, ha="right", fontsize=8)
ax_a.set_ylabel("Frequency (%)")
ax_a.set_title("Top V gene usage: BA vs Control")
ax_a.legend()

# Panel B: Heatmap by sample
sample_letters_sorted = sorted(sample_groups.keys())
sample_freqs = {}
for sl in sample_letters_sorted:
    sl_mask = sample_letters == sl
    if not sl_mask.any():
        sample_freqs[sl] = pd.Series(0, index=v_gene_list)
        continue
    counts = Counter()
    sl_indices = np.where(sl_mask)[0]
    for idx in sl_indices:
        for vc in v_calls_per_cell[idx]:
            vc_str = str(vc)
            if vc_str and vc_str not in ("None", "nan", ""):
                counts[vc_str] += 1
    total = sum(counts.values())
    if total > 0:
        sample_freqs[sl] = pd.Series({vg: counts.get(vg, 0) / total * 100 for vg in v_gene_list})
    else:
        sample_freqs[sl] = pd.Series(0, index=v_gene_list)

heatmap_data = pd.DataFrame(sample_freqs).fillna(0)
ax_b = axes2[1]
im = ax_b.imshow(heatmap_data.values, aspect="auto", cmap="YlOrRd")
ax_b.set_xticks(range(len(sample_letters_sorted)))
ax_b.set_xticklabels(sample_letters_sorted, fontsize=9)
ax_b.set_yticks(range(len(v_gene_list)))
ax_b.set_yticklabels(v_gene_list, fontsize=7)
ax_b.set_title("V gene frequency (%) by sample")
# Add group labels
for i, sl in enumerate(sample_letters_sorted):
    color = "#d62728" if sample_groups[sl] == "BA" else "#1f77b4"
    ax_b.annotate(sample_groups[sl], (i, -1.2), ha="center", fontsize=6, color=color,
                   xycoords="data", annotation_clip=False)
cbar = fig2.colorbar(im, ax=ax_b, shrink=0.8)
cbar.set_label("Frequency (%)")

fig2.tight_layout()
fig2.savefig(os.path.join(FIGURES, "FigY_VDJ_usage.png"), dpi=300)
plt.close(fig2)
print("  Saved -> results/figures/FigY_VDJ_usage.png")

# ── Save summary tables ─────────────────────────────────────────────────────

print("\n[Save] Writing summary tables ...")

# Combine expansion and diversity stats
summary = exp_summary.copy()
div_col = "normalized_shannon_entropy"
summary["shannon_entropy"] = summary["sample_id"].map(
    lambda x: div_df.loc[x, div_col] if x in div_df.index else np.nan
)

summary.to_csv(os.path.join(TABLES, "TCR_BCR_analysis_summary.csv"), index=False)
print("  Saved -> results/tables/TCR_BCR_analysis_summary.csv")

# Save V gene frequency table
freq_df.to_csv(os.path.join(TABLES, "VDJ_vgene_frequency_by_group.csv"))
print("  Saved -> results/tables/VDJ_vgene_frequency_by_group.csv")

print("\nDone.")
print(f"Cells with VDJ data: {adata_imm.n_obs}")
print(f"Clonotypes: {n_clonotypes}")
print(f"Summary:\n{summary.to_string()}")
