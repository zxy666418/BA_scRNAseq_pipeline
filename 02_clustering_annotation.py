"""
02_clustering_annotation.py
Normalization, CellTypist annotation, HVG, PCA, UMAP, Leiden clustering.
Input:  results/GSE176189_combined_raw.h5ad
Output: results/figures/Fig1B_UMAP_celltype.png
        results/figures/Fig1C_UMAP_group.png
        results/figures/Fig1D_cell_proportions.png
        results/GSE176189_processed.h5ad
"""

import os
import scanpy as sc
import celltypist
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

matplotlib.rcParams.update({"font.size": 12, "figure.dpi": 300})
sc.settings.verbosity = 2

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)

# ── Step 1: Load ─────────────────────────────────────────────────────────────

print("[1/6] Loading combined raw data ...")
adata = sc.read(os.path.join(RESULTS, "GSE176189_combined_raw.h5ad"))
print(f"  {adata.n_obs} cells, {adata.n_vars} genes")

# ── Step 2: Normalize (all genes), then CellTypist ───────────────────────────

print("[2/6] Normalization and CellTypist annotation ...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

celltypist.models.download_models(model="Healthy_Human_Liver.pkl")
predictions = celltypist.annotate(
    adata,
    model="Healthy_Human_Liver.pkl",
    majority_voting=True,
)
adata.obs["cell_type"] = predictions.predicted_labels["majority_voting"].values
print(f"  {adata.obs['cell_type'].nunique()} cell types detected")

# ── Step 3: HVG, dimensionality reduction, clustering ────────────────────────

print("[3/6] HVG selection and dimensionality reduction ...")
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
adata = adata[:, adata.var.highly_variable].copy()
print(f"  {adata.n_vars} highly variable genes retained")

sc.tl.pca(adata, svd_solver="arpack")
sc.pp.neighbors(adata, n_pcs=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=0.8)
print(f"  {adata.obs['leiden'].nunique()} Leiden clusters")

# ── Step 4: Fig1B – UMAP by cell_type ────────────────────────────────────────

print("[4/6] Plotting Fig1B: UMAP by cell type ...")
fig, ax = plt.subplots(figsize=(10, 8))
sc.pl.umap(
    adata,
    color="cell_type",
    ax=ax,
    legend_loc="right margin",
    frameon=False,
    title="Cell types (CellTypist)",
    show=False,
)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "Fig1B_UMAP_celltype.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/Fig1B_UMAP_celltype.png")

# ── Step 5: Fig1C – UMAP by group (split panels) ─────────────────────────────

print("[5/6] Plotting Fig1C: UMAP by group ...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, grp in zip(axes, ["BA", "Control"]):
    sc.pl.umap(
        adata,
        color="group",
        groups=[grp],
        ax=ax,
        legend_loc=None,
        frameon=False,
        title=grp,
        show=False,
        na_color="#eeeeee",
        na_in_legend=False,
    )
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "Fig1C_UMAP_group.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/Fig1C_UMAP_group.png")

# ── Step 5b: FigS1 – Per-sample UMAP (supplementary: batch effect check) ────

print("[5b/6] Plotting FigS1: per-sample UMAP ...")
n_samples = adata.obs["sample_id"].nunique()
sample_ids = sorted(adata.obs["sample_id"].unique())
n_cols = 4
n_rows = int(np.ceil(n_samples / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
axes = axes.flatten()

for i, sid in enumerate(sample_ids):
    mask = adata.obs["sample_id"] == sid
    group = adata.obs.loc[mask, "group"].iloc[0]
    ax = axes[i]
    # Background: all cells in grey
    ax.scatter(
        adata.obsm["X_umap"][:, 0], adata.obsm["X_umap"][:, 1],
        c="#e8e8e8", s=0.5, rasterized=True,
    )
    ax.scatter(
        adata.obsm["X_umap"][mask, 0], adata.obsm["X_umap"][mask, 1],
        c="#d62728" if group == "BA" else "#1f77b4", s=3, alpha=0.8,
        rasterized=True,
    )
    ax.set_title(f"{sid} ({group})", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Per-sample UMAP (batch effect check)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "FigS1_per_sample_UMAP.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/FigS1_per_sample_UMAP.png")

# ── Step 6: Fig1D – Cell-type proportions per sample ─────────────────────────

print("[6/6] Plotting Fig1D: cell type proportions ...")
prop_df = pd.crosstab(adata.obs["sample_id"], adata.obs["cell_type"], normalize="index")
sample_info = adata.obs[["sample_id", "group"]].drop_duplicates().set_index("sample_id")
sample_order = sample_info.sort_values("group").index.tolist()
prop_df = prop_df.loc[sample_order]

n_types = prop_df.shape[1]
cmap = plt.cm.tab20 if n_types <= 20 else plt.cm.tab20b
colors = [cmap(i % 20) for i in range(n_types)]

fig, ax = plt.subplots(figsize=(14, 6))
bottom = np.zeros(len(prop_df))
for i, ct in enumerate(prop_df.columns):
    ax.bar(
        prop_df.index,
        prop_df[ct],
        bottom=bottom,
        color=colors[i],
        label=ct,
        edgecolor="white",
        linewidth=0.3,
    )
    bottom += prop_df[ct].values

ba_count = (sample_info.loc[prop_df.index, "group"] == "BA").sum()
ax.axvline(x=ba_count - 0.5, color="black", linewidth=1.5, linestyle="--")

ax.set_ylabel("Proportion")
ax.set_xlabel("Sample")
ax.set_title("Cell-type composition per sample")
ax.set_xticklabels(prop_df.index, rotation=45, ha="right", fontsize=8)

ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks([(ba_count - 1) / 2, ba_count + (len(prop_df) - ba_count - 1) / 2])
ax2.set_xticklabels(["BA", "Control"], fontsize=12, fontweight="bold")
ax2.tick_params(length=0)

ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "Fig1D_cell_proportions.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/Fig1D_cell_proportions.png")

# ── Save ─────────────────────────────────────────────────────────────────────

print("\n[Save] Writing processed AnnData ...")
adata.write(os.path.join(RESULTS, "GSE176189_processed.h5ad"), compression="gzip")
print("  Saved -> results/GSE176189_processed.h5ad")

print("\nDone.")
print(f"Final: {adata.n_obs} cells, {adata.n_vars} genes")
print(f"Clusters: {adata.obs['leiden'].nunique()}")
print(f"Cell types: {adata.obs['cell_type'].nunique()}")
print(adata.obs["cell_type"].value_counts())
