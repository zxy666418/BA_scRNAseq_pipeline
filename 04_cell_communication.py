"""
04_cell_communication.py
LIANA+ multi-method ligand-receptor analysis on liver cell types.
Input:  results/GSE176189_processed.h5ad
Output: results/tables/LIANA_significant_LR_pairs.csv
        results/figures/Fig3A_LR_heatmap.png
        results/figures/Fig3B_LR_dotplot.png
"""

import os
import scanpy as sc
import liana as li
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 300})
sc.settings.verbosity = 1

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────────────

print("[1/5] Loading data ...")
# Load processed data for cell_type annotations
adata_proc = sc.read(os.path.join(RESULTS, "GSE176189_processed.h5ad"))
# Load raw combined data (counts) for LIANA+ input
adata = sc.read(os.path.join(RESULTS, "GSE176189_combined_raw.h5ad"))
# Transfer cell_type labels
adata.obs["cell_type"] = adata_proc.obs["cell_type"].values

# LIANA+ expects raw counts in .raw, log1p data in .X
sc.pp.normalize_total(adata, target_sum=1e4)
adata.raw = adata.copy()  # store normalized counts before log
sc.pp.log1p(adata)
print(f"  {adata.n_obs} cells, {adata.n_vars} genes")
print(f"  Cell types: {adata.obs['cell_type'].nunique()}")

# ── Run LIANA+ rank_aggregate per condition ─────────────────────────────────

print("[2/5] Running LIANA+ rank_aggregate by group (BA vs Control) ...")

li_res = li.mt.rank_aggregate.by_sample(
    adata,
    sample_key="group",
    groupby="cell_type",
    n_perms=100,
    seed=1337,
    inplace=False,
    verbose=True,
)

# Save raw results
li_res.to_csv(os.path.join(TABLES, "LIANA_all_LR_pairs.csv"), index=False)
print(f"  All LR pairs: {li_res.shape[0]} rows saved")
# Note: by_sample with sample_key='group' creates a 'group' column (BA/Control)
print(f"  Condition values: {li_res['group'].unique()}")

# ── Extract significant LR pairs ────────────────────────────────────────────

print("[3/5] Filtering significant LR pairs ...")

# Separate by condition (the 'group' column comes from by_sample sample_key)
ba_res = li_res[li_res["group"] == "BA"].copy()
ctrl_res = li_res[li_res["group"] == "Control"].copy()

# magnitude_rank = consensus rank (lower = more significant)
# cellphone_pvals = permutation p-value from CellPhoneDB method
sig_ba = ba_res[
    (ba_res["magnitude_rank"] < 0.05) | (ba_res["cellphone_pvals"] < 0.05)
].copy()
print(f"  Significant in BA: {sig_ba.shape[0]} rows "
      f"(magnitude_rank<0.05 or cellphone_pvals<0.05)")

# Focus on Fibroblast / Cholangiocyte interactions
fibro_types = ["Fibroblasts"]
chola_types = ["Cholangiocytes"]

fibro_chola_mask = (
    sig_ba["source"].isin(fibro_types)
    | sig_ba["target"].isin(fibro_types)
    | sig_ba["source"].isin(chola_types)
    | sig_ba["target"].isin(chola_types)
)
fc_res = sig_ba[fibro_chola_mask].copy()
print(f"  Fibroblast/Cholangiocyte-related: {fc_res.shape[0]} rows")

# Sort and save
fc_res = fc_res.sort_values("magnitude_rank")
fc_res.to_csv(
    os.path.join(TABLES, "LIANA_significant_LR_pairs.csv"), index=False
)
print(f"  Saved -> results/tables/LIANA_significant_LR_pairs.csv")

# ── Fig3A: Heatmap of top LR pairs ──────────────────────────────────────────

print("[4/5] Plotting Fig3A: LR heatmap ...")

# Filter to fibroblast ↔ cholangiocyte direct pairs
fibro_chola_direct = fc_res[
    (
        fc_res["source"].isin(fibro_types)
        & fc_res["target"].isin(chola_types)
    )
    | (
        fc_res["source"].isin(chola_types)
        & fc_res["target"].isin(fibro_types)
    )
].copy()

if len(fibro_chola_direct) == 0:
    print("  No direct Fibroblast-Cholangiocyte pairs, using broader set")
    fibro_chola_direct = fc_res.head(20)

# Take top 20 by magnitude_rank
top20 = fibro_chola_direct.head(20)

# Create an LR pair identifier
top20["lr_pair"] = (
    top20["ligand_complex"].astype(str)
    + "_"
    + top20["receptor_complex"].astype(str)
)

# Build a pivot: rows=LR pair, columns=direction, values=magnitude_rank
top20["direction"] = (
    top20["source"].astype(str) + " → " + top20["target"].astype(str)
)

pivot = top20.pivot_table(
    index="lr_pair",
    columns="direction",
    values="magnitude_rank",
    aggfunc="min",
)
pivot = pivot.fillna(1.0)

n_rows, n_cols = pivot.shape

fig, ax = plt.subplots(figsize=(max(8, n_cols * 1.5), max(6, n_rows * 0.4)))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)

ax.set_xticks(range(n_cols))
ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(n_rows))
ax.set_yticklabels(pivot.index, fontsize=7)
ax.set_title(
    "Top LR pairs: Fibroblast ↔ Cholangiocyte\n(magnitude_rank, BA)"
)

cbar = fig.colorbar(im, ax=ax, shrink=0.6)
cbar.set_label("Magnitude rank")

fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "Fig3A_LR_heatmap.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/Fig3A_LR_heatmap.png")

# ── Fig3B: Dotplot of key fibrosis signaling axes ────────────────────────────

print("[5/5] Plotting Fig3B: key fibrosis signaling axes dotplot ...")

# Define key fibrosis-related LR axes for liver (LIANA consensus complex names)
key_axes_pairs = [
    # TGF-beta superfamily
    ("TGFB1", "TGFBR1_TGFBR2"),
    ("TGFB1", "ACVR1B_TGFBR2"),
    ("TGFB1", "ACVR1_TGFBR1_TGFBR2"),
    ("TGFB2", "TGFBR1_TGFBR2"),
    ("TGFB3", "TGFBR1_TGFBR2"),
    ("BMP2", "BMPR1A_BMPR2"),
    ("BMP6", "ACVR2A_BMPR1A"),
    # PDGF signaling
    ("PDGFA", "PDGFRA"),
    ("PDGFB", "PDGFRA"),
    ("PDGFB", "PDGFRB"),
    ("PDGFC", "PDGFRA"),
    ("PDGFD", "PDGFRB"),
    # WNT / Frizzled
    ("WNT5A", "FZD4_LRP5"),
    ("WNT5A", "FZD5_LRP5"),
    # Collagen / ECM – Integrin complexes
    ("COL1A1", "ITGA1_ITGB1"),
    ("COL1A1", "ITGA2_ITGB1"),
    ("COL1A1", "ITGA10_ITGB1"),
    ("COL1A1", "DDR1"),
    ("COL1A1", "DDR2"),
    ("COL1A2", "ITGA1_ITGB1"),
    ("COL1A2", "ITGA2_ITGB1"),
    ("COL4A1", "ITGA1_ITGB1"),
    ("COL4A1", "ITGA2_ITGB1"),
    ("COL4A2", "ITGA1_ITGB1"),
    ("FN1", "ITGA5_ITGB1"),
    ("FN1", "ITGAV_ITGB1"),
    ("FN1", "ITGA4_ITGB1"),
    ("FN1", "ITGAV_ITGB3"),
    ("LAMA4", "ITGA6_ITGB1"),
    ("LAMB1", "ITGA6_ITGB1"),
    # Growth factors
    ("CTGF", "ITGAV_ITGB3"),
    ("CTGF", "LRP1"),
    ("IGF1", "IGF1R"),
    ("IGF2", "IGF2R"),
    ("HGF", "MET"),
    # VEGF / Angiogenesis
    ("VEGFA", "FLT1"),
    ("VEGFA", "KDR"),
    ("VEGFB", "FLT1"),
    # Notch
    ("NOTCH2", "JAG1"),
    ("JAG2", "NOTCH2"),
    # Chemokines
    ("CCL2", "ACKR1"),
    ("CCL2", "CCR2"),
    ("CXCL12", "CXCR4"),
    ("CCL5", "CCR5"),
    # Hedgehog
    ("IHH", "PTCH1"),
]

# Search for these LR pairs in the BA results
dot_data = []
for lig, rec in key_axes_pairs:
    match = ba_res[
        (ba_res["ligand_complex"] == lig)
        & (ba_res["receptor_complex"] == rec)
    ]
    if not match.empty:
        for _, row in match.iterrows():
            dot_data.append(
                {
                    "lr": f"{lig}–{rec}",
                    "source": row["source"],
                    "target": row["target"],
                    "magnitude_rank": row["magnitude_rank"],
                    "specificity_rank": row.get("specificity_rank", np.nan),
                }
            )

if dot_data:
    dot_df = pd.DataFrame(dot_data)
    # Filter to Fibroblast and Cholangiocyte as source or target
    dot_df = dot_df[
        dot_df["source"].isin(fibro_types + chola_types)
        | dot_df["target"].isin(fibro_types + chola_types)
    ]

    if len(dot_df) > 0:
        dot_df["direction"] = dot_df["source"] + " → " + dot_df["target"]

        # Aggregate to keep minimal rank per LR pair + direction
        dot_agg = (
            dot_df.groupby(["lr", "direction"])["magnitude_rank"]
            .min()
            .reset_index()
        )

        lr_pairs = sorted(dot_agg["lr"].unique())
        directions = sorted(dot_agg["direction"].unique())

        # Build matrix
        matrix = np.full((len(lr_pairs), len(directions)), np.nan)
        for _, row in dot_agg.iterrows():
            i = lr_pairs.index(row["lr"])
            j = directions.index(row["direction"])
            matrix[i, j] = row["magnitude_rank"]

        fig_h = max(5, len(lr_pairs) * 0.4)
        fig_w = max(10, len(directions) * 1.2)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # Convert rank to size: smaller rank = larger dot
        for i, lr in enumerate(lr_pairs):
            for j, d in enumerate(directions):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = plt.cm.RdBu_r(val)
                    size = max(20, (1 - val) * 120)
                    ax.scatter(
                        j, i,
                        s=size,
                        c=[color],
                        edgecolors="gray",
                        linewidth=0.3,
                        zorder=3,
                    )

        ax.set_xticks(range(len(directions)))
        ax.set_xticklabels(directions, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(lr_pairs)))
        ax.set_yticklabels(lr_pairs, fontsize=8)
        ax.set_xlim(-0.8, len(directions) - 0.2)
        ax.set_ylim(len(lr_pairs) - 0.5, -0.5)
        ax.set_title("Key fibrosis signaling axes (BA, magnitude_rank)")

        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, "Fig3B_LR_dotplot.png"), dpi=300)
        plt.close(fig)
        print(f"  Saved -> results/figures/Fig3B_LR_dotplot.png "
              f"({len(lr_pairs)} axes × {len(directions)} directions)")
    else:
        print("  No fibroblast/cholangiocyte-related key axes found for dotplot")
else:
    print("  No key axis interactions found in results")

print("\nDone.")
