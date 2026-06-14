"""
05_TF_trajectory.py
Part A: TF activity inference (decoupleR + CollecTRI, alternative to pySCENIC).
Part B: Diffusion pseudotime trajectory for cholangiocytes (alternative to scVelo/CellRank).
Input:  results/GSE176189_combined_raw.h5ad  (Part A)
        results/GSE176189_processed.h5ad     (Part B)
Output: results/figures/Fig4_TF_heatmap.png
        results/figures/Fig5_trajectory.png
        results/figures/Fig5_terminal_states.png
        results/tables/pySCENIC_regulons.csv
"""

import os
import scanpy as sc
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 300})
sc.settings.verbosity = 1

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")
os.makedirs(FIGURES, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

# ============================================================================
# Part A: TF activity inference (decoupleR + CollecTRI)
# ============================================================================

print("=" * 60)
print("Part A: TF activity analysis (decoupleR + CollecTRI)")
print("=" * 60)

import decoupler as dc

# ── A1: Prepare fibroblast subset from raw data ──────────────────────────

print("\n[A1] Preparing fibroblast subset ...")
adata_raw = sc.read(os.path.join(RESULTS, "GSE176189_combined_raw.h5ad"))
adata_proc = sc.read(os.path.join(RESULTS, "GSE176189_processed.h5ad"))
adata_raw.obs["cell_type"] = adata_proc.obs["cell_type"].values
adata_raw.obs["group"] = adata_proc.obs["group"].values

fibro_mask = adata_raw.obs["cell_type"].str.contains(
    "Fibroblast|Hepatic Stellate|Mesenchymal", case=False, na=False
)
adata_fibro = adata_raw[fibro_mask].copy()
print(f"  Fibroblasts: {adata_fibro.n_obs} cells, {adata_fibro.n_vars} genes")
print(f"  BA={sum(adata_fibro.obs['group'] == 'BA')}, "
      f"Control={sum(adata_fibro.obs['group'] == 'Control')}")

# ── A2: Normalize & run decoupleR ULM on CollecTRI ───────────────────────

print("\n[A2] Normalizing and running decoupleR ULM ...")
sc.pp.normalize_total(adata_fibro, target_sum=1e4)
sc.pp.log1p(adata_fibro)

# Download CollecTRI TF regulon network (curated TF-target interactions)
print("  Downloading CollecTRI network ...")
net = dc.op.collectri(organism="human", verbose=True)
print(f"  Network: {net.shape[0]} interactions, "
      f"{net['source'].nunique()} TFs, {net['target'].nunique()} targets")

# Run Univariate Linear Model to estimate TF activities
dc.mt.ulm(adata_fibro, net, verbose=True)

# Extract TF activity matrix as a separate AnnData
acts = dc.pp.get_obsm(adata_fibro, "score_ulm")
print(f"  TF activity matrix: {acts.shape[1]} TFs x {acts.shape[0]} cells")

# ── A3: Differential TF activity BA vs Control ───────────────────────────

print("\n[A3] Differential TF activity: BA vs Control ...")
tf_results = dc.tl.rankby_group(
    acts,
    groupby="group",
    reference="Control",
    method="wilcoxon",
)
print(f"  {tf_results.shape[0]} TFs tested")
print(tf_results.head(10))

# Filter significant TFs
tf_sig = tf_results[tf_results["padj"] < 0.05].copy()
print(f"  {len(tf_sig)} significant (p_adj < 0.05)")

# Save full results
tf_results.to_csv(os.path.join(TABLES, "pySCENIC_regulons.csv"), index=False)
print(f"  Saved -> results/tables/pySCENIC_regulons.csv")

# ── A4: Fig4 – Top 20 differential TF heatmap ────────────────────────────

print("\n[A4] Plotting Fig4: TF activity heatmap ...")

# Top 20 TFs by adjusted p-value
top20_tfs = tf_results.nsmallest(20, "padj")["name"].tolist()
print(f"  Top 20 TFs: {top20_tfs[:5]}...")

# Build activity matrix: top20 TFs × all fibroblasts
act_mat_full = acts[:, top20_tfs].X
if hasattr(act_mat_full, "toarray"):
    act_mat_full = act_mat_full.toarray()

# Sort: BA first, then Control
group_order = acts.obs["group"].values
sort_idx = np.argsort(group_order)
act_mat_full = act_mat_full[sort_idx, :]
group_sorted = group_order[sort_idx]

# Z-score normalize per TF
act_mat_z = (act_mat_full - act_mat_full.mean(axis=0)) / (act_mat_full.std(axis=0) + 1e-8)

fig, ax = plt.subplots(figsize=(14, 7))
im = ax.imshow(act_mat_z.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
               interpolation="none")

# Group divider
ba_end = (group_sorted == "BA").sum()
ctrl_start = ba_end
ax.axvline(x=ba_end - 0.5, color="black", linewidth=1.5)

ax.set_yticks(range(len(top20_tfs)))
ax.set_yticklabels(top20_tfs, fontsize=8)
ax.set_xticks([])
ax.set_xlabel(f"Cells (n={acts.n_obs}; BA left, Control right)")
ax.set_title("Top 20 differential TF activities: BA vs Control\n(Z-score, CollecTRI + ULM)")

# Add group labels below x-axis
ax.text(ba_end / 2, -1.5, "BA", ha="center", fontsize=11, fontweight="bold",
        transform=ax.get_xaxis_transform())
ax.text(ba_end + (acts.n_obs - ba_end) / 2, -1.5, "Control", ha="center",
        fontsize=11, fontweight="bold", transform=ax.get_xaxis_transform())

cbar = fig.colorbar(im, ax=ax, shrink=0.5, label="Z-score")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "Fig4_TF_heatmap.png"), dpi=300)
plt.close(fig)
print("  Saved -> results/figures/Fig4_TF_heatmap.png")

print("\n  Top 10 differential TFs (BA vs Control):")
for i, (_, row) in enumerate(tf_sig.head(10).iterrows()):
    direction = "UP" if row["meanchange"] > 0 else "DOWN"
    print(f"    {i+1}. {row['name']:20s} meanΔ={row['meanchange']:+6.3f}  "
          f"p_adj={row['padj']:.2e}  [{direction}]")

# ============================================================================
# Part B: Diffusion pseudotime (cholangiocytes)
# ============================================================================

print("\n" + "=" * 60)
print("Part B: Diffusion pseudotime (cholangiocytes)")
print("=" * 60)

# ── B1: Subset cholangiocytes from processed data ────────────────────────

print("\n[B1] Preparing cholangiocyte subset ...")
chola_mask = adata_proc.obs["cell_type"].str.contains(
    "Cholangiocyte|Biliary", case=False, na=False
)
adata_chola = adata_proc[chola_mask].copy()
print(f"  Cholangiocytes: {adata_chola.n_obs} cells")
print(f"  BA={sum(adata_chola.obs['group'] == 'BA')}, "
      f"Control={sum(adata_chola.obs['group'] == 'Control')}")

# ── B2: Recompute neighbors, UMAP, Diffusion Maps, DPT ───────────────────

print("\n[B2] Recomputing neighbors, UMAP, Diffusion Maps, DPT ...")
sc.pp.neighbors(adata_chola, n_pcs=min(30, adata_chola.n_vars - 1))
sc.tl.umap(adata_chola, min_dist=0.3)

# Set root cell: use highest KRT19-expressing cell (cholangiocyte marker)
root_marker = "KRT19"
if root_marker in adata_chola.var_names:
    expr = adata_chola[:, root_marker].X
    if hasattr(expr, "toarray"):
        expr = expr.toarray().flatten()
    else:
        expr = expr.flatten()
    root_idx = int(np.argmax(expr))
else:
    root_idx = 0  # fallback
print(f"  Root cell index: {root_idx} (max {root_marker})")

adata_chola.uns["iroot"] = root_idx
sc.tl.diffmap(adata_chola)
sc.tl.dpt(adata_chola, n_branchings=0)
dpt = adata_chola.obs["dpt_pseudotime"].values
print(f"  DPT range: {dpt.min():.3f} – {dpt.max():.3f}")

# ── B3: Fig5 – Pseudotime UMAP + group comparison ────────────────────────

print("\n[B3] Plotting Fig5: trajectory ...")
fig5, axes5 = plt.subplots(2, 2, figsize=(14, 12))

# Panel A: UMAP by group
ax = axes5[0, 0]
for grp, color, lab in [("BA", "#d62728", "BA"), ("Control", "#1f77b4", "Control")]:
    mask = adata_chola.obs["group"] == grp
    ax.scatter(
        adata_chola.obsm["X_umap"][mask, 0],
        adata_chola.obsm["X_umap"][mask, 1],
        c=color, s=8, alpha=0.7, label=lab, rasterized=True,
    )
ax.set_title("Cholangiocytes by group")
ax.legend(fontsize=8, markerscale=2)
ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

# Panel B: UMAP by DPT pseudotime
ax = axes5[0, 1]
sc.pl.umap(
    adata_chola, color="dpt_pseudotime", ax=ax, show=False,
    title="Diffusion pseudotime", cmap="viridis", frameon=False,
)

# Panel C: DPT distribution by group (histogram with density)
ax = axes5[1, 0]
for grp, color, lab in [("BA", "#d62728", "BA"), ("Control", "#1f77b4", "Control")]:
    vals = adata_chola[adata_chola.obs["group"] == grp].obs["dpt_pseudotime"].values
    ax.hist(vals, bins=30, color=color, alpha=0.5, label=lab, density=True)
ax.set_xlabel("Diffusion pseudotime")
ax.set_ylabel("Density")
ax.set_title("Pseudotime distribution by group")
ax.legend(fontsize=8)

# Panel D: DC1 vs DC2 scatter (diffusion components)
ax = axes5[1, 1]
dc = adata_chola.obsm["X_diffmap"]
for grp, color, lab in [("BA", "#d62728", "BA"), ("Control", "#1f77b4", "Control")]:
    mask = adata_chola.obs["group"] == grp
    ax.scatter(dc[mask, 0], dc[mask, 1], c=color, s=8, alpha=0.7, label=lab,
               rasterized=True)
ax.set_xlabel("DC1"); ax.set_ylabel("DC2")
ax.set_title("Diffusion components (cholangiocytes)")
ax.legend(fontsize=8, markerscale=2)

fig5.tight_layout()
fig5.savefig(os.path.join(FIGURES, "Fig5_trajectory.png"), dpi=300)
plt.close(fig5)
print("  Saved -> results/figures/Fig5_trajectory.png")

# ── B4: Fig5 terminal states ─────────────────────────────────────────────

print("\n[B4] Plotting Fig5 terminal states ...")
fig5b, axes_ts = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: Root vs Terminal (top/bottom 10% DPT)
ax = axes_ts[0]
dpt = adata_chola.obs["dpt_pseudotime"].values
is_terminal = dpt >= np.percentile(dpt, 90)
is_root = dpt <= np.percentile(dpt, 10)

umap = adata_chola.obsm["X_umap"]
ax.scatter(umap[:, 0], umap[:, 1], c="#e0e0e0", s=3, alpha=0.3, rasterized=True)
ax.scatter(umap[is_root, 0], umap[is_root, 1], c="#4daf4a", s=25, alpha=0.8,
           label=f"Root (bottom 10%; n={is_root.sum()})", edgecolors="white",
           linewidth=0.3)
ax.scatter(umap[is_terminal, 0], umap[is_terminal, 1], c="#ff7f00", s=25,
           alpha=0.8, label=f"Terminal (top 10%; n={is_terminal.sum()})",
           edgecolors="white", linewidth=0.3)
ax.set_title("DPT root → terminal states (cholangiocytes)")
ax.legend(fontsize=7, markerscale=1.5)
ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")

# Panel B: Per-group pseudotime boxplot
ax = axes_ts[1]
box_data = [
    adata_chola[adata_chola.obs["group"] == "BA"].obs["dpt_pseudotime"].values,
    adata_chola[adata_chola.obs["group"] == "Control"].obs["dpt_pseudotime"].values,
]
bp = ax.boxplot(box_data, tick_labels=["BA", "Control"], patch_artist=True)
for patch, color in zip(bp["boxes"], ["#d62728", "#1f77b4"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.5)
for i, (vals, color) in enumerate(zip(box_data, ["#d62728", "#1f77b4"])):
    jitter = np.random.default_rng(42).normal(0, 0.04, len(vals))
    ax.scatter(np.full_like(vals, i + 1) + jitter, vals, c=color, alpha=0.5,
               s=15, zorder=5)
ax.set_ylabel("Diffusion pseudotime")
ax.set_title("Pseudotime by group (Cholangiocytes)")

stat_pt, p_pt = mannwhitneyu(box_data[0], box_data[1], alternative="two-sided")
ax.text(0.5, 0.95, f"MWU p={p_pt:.4f}", transform=ax.transAxes, ha="center",
        fontsize=9, fontstyle="italic")

fig5b.tight_layout()
fig5b.savefig(os.path.join(FIGURES, "Fig5_terminal_states.png"), dpi=300)
plt.close(fig5b)
print("  Saved -> results/figures/Fig5_terminal_states.png")

# ── Done ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Done.")
print(f"Part A: {len(tf_sig)} differential TFs (BA vs Control fibroblasts)")
print(f"  Method: decoupleR ULM + CollecTRI")
if len(top20_tfs) > 0:
    print(f"  Top TF: {top20_tfs[0]}")
print(f"Part B: Cholangiocyte DPT root–tip, n={adata_chola.n_obs}")
print(f"  Method: Diffusion Maps + DPT")
print(f"  DPT range: {dpt.min():.3f} – {dpt.max():.3f}")
print(f"  DPT MWU BA vs Control: p={p_pt:.4f}")
