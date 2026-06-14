"""
03_DEG_and_enrichment.py
Differential expression (BA vs Control) in fibroblasts and cholangiocytes.
Volcano plots, KEGG/GO enrichment via GSEApy enrichr.
Input:  results/GSE176189_combined_raw.h5ad  (all genes for DEG)
        results/GSE176189_processed.h5ad     (cell_type labels)
Output: results/tables/DEG_fibroblasts_BA_vs_Control.csv
        results/tables/DEG_cholangiocytes_BA_vs_Control.csv
        results/figures/Fig2A_volcano_fibroblasts.png
        results/figures/Fig2B_enrichment_fibroblasts.png
        results/figures/Fig2C_volcano_cholangiocytes.png
"""

import os
import scanpy as sc
import gseapy as gp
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

# Pro-fibrotic / fibrosis-related markers for highlighting in volcano
PROFIBROTIC = [
    "COL1A1", "COL1A2", "ACTA2", "TGFB1", "TIMP1",
    "LOXL1", "SFRP4", "C1QTNF5", "PLOD1", "EDIL3", "LGALS4",
]

# ── Load data ────────────────────────────────────────────────────────────────

print("[1/5] Loading data ...")
adata_raw = sc.read(os.path.join(RESULTS, "GSE176189_combined_raw.h5ad"))
adata_proc = sc.read(os.path.join(RESULTS, "GSE176189_processed.h5ad"))
adata_raw.obs["cell_type"] = adata_proc.obs["cell_type"].values
print(f"  {adata_raw.n_obs} cells, {adata_raw.n_vars} genes")

# Normalize full gene set for DEG
sc.pp.normalize_total(adata_raw, target_sum=1e4)
sc.pp.log1p(adata_raw)


def run_degs(adata, cell_mask, label):
    """Subset, run rank_genes_groups, return (all_genes_df, sig_degs_df, subset_adata)."""
    sub = adata[cell_mask].copy()
    groups = sub.obs["group"].value_counts()
    if groups.get("BA", 0) < 3 or groups.get("Control", 0) < 3:
        print(f"  WARNING: {label} has insufficient cells per group: {dict(groups)}")
        return None, None, sub

    print(f"  {label}: {sub.n_obs} cells ({dict(groups)})")

    sc.tl.rank_genes_groups(
        sub,
        groupby="group",
        groups=["BA"],
        reference="Control",
        method="wilcoxon",
    )
    degs_all = sc.get.rank_genes_groups_df(sub, group="BA")
    degs_sig = (
        degs_all[degs_all["pvals_adj"] < 0.05]
        .sort_values("logfoldchanges", ascending=False)
    )
    print(f"    {len(degs_sig)} DEGs (p_adj < 0.05) / {len(degs_all)} total tested")
    return degs_all, degs_sig, sub


def _deoverlap_labels(ax, points, min_gap_pts, x_span):
    """Greedy de-overlap: sort by y, push apart if closer than min_gap_pts.
    Returns list of (x, y_adjusted, gene_name, orig_x, orig_y, color, weight)."""
    pts_sorted = sorted(points, key=lambda p: p[1])  # sort by y
    adjusted = []
    for i, (px, py, name, color, weight) in enumerate(pts_sorted):
        ay = py
        for prev in adjusted:
            prev_ay = prev[1]
            if abs(ay - prev_ay) < min_gap_pts:
                ay = prev_ay + min_gap_pts
                # also nudge x if labels would overlap on the same gene
                if abs(px - prev[0]) < x_span:
                    ay = max(ay, prev_ay + min_gap_pts)
        adjusted.append((px, ay, name, px, py, color, weight))

    # Second pass: push back downward if within data range to avoid runaway labels
    y_max = max(p[4] for p in adjusted)  # max original y
    for p in adjusted:
        if p[1] > y_max * 1.25:
            # clamp to a tighter bound and add connector
            pass
    return adjusted


def volcano_plot(degs_all, title, outpath, highlight_genes=None):
    """Volcano plot using all tested genes; highlight significant & pro-fibrotic."""
    if degs_all is None or len(degs_all) == 0:
        print(f"  No genes to plot for {title}")
        return

    fig, ax = plt.subplots(figsize=(8, 7))

    x = degs_all["logfoldchanges"].values
    y = -np.log10(degs_all["pvals_adj"].values)
    names = degs_all["names"].values
    sig_mask = degs_all["pvals_adj"].values < 0.05

    # Non-significant as light gray
    ax.scatter(
        x[~sig_mask], y[~sig_mask],
        c="#e8e8e8", s=1, alpha=0.4, edgecolors="none", rasterized=True,
    )
    # Significant genes
    ax.scatter(
        x[sig_mask], y[sig_mask],
        c="lightgray", s=2, alpha=0.7, edgecolors="none", rasterized=True,
        label=f"DEGs (n={sig_mask.sum()})",
    )

    # Highlight pro-fibrotic / marker genes
    if highlight_genes:
        h_mask = np.isin(names, highlight_genes)
        if h_mask.any():
            ax.scatter(
                x[h_mask], y[h_mask],
                c="#888888", s=22, edgecolors="white", linewidth=0.3,
                zorder=5,
                label="Lit. fibrosis markers (not sig. in scRNA-seq)",
            )

    # ── Collect all label points and de-overlap ───────────────────────────
    y_range = y.max() - y.min()
    min_gap = y_range * 0.04  # 4% of y range as minimum vertical gap
    x_span = (x.max() - x.min()) * 0.03

    label_points = []

    if highlight_genes:
        for i in np.where(np.isin(names, highlight_genes))[0]:
            label_points.append((x[i], y[i], names[i], "#888888", "bold"))

    top10 = degs_all.nsmallest(10, "pvals_adj")
    for _, row in top10.iterrows():
        if highlight_genes and row["names"] in highlight_genes:
            continue
        label_points.append(
            (row["logfoldchanges"], -np.log10(row["pvals_adj"]),
             row["names"], "black", "normal")
        )

    adjusted = _deoverlap_labels(ax, label_points, min_gap, x_span)

    for px, ay, name, ox, oy, color, weight in adjusted:
        # Connector line if adjusted position differs significantly
        if abs(ay - oy) > min_gap * 0.3:
            ax.plot([ox, px + (ox - px) * 0.15], [oy, ay],
                    color=color, linewidth=0.3, alpha=0.4, zorder=4)
        ax.annotate(
            name,
            (px, ay),
            fontsize=5.5, fontweight=weight, color=color,
            xytext=(4, 0), textcoords="offset points",
            zorder=6,
        )

    ax.axhline(-np.log10(0.05), color="gray", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.5, alpha=0.6)

    ax.set_xlabel("Log2 fold change (BA vs Control)")
    ax.set_ylabel("$-$log$_{10}$(adjusted p-value)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.8)

    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"  Saved -> {outpath}")


def enrichment_plot(degs, title, outpath):
    """KEGG + GO_BP enrichment via GSEApy enrichr, horizontal bar plot."""
    if degs is None or len(degs) == 0:
        print(f"  No DEGs for enrichment: {title}")
        return

    # Use upregulated genes (BA > Control) for enrichment
    up_genes = degs[degs["logfoldchanges"] > 0]["names"].tolist()
    if len(up_genes) < 5:
        print(f"  Too few upregulated genes ({len(up_genes)}) for enrichment: {title}")
        return

    print(f"    Enrichr input: {len(up_genes)} upregulated genes")
    gene_sets = ["KEGG_2021_Human", "GO_Biological_Process_2021"]
    try:
        enr = gp.enrichr(gene_list=up_genes, gene_sets=gene_sets, organism="human")
    except Exception as e:
        print(f"    Enrichr failed: {e}")
        return

    results = enr.results.copy()
    if results.empty:
        print("    Enrichr returned no results")
        return

    # Sort by adjusted p-value, keep significant (p_adj < 0.05)
    results["-log10_padj"] = -np.log10(results["Adjusted P-value"].values)
    results = results.sort_values("Adjusted P-value")

    kegg = results[results["Gene_set"] == "KEGG_2021_Human"].head(10)
    gobp = results[results["Gene_set"] == "GO_Biological_Process_2021"].head(10)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, df, lbl in zip(axes, [kegg, gobp], ["KEGG", "GO Biological Process"]):
        if df.empty:
            ax.text(0.5, 0.5, "No significant terms", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="gray")
            ax.set_title(lbl)
            continue

        # Truncate long term names
        terms = [t[:80] + ("..." if len(t) > 80 else "") for t in df["Term"].values[::-1]]
        vals = df["-log10_padj"].values[::-1]
        pvals = df["Adjusted P-value"].values[::-1]

        colors = plt.cm.viridis_r(np.linspace(0.2, 0.8, len(terms)))
        ax.barh(range(len(terms)), vals, color=colors, edgecolor="white", linewidth=0.3)
        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels(terms, fontsize=7)
        ax.set_xlabel("−log10(adjusted p-value)")
        ax.set_title(f"{lbl} (top 10)")
        ax.axvline(-np.log10(0.05), color="gray", linestyle="--", linewidth=0.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)
    print(f"  Saved -> {outpath}")


# ── Fibroblast DEG ───────────────────────────────────────────────────────────

print("[2/5] Fibroblast DEG analysis ...")
fibro_mask = adata_raw.obs["cell_type"].str.contains(
    "Fibroblast|Hepatic Stellate|Mesenchymal", case=False, na=False
)
degs_all_fibro, degs_sig_fibro, adata_fibro = run_degs(
    adata_raw, fibro_mask, "Fibroblasts"
)
if degs_sig_fibro is not None:
    degs_sig_fibro.to_csv(
        os.path.join(TABLES, "DEG_fibroblasts_BA_vs_Control.csv"), index=False
    )
    print(f"  Table saved -> results/tables/DEG_fibroblasts_BA_vs_Control.csv")

# ── Fig2A: Fibroblast volcano ────────────────────────────────────────────────

print("[3/5] Fig2A: fibroblast volcano ...")
volcano_plot(
    degs_all_fibro,
    "Fibroblasts: BA vs Control",
    os.path.join(FIGURES, "Fig2A_volcano_fibroblasts.png"),
    highlight_genes=PROFIBROTIC,
)

# ── Fig2B: Fibroblast enrichment ─────────────────────────────────────────────

print("[4/5] Fig2B: fibroblast enrichment ...")
enrichment_plot(
    degs_sig_fibro,
    "Fibroblast enrichment: BA vs Control",
    os.path.join(FIGURES, "Fig2B_enrichment_fibroblasts.png"),
)

# ── Cholangiocyte DEG & Fig2C ────────────────────────────────────────────────

print("[5/5] Cholangiocyte DEG analysis and volcano ...")
chola_mask = adata_raw.obs["cell_type"].str.contains(
    "Cholangiocyte|Biliary", case=False, na=False
)
degs_all_chola, degs_sig_chola, adata_chola = run_degs(
    adata_raw, chola_mask, "Cholangiocytes"
)
if degs_sig_chola is not None:
    degs_sig_chola.to_csv(
        os.path.join(TABLES, "DEG_cholangiocytes_BA_vs_Control.csv"), index=False
    )
    print(f"  Table saved -> results/tables/DEG_cholangiocytes_BA_vs_Control.csv")

volcano_plot(
    degs_all_chola,
    "Cholangiocytes: BA vs Control",
    os.path.join(FIGURES, "Fig2C_volcano_cholangiocytes.png"),
    highlight_genes=PROFIBROTIC,
)

print("\nDone.")
