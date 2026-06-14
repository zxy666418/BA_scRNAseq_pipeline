"""
01_QC_and_merge.py
Read GSE176189 10x scRNA-seq data, merge 12 samples, QC filtering.
Input:  data/GSE176189/   (12 CELL_filtered_feature_bc_matrix folders)
       data/GSE176189_metadata/GSE176189_series_matrix.txt.gz
Output: results/figures/Fig1A_QC_violin.png
       results/GSE176189_combined_raw.h5ad
"""

import gzip
import re
import os
import glob
import anndata
import matplotlib.pyplot as plt
import scanpy as sc

sc.settings.verbosity = 2

# ── Step 1: Parse series matrix, build {GSM_ID: group} mapping ──────────────

print("[1/5] Parsing series matrix metadata ...")
with gzip.open("data/GSE176189_metadata/GSE176189_series_matrix.txt.gz", "rt", encoding="utf-8") as f:
    content = f.read()

lines = content.split("\n")

# Extract !Sample_geo_accession → ordered list of GSM IDs
gsm_ids = []
for line in lines:
    if line.startswith("!Sample_geo_accession"):
        gsm_ids = re.findall(r'"([^"]*)"', line)
        break

# Extract !Sample_characteristics_ch1 (diagnosis line) → ordered disease labels
diagnoses = []
for line in lines:
    if line.startswith("!Sample_characteristics_ch1") and "diagnosis" in line:
        diagnoses = re.findall(r'"([^"]*)"', line)
        break

# Build mapping: only keep CELL samples (those with a CELL folder on disk)
cell_folders = sorted(glob.glob("data/GSE176189/*CELL_filtered_feature_bc_matrix"))
expected_gsms = set(os.path.basename(f).split("_")[0] for f in cell_folders)

mapping = {}
for gsm_id, diag in zip(gsm_ids, diagnoses):
    if gsm_id not in expected_gsms:
        continue
    if "biliary atresia" in diag.lower():
        mapping[gsm_id] = "BA"
    elif "choledochal cyst" in diag.lower():
        mapping[gsm_id] = "Control"
    else:
        raise ValueError(f"Unexpected diagnosis for {gsm_id}: {diag}")

print(f"  Found {len(mapping)} CELL samples: "
      f"{sum(v == 'BA' for v in mapping.values())} BA, "
      f"{sum(v == 'Control' for v in mapping.values())} Control")

# ── Step 2: Read 10x data per sample ────────────────────────────────────────

print("[2/5] Reading 10x data for each sample ...")
adatas = []
for folder in cell_folders:
    gsm_id = os.path.basename(folder).split("_")[0]
    group = mapping[gsm_id]
    print(f"  {gsm_id} ({group}) ...", end=" ")

    adata = sc.read_10x_mtx(folder, var_names="gene_symbols", gex_only=False)
    adata.obs["sample_id"] = gsm_id
    adata.obs["group"] = group
    adata.obs_names = [f"{gsm_id}_{bc}" for bc in adata.obs_names]
    adata.var_names_make_unique()
    adatas.append(adata)
    print(f"{adata.n_obs} cells, {adata.n_vars} genes")

# ── Step 3: Concatenate ─────────────────────────────────────────────────────

print("[3/5] Concatenating all samples ...")
adata = anndata.concat(adatas, index_unique=None)
print(f"  Combined: {adata.n_obs} cells, {adata.n_vars} genes")

# ── Step 4: QC ──────────────────────────────────────────────────────────────

print("[4/5] Calculating QC metrics and filtering ...")
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(
    adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
)

n_before = adata.n_obs
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
adata = adata[adata.obs["pct_counts_mt"] < 20, :].copy()
print(f"  Cells: {n_before} → {adata.n_obs} "
      f"(removed {n_before - adata.n_obs} by QC)")

# Violin plot
print("  Generating QC violin plot ...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, metric in zip(axes, ["n_genes_by_counts", "total_counts", "pct_counts_mt"]):
    sc.pl.violin(adata, metric, groupby="sample_id", ax=ax, show=False,
                 rotation=45)
    ax.set_xlabel("")
fig.tight_layout()
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/Fig1A_QC_violin.png", dpi=300)
plt.close(fig)
print("  Saved → results/figures/Fig1A_QC_violin.png")

# ── Step 5: Save ────────────────────────────────────────────────────────────

print("[5/5] Saving merged AnnData ...")
os.makedirs("results", exist_ok=True)
adata.write("results/GSE176189_combined_raw.h5ad", compression="gzip")
print("  Saved → results/GSE176189_combined_raw.h5ad")

print("\nDone.")
print(f"Final dataset: {adata.n_obs} cells × {adata.n_vars} genes")
print(f"Sample counts:\n{adata.obs['sample_id'].value_counts()}")
print(f"Group counts:\n{adata.obs['group'].value_counts()}")
