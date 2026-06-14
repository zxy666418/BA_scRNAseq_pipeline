# BA scRNA-seq Analysis Pipeline

Analysis pipeline for "Integrative Single-Cell and Bulk Transcriptomic Analysis Reveals Interferon-Driven Pro-Inflammatory Fibroblast Activation and a Fibrosis-Associated Gene Signature with Diagnostic Potential in Biliary Atresia."

## Requirements

- Python 3.10+
- scanpy, celltypist, liana+, scirpy, decoupler
- gseapy, scipy, numpy, pandas, scikit-learn, statsmodels
- matplotlib, anndata

## Data

- **GSE176189**: scRNA-seq + scVDJ-seq (12 liver biopsies: 9 BA, 3 choledochal cyst controls)
- **GSE46960**: Bulk microarray validation cohort (64 BA vs 14 diseased controls, GPL6244)
- **GSE15235**: Bulk microarray validation cohort (47 BA biopsies, molecular subtypes, GPL570)

All datasets are publicly available from [GEO](https://www.ncbi.nlm.nih.gov/geo/).

## Scripts

Scripts should be run in numerical order (01–07).

| Script | Description |
|--------|-------------|
| `01_QC_and_merge.py` | Parse GEO metadata, read 10x scRNA-seq data from 12 samples, concatenate, QC filtering (>=200 genes, <20% MT), output QC violin plot and merged AnnData. |
| `02_clustering_annotation.py` | Library-size normalization, CellTypist annotation (Healthy Human Liver model), HVG selection, PCA, UMAP, Leiden clustering. Output cell-type UMAP, per-sample UMAP, and cell proportion plots. |
| `03_DEG_and_enrichment.py` | Differential expression (Wilcoxon test) in fibroblasts and cholangiocytes (BA vs Control). Volcano plots with greedy label de-overlap. KEGG/GO enrichment via GSEApy enrichr. |
| `04_cell_communication.py` | LIANA+ multi-method ligand-receptor analysis with consensus scoring (CellPhoneDB, SingleCellSignalR, NATMI, Connectome, Log2FC). Heatmap of fibroblast-cholangiocyte interactions and dotplot of key fibrosis signaling axes. |
| `04_5_immune_repertoire.py` | TCR/BCR immune repertoire analysis using Scirpy. Clonal expansion, Shannon entropy diversity, and V(D)J gene usage comparison between BA and Control. |
| `05_TF_trajectory.py` | **Part A:** TF activity inference with decoupleR ULM + CollecTRI regulon network. **Part B:** Cholangiocyte diffusion pseudotime (DPT) trajectory analysis with Mann-Whitney U comparison. |
| `06_external_validation.py` | External validation in GSE46960. 34-gene panel evaluated via Mann-Whitney U tests, boxplots, and logistic regression ROC with 5-fold stratified cross-validation. |
| `07_external_validation1.py` | External validation in GSE15235. Same gene panel tested for discrimination of fibrosis-dominant vs inflammation-dominant BA molecular subtypes. |
## Output Structure

```
results/
  figures/          # All generated figures (PNG)
  tables/           # All result tables (CSV)
  GSE176189_combined_raw.h5ad
  GSE176189_processed.h5ad
```

## License

This project is shared for academic reproducibility. All data from GEO remain subject to their original access policies.
