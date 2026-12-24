# PD-DA-Annotation-Robustness

Analysis source for assessing how marker selection and classification algorithms affect dopaminergic annotation in Parkinson's disease. Configuration A includes TH, SLC6A3, DDC and SLC18A2. Configuration B excludes these genes before retraining. The primary statistic is the PD-minus-control difference in donor-level changes (B minus A), in percentage points.

## Scope

Source code only. Acquire inputs separately under the terms of each provider. No manuscript, supplementary documents, input matrices, donor records, fitted models, results or figures are distributed here. Some scripts contain analysis settings and labels for plots. This export has not undergone an end-to-end rerun on a new machine.

## Inputs

Use the original file names specified in the readers. Start from the repository root with these subdirectories under work/data.

- reference — [GSE178265](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178265)
- discovery — [GSE243639](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243639)
- external — [GSE329625](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE329625)
- boundary — [GSE157783](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157783)
- MultiRegion_PD_subsampled.h5ad — [CELLxGENE](https://cellxgene.cziscience.com/e/5fa72b3e-999e-4560-a105-391d109574da.cxg/) atlas file used in steps 19 and 50. See [associated preprint](https://doi.org/10.64898/2026.03.05.709922).
- Additional resources include HGNC gene definitions and platform-specific feature lists. The exploratory modules also use external resources including [PXD037684](https://proteomecentral.proteomexchange.org/ui?pxid=PXD037684) and L1000FWD.

## Running the analysis

Use an isolated working directory. Scripts write intermediate files and may replace existing outputs. Python 3.12 with numpy, scipy, pandas, h5py, anndata, statsmodels, scikit-learn, openpyxl and matplotlib is recommended. The R analyses used R 4.6.2, Matrix, SingleCellExperiment, SingleR 2.16.0, Seurat 6.0.1, scmap 1.36.0 and randomForest 4.7-1.2. Exploratory work additionally uses edgeR, limma, scTenifoldKnk and scTenifoldNet. Inspect script imports for task-specific dependencies.

With python and Rscript on PATH, review work/reproduce_from_downloaded.ps1 for the core command sequence and parameter settings. Run it from the repository root in PowerShell after preparing all required inputs. It is a starting point for replication, not a data downloader or an installer. Some intermediate resources require manual preparation. Run exploratory branches separately. File numbers identify stages and do not imply that every script must be run in numeric order.

## Analysis map

- 01–16: reference features, models, discovery and external applications. The primary protein-coding model uses alpha 0.0001 and 3,000 background genes.
- 17–25: direct score controls, model retraining, composition, depth and Multiome analyses.
- 26_export_R_inputs, 27_singler, 28_seurat, 37–40 and 47: comparator inputs, label transfer, random forests and equivalence tests.
- 18, 29_make_workflow, 41, 44, 49 and 50: core graphics, including agreement and UMAP panels.
- 43, 48 and 51–53: supporting summaries, marker detection, donor agreement and recall with HC3 sensitivity analysis. Install statsmodels to enable regression output.
- Donor signatures, proteomics, virtual perturbation and drug-connectivity scripts are exploratory.

Manuscript-generation scripts are excluded. The original atlas cache paths have been replaced with repository-relative paths. R uses its configured library paths.


## Donor-nested validation and Figure 2

Run these additional steps from the repository root after the core workflow. They are not part of the PowerShell runner. Use a separate working copy if you need to preserve earlier figures.

Prerequisites: the DA and non-DA reference H5AD files and hgnc_complete_set.txt in work/data/reference, reference_gene_stats.npz, discovery_genes.npy, external_genes.npy and pc_reference_design.npz in work/results, plus the original eight oof_fold files and metrics.json in work/models/pc_a1e-4_conv.

    python work/54_nested_reference_validation.py
    python work/55_nested_reference_figure.py
    python work/56_fold7_quality_audit.py

- 54 rebuilds the candidate pool for each outer training set. Inner folds use that pool, reselect the 3,000 features and tune alpha separately for A and B. This evaluates neuron labels in reference donors. It does not refit the production models for downstream analyses. The script reuses existing fold checkpoints in work/models/nested_reference_validation_v1. Use a fresh model output directory after changing inputs or settings.
- 55 computes the original, fixed-alpha and nested metrics from held-out predictions. It writes comparison tables under work/results/nested_validation and regenerates Figure 2 (FigPC1_reference_oof.png) and Figure S3 under work/results/figures. Run 55 after 13 because both write the same main figure filename. AUPRC is reported as average precision.
- 56 compares the seventh held-out donor (zero-based fold 6) with the others using reference counts and metadata. It reads donor order from the local reference statistics. Keep donor-level CSV, JSON and console output local.

Use only trusted, locally generated NumPy intermediates. No validation checkpoints, individual-level records or generated graphics are included.
