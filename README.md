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

The report-generation and machine-specific audit scripts are excluded. The original atlas cache paths have been replaced with repository-relative paths. R uses its configured library paths.
