$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = (Get-Command python -ErrorAction Stop).Source

$env:PYTHONIOENCODING = "utf-8"
function Run-Step([string]$script, [hashtable]$envs = @{}, [string[]]$scriptArgs = @()) {
    Write-Host "`n=== $script ==="
    foreach ($key in $envs.Keys) { Set-Item -Path "Env:$key" -Value $envs[$key] }
    & $py "-u" (Join-Path $PSScriptRoot $script) @scriptArgs
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}
# All raw/processed inputs must already be under work/data.
Run-Step "01_scan_reference.py"
Run-Step "02_build_reference_ranks.py"
Run-Step "11_build_pc_reference.py"
Run-Step "12_pc_parse_gz.py" @{} @("discovery")
Run-Step "12_pc_parse_gz.py" @{} @("external")
Run-Step "04_parse_discovery.py"
Run-Step "03_train_reference.py" @{ FEATURE_MODE="pc" } @("--alpha","0.0001","--cap","2000","--topk","3000","--max-iter","80","--folds","0,1,2,3,4,5,6,7","--final","--tag","pc_a1e-4_conv")
Run-Step "03_train_reference.py" @{ FEATURE_MODE="all" } @("--alpha","0.0001","--cap","2000","--topk","3000","--max-iter","40","--folds","0,1,2,3,4,5,6,7","--final","--common-only","--tag","coverage_a1e-4")
Run-Step "03_train_reference.py" @{ FEATURE_MODE="all" } @("--alpha","0.001","--cap","2000","--topk","3000","--max-iter","40","--folds","0,1,2,3,4,5,6,7","--final","--common-only","--tag","coverage_a1e-3")
Run-Step "05_apply_models_discovery.py" @{ FEATURE_MODE="all"; MODEL_TAG="coverage_a1e-4"; OUT_PREFIX="alt_a1e-4_"; DESIGN_MODE="all" }
Run-Step "05_apply_models_discovery.py" @{ FEATURE_MODE="all"; MODEL_TAG="coverage_a1e-3"; OUT_PREFIX="alt_a1e-3_"; DESIGN_MODE="all" }
Run-Step "05_apply_models_discovery.py" @{ FEATURE_MODE="pc"; MODEL_TAG="pc_a1e-4_conv"; OUT_PREFIX="pcfinal_"; DESIGN_MODE="pc" }
Run-Step "05_apply_models_discovery.py" @{ MODEL_TAG="pc_a1e-4_conv"; OUT_PREFIX="pcfinal_"; DESIGN_MODE="pc" }
Run-Step "06_robustness_discovery.py" @{ MODEL_TAG="pc_a1e-4_conv"; OUT_PREFIX="pcfinal_"; DESIGN_MODE="pc" }
Run-Step "09_apply_external.py" @{ MODEL_TAG="pc_a1e-4_conv"; OUT_PREFIX="pcfinal_"; DESIGN_MODE="pc" }
Run-Step "14_parse_boundary_pc.py"
Run-Step "15_apply_boundary.py"
Run-Step "16_extract_discovery_panel.py"
Run-Step "17_random_gene_score_control.py"
Run-Step "19_extract_multiregion_subset.py"
Run-Step "20_parse_multiregion_pc.py"
Run-Step "21_apply_multiregion.py"
Run-Step "22_motherpool_composition.py"
Run-Step "23_depth_thinning.py"
Run-Step "24_reconstruct_author_qc.py"
Run-Step "25_random_retraining_control.py" @{} @("--draws","100","--tag","100")
Run-Step "26_export_R_inputs.py"

Write-Host "`n=== R label transfer: SingleR ==="
& Rscript "work\27_singler_label_transfer.R"
if ($LASTEXITCODE -ne 0) { throw "SingleR failed" }
Write-Host "`n=== R label transfer: Seurat ==="
& Rscript "work\28_seurat_label_transfer.R"
if ($LASTEXITCODE -ne 0) { throw "Seurat failed" }
foreach ($script in @('37_scmap_label_transfer.R','38_random_forest_label_transfer.R')) {
    & Rscript (Join-Path $PSScriptRoot $script)
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}
Run-Step "47_summarize_existing_label_transfers.py"
Run-Step "40_summarize_new_algorithms.py"
Run-Step "39_tost_benchmark.py"
Run-Step "43_revision_audit_analyses.py"
Run-Step "48_rebuild_panel_by_group.py"
Run-Step "18_final_figures_3to5.py"
Run-Step "41_benchmark_figure.py"
Run-Step "44_revision_figure8.py"
Run-Step "49_algorithm_consistency_heatmap.py"
Run-Step "50_umap_marker_joint_figure.py"
Run-Step "51_low_recall_marker_diagnostics.py"
Run-Step "52_donor_agreement_diagnostics.py"
Run-Step "53_recall_disease_depth_audit.py"
