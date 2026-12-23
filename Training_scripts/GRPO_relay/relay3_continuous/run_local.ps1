param(
    [string]$Python = (Join-Path $env:USERPROFILE ".conda\envs\VisionGRPO\python.exe"),
    [string]$Dataset,
    [string]$Adapter,
    [string]$OutputDir,
    [int]$NumRelayTokens = 8,
    [double]$RelayLearningRate = 0.002,
    [double]$AdapterLearningRate = 0.000005,
    [int]$MaxSteps = 4000,
    [int]$GroupSize = 4,
    [int]$QuestionsPerUpdate = 4,
    [int]$MaxNewTokens = 500,
    [ValidateSet("image_question", "image_only")][string]$RelayVisibleScope = "image_question",
    [switch]$RelayOnly,
    [ValidateSet("online", "offline", "disabled")][string]$WandbMode = "disabled",
    [string]$WandbProject = "MapQA-Relay-Continuous",
    [string[]]$ExtraArgs = @(),
    [switch]$ShowCommand
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$vlmRoot = Join-Path $repoRoot "VLM_adaptation"
if (-not $Dataset) { $Dataset = Join-Path $vlmRoot "Datasets\Processed_Mapwise\mapwise_filtered_1058.json" }
if (-not $Adapter) { $Adapter = Join-Path $vlmRoot "Training_outputs\MapVerse_scaling1000_GRPO_from_MapVerse5000_token500\checkpoint-2500" }
if (-not $OutputDir) { $OutputDir = Join-Path $vlmRoot "Training_outputs\GRPO_relay\relay3_continuous_r$NumRelayTokens" }
$arguments = @(
    (Join-Path $PSScriptRoot "train.py"),
    "--dataset", $Dataset,
    "--mapverse-root", (Join-Path $repoRoot "MapVerse\data\imgs"),
    "--mapwise-root", (Join-Path $vlmRoot "Datasets\mapwise-dataset"),
    "--adapter", $Adapter, "--output-dir", $OutputDir,
    "--num-relay-tokens", "$NumRelayTokens",
    "--learning-rate", "$RelayLearningRate",
    "--adapter-learning-rate", "$AdapterLearningRate",
    "--relay-visible-scope", $RelayVisibleScope,
    "--max-steps", "$MaxSteps", "--group-size", "$GroupSize",
    "--questions-per-update", "$QuestionsPerUpdate",
    "--max-new-tokens", "$MaxNewTokens", "--max-pixels", "1000000",
    "--num-policy-updates", "2", "--off-policy-mask-threshold", "0.02",
    "--save-steps", "1000", "--seed", "1234",
    "--wandb-project", $WandbProject,
    "--wandb-run-name", "relay3-continuous-r$NumRelayTokens",
    "--wandb-mode", $WandbMode
)
if ($RelayOnly) { $arguments += "--relay-only" }
$arguments += $ExtraArgs
if ($ShowCommand) {
    Write-Output $Python
    $arguments | ForEach-Object { Write-Output $_ }
    exit 0
}
foreach ($required in @($Python, $Dataset, (Join-Path $Adapter "adapter_config.json"))) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing required file: $required" }
}
& $Python @arguments
exit $LASTEXITCODE
