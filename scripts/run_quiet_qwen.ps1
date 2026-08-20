param(
    [string]$Model = "Qwen/Qwen2.5-1.5B-Instruct",
    [string]$Out = "runs/qwen_quiet_model",
    [int]$CpuThreads = 1,
    [string]$CpuAffinity = "0,1",
    [int]$MaxCpuPercent = 55,
    [int]$MaxNewTokens = 16,
    [int]$MaxModelPrompts = 2,
    [int]$MaxLocalityPrompts = 1,
    [ValidateSet("idle", "below-normal", "normal")]
    [string]$ProcessPriority = "below-normal",
    [switch]$FullPrompts,
    [switch]$NoPowerCap,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptRoot
$pythonScript = Join-Path $repoRoot "scripts\qwen_small_fact_smoke.py"
$guidPattern = "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"

function Invoke-Native {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [switch]$AllowFailure
    )
    $output = & $FilePath @Arguments 2>&1
    if ($LASTEXITCODE -ne 0 -and -not $AllowFailure) {
        throw "$FilePath $($Arguments -join ' ') failed with exit code $LASTEXITCODE`n$output"
    }
    return $output
}

function Get-FirstGuid {
    param([object[]]$Text)
    $match = [regex]::Match(($Text -join "`n"), $guidPattern)
    if (-not $match.Success) {
        throw "Could not parse a power scheme GUID from:`n$($Text -join "`n")"
    }
    return $match.Value
}

$modelPromptLimit = $MaxModelPrompts
$localityPromptLimit = $MaxLocalityPrompts
if ($FullPrompts) {
    $modelPromptLimit = 0
    $localityPromptLimit = 0
}

$pythonArgs = @(
    $pythonScript,
    "--run-model",
    "--model", $Model,
    "--out", $Out,
    "--cpu-threads", [string]$CpuThreads,
    "--cpu-affinity", $CpuAffinity,
    "--max-new-tokens", [string]$MaxNewTokens,
    "--max-model-prompts", [string]$modelPromptLimit,
    "--max-locality-prompts", [string]$localityPromptLimit,
    "--process-priority", $ProcessPriority
)

Write-Host "BRAINWASH quiet Qwen runner"
Write-Host "  CPU threads: $CpuThreads"
Write-Host "  CPU affinity: $CpuAffinity"
Write-Host "  Max CPU percent: $MaxCpuPercent"
Write-Host "  Prompt limit per case: $modelPromptLimit"
Write-Host "  Locality limit per case: $localityPromptLimit"
Write-Host "  Max new tokens: $MaxNewTokens"

if ($DryRun) {
    Write-Host "Dry run only. Command:"
    Write-Host "python $($pythonArgs -join ' ')"
    exit 0
}

$activeGuid = $null
$tempGuid = $null

try {
    if (-not $NoPowerCap) {
        $activeGuid = Get-FirstGuid (Invoke-Native powercfg @("/getactivescheme"))
        $tempGuid = Get-FirstGuid (Invoke-Native powercfg @("/duplicatescheme", $activeGuid))

        Invoke-Native powercfg @("/changename", $tempGuid, "BRAINWASH Quiet Temporary") -AllowFailure | Out-Null
        Invoke-Native powercfg @("/setacvalueindex", $tempGuid, "SUB_PROCESSOR", "PROCTHROTTLEMAX", [string]$MaxCpuPercent) | Out-Null
        Invoke-Native powercfg @("/setdcvalueindex", $tempGuid, "SUB_PROCESSOR", "PROCTHROTTLEMAX", [string]$MaxCpuPercent) | Out-Null
        Invoke-Native powercfg @("/setacvalueindex", $tempGuid, "SUB_PROCESSOR", "PROCTHROTTLEMIN", "5") -AllowFailure | Out-Null
        Invoke-Native powercfg @("/setdcvalueindex", $tempGuid, "SUB_PROCESSOR", "PROCTHROTTLEMIN", "5") -AllowFailure | Out-Null
        Invoke-Native powercfg @("/setacvalueindex", $tempGuid, "SUB_PROCESSOR", "PERFBOOSTMODE", "0") -AllowFailure | Out-Null
        Invoke-Native powercfg @("/setdcvalueindex", $tempGuid, "SUB_PROCESSOR", "PERFBOOSTMODE", "0") -AllowFailure | Out-Null
        Invoke-Native powercfg @("/setactive", $tempGuid) | Out-Null
        Write-Host "Activated temporary quiet power scheme."
    }

    Push-Location $repoRoot
    try {
        & python @pythonArgs
        if ($LASTEXITCODE -ne 0) {
            throw "python exited with code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    if ($tempGuid -and $activeGuid) {
        Invoke-Native powercfg @("/setactive", $activeGuid) -AllowFailure | Out-Null
        Invoke-Native powercfg @("/delete", $tempGuid) -AllowFailure | Out-Null
        Write-Host "Restored the original power scheme."
    }
}
