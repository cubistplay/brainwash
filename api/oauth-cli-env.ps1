param(
    [string]$GptModel = "gpt-5.5",
    [string]$ClaudeModel = "opus",
    [int]$CliTimeout = 300,
    [int]$MaxConcurrency = 1
)

$ErrorActionPreference = "Stop"

function Resolve-ClaudeNativeExe {
    if ($env:LINK_CLAUDE_EXE -and (Test-Path -LiteralPath $env:LINK_CLAUDE_EXE)) {
        return (Resolve-Path -LiteralPath $env:LINK_CLAUDE_EXE).Path
    }

    $localExe = Join-Path $env:USERPROFILE ".local\bin\claude.exe"
    if (Test-Path -LiteralPath $localExe) {
        return (Resolve-Path -LiteralPath $localExe).Path
    }

    $extensionRoot = Join-Path $env:USERPROFILE ".vscode\extensions"
    $extensionExe = Get-ChildItem `
        -Path (Join-Path $extensionRoot "anthropic.claude-code-*\resources\native-binary\claude.exe") `
        -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1

    if ($extensionExe) {
        return $extensionExe.FullName
    }

    $cmd = Get-Command claude -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -match '\.exe$') {
        return $cmd.Source
    }

    throw "Could not find a native claude.exe. Run 'claude install stable' or install the Claude Code VS Code extension."
}

$env:PYTHONUTF8 = "1"
$env:LINK_AUTH_MODE = "oauth_cli"
$env:LINK_LIVE = "1"
$env:LINK_GPT_MODEL = $GptModel
$env:LINK_CLAUDE_MODEL = $ClaudeModel
$env:LINK_CLI_TIMEOUT = [string]$CliTimeout
$env:LINK_MAX_CONCURRENCY = [string]$MaxConcurrency
$env:CLAUDE_CODE_DISABLE_1M_CONTEXT = "1"
$env:LINK_CLAUDE_EXE = Resolve-ClaudeNativeExe

# Force the same auth path as the runbook: local CLI OAuth, not paid API keys.
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:CLAUDE_CODE_OAUTH_TOKEN -ErrorAction SilentlyContinue

Write-Host "OAuth CLI environment loaded."
Write-Host "  LINK_AUTH_MODE=$env:LINK_AUTH_MODE"
Write-Host "  LINK_GPT_MODEL=$env:LINK_GPT_MODEL"
Write-Host "  LINK_CLAUDE_MODEL=$env:LINK_CLAUDE_MODEL"
Write-Host "  LINK_CLAUDE_EXE=$env:LINK_CLAUDE_EXE"
Write-Host "  LINK_MAX_CONCURRENCY=$env:LINK_MAX_CONCURRENCY"
