param(
    [string]$GptModel = "gpt-5.5",
    [string]$ClaudeModel = "opus",
    [int]$Timeout = 300
)

$ErrorActionPreference = "Stop"

& "$PSScriptRoot\oauth-cli-env.ps1" `
    -GptModel $GptModel `
    -ClaudeModel $ClaudeModel `
    -CliTimeout $Timeout `
    -MaxConcurrency 1

Write-Host ""
Write-Host "Checking auth status..."
codex login status
claude auth status | ConvertFrom-Json | Select-Object loggedIn, authMethod, apiProvider, subscriptionType | Format-Table -AutoSize

Write-Host ""
Write-Host "Codex smoke..."
$codex = python "$PSScriptRoot\oauth_cli_client.py" --provider codex --prompt "Reply with exactly OK. Do not run commands." --timeout $Timeout
if (($codex | Select-Object -Last 1) -ne "OK") {
    throw "Codex smoke failed: $codex"
}
Write-Host "Codex: OK"

Write-Host ""
Write-Host "Claude smoke..."
$claude = python "$PSScriptRoot\oauth_cli_client.py" --provider claude --prompt "Reply with exactly OK." --timeout $Timeout
if (($claude | Select-Object -Last 1) -ne "OK") {
    throw "Claude smoke failed: $claude"
}
Write-Host "Claude: OK"
