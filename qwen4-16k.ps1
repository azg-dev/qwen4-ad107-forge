# qwen4-16k.ps1 — Explicit legacy 16K fallback controller (b79df2a0 + basalt_ad107.json)
# Usage: qwen4-16k [toggle|start|stop|restart|chat|trim|status|logs]
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "scripts\qwen4_profile_ctl.ps1") `
    -ProfileName "qwen4-16k" `
    -ConfigFile "basalt_ad107.json" `
    -Description "Legacy 16K Qwen4-35B-A3B (b79df2a0 fallback)" `
    -Action $Action `
    -ExtraArgs $ExtraArgs
