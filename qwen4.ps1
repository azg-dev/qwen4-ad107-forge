# qwen4.ps1 — One-word toggle & controller for Safe-Max 64K Baseline Qwen4-35B-A3B (UD-IQ2_S)
# Usage: qwen4 [toggle|start|stop|restart|chat|trim|status|logs]
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "scripts\qwen4_profile_ctl.ps1") `
    -ProfileName "qwen4" `
    -ConfigFile "basalt_ad107_64k.json" `
    -Description "Safe-Max 64K Baseline Qwen4-35B-A3B (UD-IQ2_S)" `
    -Action $Action `
    -ExtraArgs $ExtraArgs
