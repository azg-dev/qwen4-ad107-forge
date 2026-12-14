# qwen4-ablit.ps1 — One-word toggle & controller for Safe-Max 64K SC117 Abliterated Qwen4-35B-A3B (UD-IQ2_XS)
# Usage: qwen4-ablit [toggle|start|stop|restart|chat|trim|status|logs]
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "scripts\qwen4_profile_ctl.ps1") `
    -ProfileName "qwen4-ablit" `
    -ConfigFile "basalt_ad107_64k_ablit.json" `
    -Description "Safe-Max 64K SC117 Abliterated Qwen4-35B-A3B (UD-IQ2_XS)" `
    -Action $Action `
    -ExtraArgs $ExtraArgs
