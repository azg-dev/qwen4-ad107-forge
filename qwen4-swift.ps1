# qwen4-swift.ps1 — One-word toggle & controller for Safe-Max 64K Swift GSQ-RCO Qwen4-35B-A3B (IQ3_XXS)
# Usage: qwen4-swift [toggle|start|stop|restart|chat|trim|status|logs]
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "scripts\qwen4_profile_ctl.ps1") `
    -ProfileName "qwen4-swift" `
    -ConfigFile "basalt_ad107_64k_swift_iq3.json" `
    -Description "Safe-Max 64K Swift GSQ-RCO Qwen4-35B-A3B (IQ3_XXS)" `
    -Action $Action `
    -ExtraArgs $ExtraArgs
