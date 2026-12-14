# start-qwen4-swift.ps1 — Foreground launcher for Safe-Max 64K Swift GSQ-RCO Qwen4-35B-A3B (IQ3_XXS)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107_64k_swift_iq3.json") @args
