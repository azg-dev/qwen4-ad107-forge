# start-qwen4-64k-swift.ps1 — Foreground launcher for the Safe-Max 64K Swift (GSQ-RCO IQ3_XXS) Qwen4-35B-A3B server
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107_64k_swift_iq3.json") @args
