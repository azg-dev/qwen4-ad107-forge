# start-qwen4-ablit.ps1 — Foreground launcher for Safe-Max 64K SC117 Abliterated Qwen4-35B-A3B (UD-IQ2_XS)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107_64k_ablit.json") @args
