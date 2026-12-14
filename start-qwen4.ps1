# start-qwen4.ps1 — Foreground launcher for Safe-Max 64K Baseline Qwen4-35B-A3B (UD-IQ2_S)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107_64k.json") @args
