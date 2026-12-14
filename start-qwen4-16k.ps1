# start-qwen4-16k.ps1 — Foreground launcher for Legacy 16K Qwen4-35B-A3B fallback (b79df2a0)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107.json") @args
