# start-qwen4-writing.ps1 — Foreground launcher for Safe-Max 64K Panda-1 Writing Qwen4-35B-A3B (LoRA r=64)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
& python (Join-Path $Root "ad107_forge.py") serve --config (Join-Path $Root "basalt_ad107_64k_writing.json") @args
