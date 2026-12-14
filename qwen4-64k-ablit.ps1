# qwen4-64k-ablit.ps1 — Backward-compatible alias forwarding to 64K-default `qwen4-ablit.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "qwen4-ablit.ps1") @args
