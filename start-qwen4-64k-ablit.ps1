# start-qwen4-64k-ablit.ps1 — Backward-compatible alias forwarding to `start-qwen4-ablit.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "start-qwen4-ablit.ps1") @args
