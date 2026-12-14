# start-qwen4-64k.ps1 — Backward-compatible alias forwarding to `start-qwen4.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "start-qwen4.ps1") @args
