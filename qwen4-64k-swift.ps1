# qwen4-64k-swift.ps1 — Backward-compatible alias forwarding to 64K-default `qwen4-swift.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "qwen4-swift.ps1") @args
