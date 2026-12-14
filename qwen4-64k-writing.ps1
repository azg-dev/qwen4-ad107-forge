# qwen4-64k-writing.ps1 — Backward-compatible alias forwarding to 64K-default `qwen4-writing.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "qwen4-writing.ps1") @args
