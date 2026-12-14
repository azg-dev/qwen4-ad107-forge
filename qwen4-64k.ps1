# qwen4-64k.ps1 — Backward-compatible alias forwarding to 64K-default `qwen4.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "qwen4.ps1") @args
