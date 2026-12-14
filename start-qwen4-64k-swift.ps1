# start-qwen4-64k-swift.ps1 — Backward-compatible alias forwarding to `start-qwen4-swift.ps1`
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "start-qwen4-swift.ps1") @args
