# qwen4-writing.ps1 — One-word toggle & controller for Safe-Max 64K Panda-1 Writing Qwen4-35B-A3B (LoRA r=64)
# Usage: qwen4-writing [toggle|start|stop|restart|chat|trim|status|logs]
# Note: `qwen4-writing chat` defaults to `--mode fast` (thinking OFF) to match Panda-1's default mode.
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "scripts\qwen4_profile_ctl.ps1") `
    -ProfileName "qwen4-writing" `
    -ConfigFile "basalt_ad107_64k_writing.json" `
    -Description "Safe-Max 64K Panda-1 Writing Qwen4-35B-A3B (LoRA r=64)" `
    -DefaultChatMode "fast" `
    -Action $Action `
    -ExtraArgs $ExtraArgs
