# scripts/qwen4_profile_ctl.ps1 — Shared lifecycle controller for all Qwen4 AD107 Forge profiles
# Supports: toggle (default), start, stop, restart, chat, trim, status, logs
# Features:
#   - Smart hot-swap: `start` and `chat` detect when a different profile is running on port 8080,
#     cleanly stop the old server, wait for full VRAM/process release, and launch the requested profile.
#   - Default chat mode per profile (e.g., `-DefaultChatMode fast` for qwen4-writing).
param(
    [Parameter(Mandatory = $true)]
    [string]$ProfileName,
    [Parameter(Mandatory = $true)]
    [string]$ConfigFile,
    [string]$Description = "Qwen4-35B-A3B",
    [string]$DefaultChatMode = "",
    [string]$Action = "toggle",
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$CfgPath = if ([System.IO.Path]::IsPathRooted($ConfigFile)) { $ConfigFile } else { Join-Path $Root $ConfigFile }
$CfgName = Split-Path -Leaf $CfgPath
$LogOut = Join-Path $Root "qwen4_server.log"
$LogErr = Join-Path $Root "qwen4_server.err.log"
$PidFile = Join-Path $Root "qwen4.pid"
$ActiveFile = Join-Path $Root "qwen4.active"

$ExpectedModelLeaf = ""
$ExpectedCtx = "65536"
if (Test-Path $CfgPath) {
    try {
        $cfgObj = Get-Content $CfgPath -Raw | ConvertFrom-Json
        if ($cfgObj.model) { $ExpectedModelLeaf = Split-Path -Leaf $cfgObj.model }
        if ($cfgObj.winner_params -and $cfgObj.winner_params.max_context) {
            $ExpectedCtx = [string]$cfgObj.winner_params.max_context
        } elseif ($cfgObj.engine_flags) {
            $idx = [array]::IndexOf($cfgObj.engine_flags, "--max-context")
            if ($idx -ge 0 -and ($idx + 1) -lt $cfgObj.engine_flags.Count) {
                $ExpectedCtx = [string]$cfgObj.engine_flags[$idx + 1]
            }
        }
    } catch {}
}

function Get-Qwen4Processes {
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -eq "basalt.exe" -and $_.CommandLine -match "Qwen4-35B-A3B|serve") -or
        ($_.Name -eq "python.exe" -and $_.CommandLine -match "ad107_forge\.py\s+serve|Basalt-Ada\\serve|serve\\__main__\.py|serve\.server")
    }
}

function Test-Qwen4Health {
    try {
        return (Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 2)
    } catch {
        return $null
    }
}

function Get-ActiveProfileTag {
    $procs = @(Get-Qwen4Processes)
    foreach ($pr in $procs) {
        if ($pr.Name -eq "basalt.exe" -and $pr.CommandLine) {
            if ($pr.CommandLine -match "([A-Za-z0-9_.\-]+\.basalt)") {
                return $Matches[1]
            }
        }
    }
    if (Test-Path $ActiveFile) {
        $saved = (Get-Content $ActiveFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($saved) { return $saved.Trim() }
    }
    return ""
}

function Test-IsRequestedProfileRunning {
    $procs = @(Get-Qwen4Processes)
    if ($procs.Count -eq 0) { return $false }

    # Check basalt.exe command line for exact model file match
    $basaltProcs = @($procs | Where-Object { $_.Name -eq "basalt.exe" })
    if ($basaltProcs.Count -gt 0 -and $ExpectedModelLeaf) {
        $modelPattern = [regex]::Escape($ExpectedModelLeaf)
        $hasModel = @($basaltProcs | Where-Object { $_.CommandLine -match $modelPattern }).Count -gt 0
        if (-not $hasModel) { return $false }
        # Also distinguish 64K baseline vs 16K legacy fallback (same .basalt file, different config/ctx)
        $pyProcs = @($procs | Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "ad107_forge\.py" })
        if ($pyProcs.Count -gt 0) {
            $cfgPattern = [regex]::Escape($CfgName)
            $hasCfg = @($pyProcs | Where-Object { $_.CommandLine -match $cfgPattern }).Count -gt 0
            if ($hasCfg) { return $true }
            # Legacy `ad107_forge.py serve` without --config defaults to basalt_ad107.json
            if ($CfgName -eq "basalt_ad107.json" -and @($pyProcs | Where-Object { $_.CommandLine -notmatch "--config" }).Count -gt 0) {
                return $true
            }
            return $false
        }
        return $true
    }

    if (Test-Path $ActiveFile) {
        $saved = (Get-Content $ActiveFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($saved -and $saved.Trim() -eq $CfgName) { return $true }
    }
    return $false
}

function Show-BriefHardware {
    try {
        $gpu = (& nvidia-smi --query-gpu=memory.used,memory.total,memory.free,temperature.gpu --format=csv,noheader,nounits 2>$null).Trim()
        $os = Get-CimInstance Win32_OperatingSystem
        $freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
        $totRam = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
        Write-Host "  VRAM/Temp: $gpu (used, total, free MiB, C) | RAM: $freeRam / $totRam GiB free" -ForegroundColor DarkGray
    } catch {}
}

function Wait-VramRelease {
    for ($i = 0; $i -lt 16; $i++) {
        $stillProcs = @(Get-Qwen4Processes)
        $gpuProcs = @()
        try {
            $raw = & nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>$null
            if ($raw) {
                $gpuProcs = @($raw | Where-Object { $_ -match "basalt" })
            }
        } catch {}
        if ($stillProcs.Count -eq 0 -and $gpuProcs.Count -eq 0 -and (-not (Test-Qwen4Health))) {
            Start-Sleep -Milliseconds 500
            return
        }
        Start-Sleep -Milliseconds 500
    }
}

function Stop-Qwen4Server {
    $procs = @(Get-Qwen4Processes)
    if (Test-Path $PidFile) {
        $savedPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($savedPid -match "^\d+$") {
            $p = Get-Process -Id ([int]$savedPid) -ErrorAction SilentlyContinue
            if ($p -and -not ($procs | Where-Object { $_.ProcessId -eq $p.Id })) {
                $procs += [PSCustomObject]@{ ProcessId = $p.Id; Name = $p.ProcessName }
            }
        }
    }
    if ($procs.Count -eq 0) {
        Remove-Item $PidFile, $ActiveFile -Force -ErrorAction SilentlyContinue
        Write-Host "[$ProfileName] Server is already stopped." -ForegroundColor Yellow
        Show-BriefHardware
        return
    }
    Write-Host "[$ProfileName] Stopping server ($($procs.Count) process(es))..." -ForegroundColor Yellow
    foreach ($pr in $procs) {
        Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Wait-VramRelease
    Remove-Item $PidFile, $ActiveFile -Force -ErrorAction SilentlyContinue
    Write-Host "[$ProfileName] Stopped cleanly. All VRAM & RAM released." -ForegroundColor Green
    Show-BriefHardware
}

function Start-Qwen4Server {
    if (-not (Test-Path $CfgPath)) {
        Write-Host "[$ProfileName] ERROR: Missing config file: $CfgPath" -ForegroundColor Red
        exit 1
    }
    $existing = @(Get-Qwen4Processes)
    $health = Test-Qwen4Health
    if ($existing.Count -gt 0 -or $health) {
        if (Test-IsRequestedProfileRunning) {
            Write-Host "[$ProfileName] Server is already running at http://127.0.0.1:8080/v1" -ForegroundColor Green
            Show-BriefHardware
            return
        }
        $activeTag = Get-ActiveProfileTag
        $detail = if ($activeTag) { $activeTag } elseif ($health -and $health.model) { $health.model } else { "another profile" }
        Write-Host "[$ProfileName] Different profile active ($detail) — hot-swapping cleanly..." -ForegroundColor Yellow
        Stop-Qwen4Server
    }

    Write-Host "[$ProfileName] Starting $Description server in background..." -ForegroundColor Cyan
    Show-BriefHardware

    "" | Set-Content $LogOut -Encoding UTF8
    "" | Set-Content $LogErr -Encoding UTF8

    $proc = Start-Process -FilePath "python" `
        -ArgumentList "`"$Root\ad107_forge.py`" serve --config `"$CfgPath`"" `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $LogOut `
        -RedirectStandardError $LogErr `
        -PassThru

    $proc.Id | Set-Content $PidFile -Encoding ASCII
    $CfgName | Set-Content $ActiveFile -Encoding ASCII

    Write-Host -NoNewline "[$ProfileName] Loading $Description into RTX 4050 + DDR5" -ForegroundColor Yellow
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        Write-Host -NoNewline "."
        if ($proc.HasExited) {
            Write-Host ""
            Write-Host "[$ProfileName] ERROR: Server exited early (code $($proc.ExitCode)). Last log lines:" -ForegroundColor Red
            Get-Content $LogOut, $LogErr -Tail 20 -ErrorAction SilentlyContinue
            Remove-Item $PidFile, $ActiveFile -Force -ErrorAction SilentlyContinue
            exit 1
        }
        $h = Test-Qwen4Health
        if ($h -and $h.loaded -eq $true) {
            $ready = $true
            break
        }
    }
    Write-Host ""
    if (-not $ready) {
        Write-Host "[$ProfileName] Still loading after 90s — check '$ProfileName logs' or '$ProfileName status'." -ForegroundColor Yellow
        exit 1
    }

    $ctxNow = if ($h.max_context) { $h.max_context } else { $ExpectedCtx }
    Write-Host "[$ProfileName] ONLINE (ctx=$ctxNow) -> http://127.0.0.1:8080/v1" -ForegroundColor Green
    Show-BriefHardware
    Write-Host "  Tip: Run '$ProfileName chat' to chat, '$ProfileName trim' to reclaim RAM, or '$ProfileName' again to stop." -ForegroundColor Cyan
}

switch ($Action.ToLowerInvariant()) {
    "toggle" {
        if (Test-IsRequestedProfileRunning) {
            Stop-Qwen4Server
        } else {
            Start-Qwen4Server
        }
    }
    "start" { Start-Qwen4Server }
    "stop"  { Stop-Qwen4Server }
    "restart" { Stop-Qwen4Server; Start-Qwen4Server }
    "chat" {
        Start-Qwen4Server
        $chatArgs = @()
        if ($DefaultChatMode -and (-not ($ExtraArgs -contains "--mode"))) {
            $chatArgs += @("--mode", $DefaultChatMode)
        }
        if ($ExtraArgs) {
            $chatArgs += $ExtraArgs
        }
        & python (Join-Path $Root "chat_qwen4.py") @chatArgs
    }
    "trim" {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/trim" -Method Post -ContentType "application/json" -Body "{}" -TimeoutSec 15
        Write-Host "[$ProfileName] Trim: $($resp | ConvertTo-Json -Compress)" -ForegroundColor Green
        Show-BriefHardware
    }
    "status" {
        $h = Test-Qwen4Health
        $procs = @(Get-Qwen4Processes)
        $activeTag = Get-ActiveProfileTag
        if ($h -and $h.loaded -eq $true) {
            $same = if (Test-IsRequestedProfileRunning) { "this profile" } else { "other profile: $activeTag" }
            Write-Host "[$ProfileName] RUNNING ($same) (http://127.0.0.1:8080/v1) | model: $($h.model) | ctx: $($h.max_context) | procs: $($procs.Count)" -ForegroundColor Green
        } elseif ($procs.Count -gt 0) {
            Write-Host "[$ProfileName] STARTING / BUSY ($($procs.Count) process(es))" -ForegroundColor Yellow
        } else {
            Write-Host "[$ProfileName] STOPPED" -ForegroundColor DarkYellow
        }
        Show-BriefHardware
    }
    "logs" {
        if (Test-Path $LogOut) { Write-Host "=== stdout ===" -ForegroundColor Cyan; Get-Content $LogOut -Tail 35 }
        if ((Test-Path $LogErr) -and ((Get-Item $LogErr).Length -gt 2)) { Write-Host "=== stderr ===" -ForegroundColor Yellow; Get-Content $LogErr -Tail 20 }
    }
    default {
        Write-Host "Usage: $ProfileName [toggle|start|stop|restart|chat|trim|status|logs]" -ForegroundColor Cyan
    }
}
