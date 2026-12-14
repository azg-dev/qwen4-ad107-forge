# qwen4-64k-swift.ps1 — One-word toggle & controller for the Safe-Max 64K Swift (GSQ-RCO IQ3_XXS) Qwen4-35B-A3B server
# Usage:
#   qwen4-64k-swift           Toggle 64K Swift server: start in background if stopped, stop cleanly if running
#   qwen4-64k-swift start     Start 64K Swift server in background and wait until ready
#   qwen4-64k-swift stop      Stop server + engine process tree cleanly (frees all VRAM & RAM)
#   qwen4-64k-swift restart   Stop and start fresh (cleanly replaces baseline/ablit server if running on :8080)
#   qwen4-64k-swift chat      Start 64K Swift server if needed and open streaming terminal chat UI
#   qwen4-64k-swift trim      Trigger POST /v1/trim to reclaim idle host RAM between requests
#   qwen4-64k-swift status    Show server state + live RTX 4050 VRAM & DDR5 RAM
#   qwen4-64k-swift logs      Show recent server log output
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$CfgPath = Join-Path $Root "basalt_ad107_64k_swift_iq3.json"
$LogOut = Join-Path $Root "qwen4_swift_server.log"
$LogErr = Join-Path $Root "qwen4_swift_server.err.log"
$PidFile = Join-Path $Root "qwen4.pid"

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

function Test-Port8080InUse {
    try {
        $c = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue
        return ($null -ne $c)
    } catch {
        return $false
    }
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
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        Write-Host "[qwen4-64k-swift] Server is already stopped." -ForegroundColor Yellow
        Show-BriefHardware
        return
    }
    Write-Host "[qwen4-64k-swift] Stopping server ($($procs.Count) process(es))..." -ForegroundColor Yellow
    foreach ($pr in $procs) {
        Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue
    }
    for ($i = 0; $i -lt 12; $i++) {
        Start-Sleep -Milliseconds 500
        if (@(Get-Qwen4Processes).Count -eq 0) { break }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "[qwen4-64k-swift] Stopped cleanly. All VRAM & RAM released." -ForegroundColor Green
    Show-BriefHardware
}

function Start-Qwen4Server {
    $existing = @(Get-Qwen4Processes)
    $h = Test-Qwen4Health
    if ($existing.Count -gt 0 -or $h) {
        $isSwift = ($h -and ($h.model -match "Swift|GSQ-RCO")) -or ($existing | Where-Object { $_.CommandLine -match "swift-gsqrco-iq3xxs|basalt_ad107_64k_swift_iq3\.json" })
        if ($isSwift) {
            Write-Host "[qwen4-64k-swift] Server is already running at http://127.0.0.1:8080/v1 ($($h.model))" -ForegroundColor Green
            Show-BriefHardware
            return
        }
        $otherName = if ($h -and $h.model) { $h.model } else { "another Qwen4/Basalt server" }
        Write-Host "[qwen4-64k-swift] Port 8080 is already occupied by: $otherName" -ForegroundColor Red
        Write-Host "  Refusing to launch side-by-side on the same port. Run 'qwen4-64k stop' (or 'qwen4-64k-swift restart') first." -ForegroundColor Yellow
        Show-BriefHardware
        exit 1
    }
    if (Test-Port8080InUse) {
        Write-Host "[qwen4-64k-swift] ERROR: Port 8080 is occupied by a non-Qwen4 process. Free port 8080 before starting." -ForegroundColor Red
        exit 1
    }
    Write-Host "[qwen4-64k-swift] Starting Safe-Max 64K Swift (GSQ-RCO IQ3_XXS) server in background..." -ForegroundColor Cyan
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

    Write-Host -NoNewline "[qwen4-64k-swift] Loading 64K k8v4 paged-KV Swift GSQ-RCO IQ3_XXS model into RTX 4050 + DDR5" -ForegroundColor Yellow
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        Write-Host -NoNewline "."
        if ($proc.HasExited) {
            Write-Host ""
            Write-Host "[qwen4-64k-swift] ERROR: Server exited early (code $($proc.ExitCode)). Last log lines:" -ForegroundColor Red
            Get-Content $LogOut, $LogErr -Tail 20 -ErrorAction SilentlyContinue
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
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
        Write-Host "[qwen4-64k-swift] Still loading after 90s — check 'qwen4-64k-swift logs' or 'qwen4-64k-swift status'." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[qwen4-64k-swift] ONLINE (ctx=65536) -> http://127.0.0.1:8080/v1" -ForegroundColor Green
    Show-BriefHardware
    Write-Host "  Tip: Run 'qwen4-64k-swift chat' to chat, 'qwen4-64k-swift trim' to reclaim RAM, or 'qwen4-64k-swift' again to stop." -ForegroundColor Cyan
}

switch ($Action.ToLowerInvariant()) {
    "toggle" {
        if (@(Get-Qwen4Processes).Count -gt 0 -or (Test-Qwen4Health)) { Stop-Qwen4Server } else { Start-Qwen4Server }
    }
    "start" { Start-Qwen4Server }
    "stop"  { Stop-Qwen4Server }
    "restart" { Stop-Qwen4Server; Start-Qwen4Server }
    "chat" {
        if (-not (Test-Qwen4Health)) { Start-Qwen4Server }
        & python (Join-Path $Root "chat_qwen4.py") @ExtraArgs
    }
    "trim" {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/trim" -Method Post -ContentType "application/json" -Body "{}" -TimeoutSec 15
        Write-Host "[qwen4-64k-swift] Trim: $($resp | ConvertTo-Json -Compress)" -ForegroundColor Green
        Show-BriefHardware
    }
    "status" {
        $h = Test-Qwen4Health
        $procs = @(Get-Qwen4Processes)
        if ($h -and $h.loaded -eq $true) {
            Write-Host "[qwen4-64k-swift] RUNNING (http://127.0.0.1:8080/v1) | model: $($h.model) | ctx: $($h.max_context) | procs: $($procs.Count)" -ForegroundColor Green
        } elseif ($procs.Count -gt 0) {
            Write-Host "[qwen4-64k-swift] STARTING / BUSY ($($procs.Count) process(es))" -ForegroundColor Yellow
        } else {
            Write-Host "[qwen4-64k-swift] STOPPED" -ForegroundColor DarkYellow
        }
        Show-BriefHardware
    }
    "logs" {
        if (Test-Path $LogOut) { Write-Host "=== stdout ===" -ForegroundColor Cyan; Get-Content $LogOut -Tail 35 }
        if ((Test-Path $LogErr) -and ((Get-Item $LogErr).Length -gt 2)) { Write-Host "=== stderr ===" -ForegroundColor Yellow; Get-Content $LogErr -Tail 20 }
    }
    default {
        Write-Host "Usage: qwen4-64k-swift [toggle|start|stop|restart|chat|trim|status|logs]" -ForegroundColor Cyan
    }
}
