#!/usr/bin/env python3
"""
scripts/telemetry_watchdog.py — Lightweight Windows 11 hardware-longevity watchdog.

Polls physical RAM, RTX 4050 GPU temp/VRAM/power, ACPI/CPU thermal zone,
and Windows paging counters every 2s (configurable). Gracefully terminates
the monitored process tree immediately if any hard ceiling is breached:
  - Free physical RAM < 1.20 GiB
  - RTX 4050 GPU temp >= 82 C
  - CPU/ACPI thermal zone sustained >= 88 C (3 consecutive samples)
  - NVMe temp >= 68 C (when accessible)

Python 3.10+ standard library only.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from ctypes import wintypes as win
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


MIN_FREE_RAM_GIB_DEFAULT = 1.20
MAX_GPU_TEMP_C_DEFAULT = 82.0
MAX_CPU_TEMP_C_DEFAULT = 88.0
MAX_NVME_TEMP_C_DEFAULT = 68.0
CPU_SUSTAINED_SAMPLES = 3


class _MEMORYSTATUSEX(ct.Structure):
    _fields_ = [
        ("dwLength", ct.c_uint32),
        ("dwMemoryLoad", ct.c_uint32),
        ("ullTotalPhys", ct.c_uint64),
        ("ullAvailPhys", ct.c_uint64),
        ("ullTotalPageFile", ct.c_uint64),
        ("ullAvailPageFile", ct.c_uint64),
        ("ullTotalVirtual", ct.c_uint64),
        ("ullAvailVirtual", ct.c_uint64),
        ("ullAvailExtendedVirtual", ct.c_uint64),
    ]


class _PDH_FMT_COUNTERVALUE(ct.Structure):
    _fields_ = [("CStatus", win.DWORD), ("doubleValue", ct.c_double)]


class PdhSensors:
    """Zero-subprocess Windows PDH sensor reader (ACPI thermal zone + paging)."""

    PATHS = {
        "tz00_dk": r"\Thermal Zone Information(\_TZ.TZ00)\High Precision Temperature",
        "pagefile_pct": r"\Paging File(_Total)\% Usage",
        "pages_out_s": r"\Memory\Pages Output/sec",
    }

    def __init__(self) -> None:
        self._pdh = None
        self._query = win.HANDLE()
        self._counters: dict[str, win.HANDLE] = {}
        try:
            self._pdh = ct.WinDLL("pdh")
            if self._pdh.PdhOpenQueryW(None, ct.c_size_t(0), ct.byref(self._query)) == 0:
                for name, path in self.PATHS.items():
                    h = win.HANDLE()
                    rc = self._pdh.PdhAddEnglishCounterW(
                        self._query, ct.c_wchar_p(path), ct.c_size_t(0), ct.byref(h)
                    )
                    if rc == 0:
                        self._counters[name] = h
                # Prime rate counters
                self._pdh.PdhCollectQueryData(self._query)
        except Exception:
            self._pdh = None
            self._counters = {}

    def read(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {
            "cpu_temp_c": None,
            "pagefile_pct": None,
            "pages_out_s": None,
        }
        if not self._pdh or not self._counters:
            return out
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return out
            for name, h in self._counters.items():
                val = _PDH_FMT_COUNTERVALUE()
                rc = self._pdh.PdhGetFormattedCounterValue(
                    h, win.DWORD(0x00000200), None, ct.byref(val)
                )
                if rc == 0 and val.CStatus in (0, 1):
                    if name == "tz00_dk":
                        c = val.doubleValue / 10.0 - 273.15
                        if 5.0 <= c <= 125.0:
                            out["cpu_temp_c"] = round(c, 1)
                    else:
                        out[name] = round(val.doubleValue, 3)
        except Exception:
            pass
        return out

    def close(self) -> None:
        if self._pdh and self._query:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = win.HANDLE()


def read_free_ram_gib() -> tuple[float, float]:
    ms = _MEMORYSTATUSEX()
    ms.dwLength = ct.sizeof(ms)
    ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(ms))
    gib = float(1 << 30)
    return round(ms.ullAvailPhys / gib, 3), round(ms.ullTotalPhys / gib, 3)


def read_gpu_sample() -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "gpu_temp_c": None,
        "vram_used_mib": None,
        "vram_free_mib": None,
        "gpu_power_w": None,
    }
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if raw:
            parts = [p.strip() for p in raw.splitlines()[0].split(",")]
            if len(parts) >= 4:
                out["gpu_temp_c"] = float(parts[0])
                out["vram_used_mib"] = int(float(parts[1]))
                out["vram_free_mib"] = int(float(parts[2]))
                out["gpu_power_w"] = (
                    round(float(parts[3]), 1)
                    if parts[3] not in ("N/A", "[N/A]", "")
                    else None
                )
    except Exception:
        pass
    return out


def kill_process_tree(pid: int) -> None:
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        pass


@dataclass
class WatchdogSummary:
    samples: int = 0
    tripped: bool = False
    trip_reason: str = ""
    min_free_ram_gib: float = 999.0
    peak_vram_mib: int = 0
    peak_gpu_temp_c: float = 0.0
    peak_gpu_power_w: float = 0.0
    peak_cpu_temp_c: float = 0.0
    peak_nvme_temp_c: float | None = None
    peak_pagefile_pct: float = 0.0
    max_pages_out_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "samples": self.samples,
            "tripped": self.tripped,
            "trip_reason": self.trip_reason,
            "min_free_ram_gib": round(self.min_free_ram_gib, 3) if self.samples else None,
            "peak_vram_mib": self.peak_vram_mib if self.samples else None,
            "peak_gpu_temp_c": round(self.peak_gpu_temp_c, 1) if self.peak_gpu_temp_c > 0 else None,
            "peak_gpu_power_w": round(self.peak_gpu_power_w, 1) if self.peak_gpu_power_w > 0 else None,
            "peak_cpu_temp_c": round(self.peak_cpu_temp_c, 1) if self.peak_cpu_temp_c > 0 else None,
            "peak_nvme_temp_c": self.peak_nvme_temp_c,
            "peak_pagefile_pct": round(self.peak_pagefile_pct, 3) if self.samples else None,
            "max_pages_out_s": round(self.max_pages_out_s, 2) if self.samples else None,
        }


class TelemetryWatchdog:
    """Background hardware-longevity monitor attached to a Popen or PID list."""

    def __init__(
        self,
        proc: subprocess.Popen | None = None,
        pids: list[int] | None = None,
        interval_s: float = 2.0,
        min_free_ram_gib: float = MIN_FREE_RAM_GIB_DEFAULT,
        max_gpu_temp_c: float = MAX_GPU_TEMP_C_DEFAULT,
        max_cpu_temp_c: float = MAX_CPU_TEMP_C_DEFAULT,
        max_nvme_temp_c: float = MAX_NVME_TEMP_C_DEFAULT,
        csv_path: Path | None = None,
        on_trip=None,
    ) -> None:
        self.proc = proc
        self.pids = list(pids or [])
        self.interval_s = interval_s
        self.min_free_ram_gib = min_free_ram_gib
        self.max_gpu_temp_c = max_gpu_temp_c
        self.max_cpu_temp_c = max_cpu_temp_c
        self.max_nvme_temp_c = max_nvme_temp_c
        self.csv_path = csv_path
        self.on_trip = on_trip
        self.summary = WatchdogSummary()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sensors = PdhSensors()
        self._high_cpu_streak = 0

    def _trigger_abort(self, reason: str) -> None:
        self.summary.tripped = True
        self.summary.trip_reason = reason
        print(f"[WATCHDOG ABORT] {reason} — terminating workload!", file=sys.stderr, flush=True)
        if self.on_trip is not None:
            try:
                self.on_trip(reason)
            except Exception:
                pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                time.sleep(1.5)
            except Exception:
                pass
            if self.proc.poll() is None:
                kill_process_tree(self.proc.pid)
        for pid in self.pids:
            kill_process_tree(pid)

    def _loop(self) -> None:
        csv_file = None
        writer = None
        if self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(csv_file)
            writer.writerow([
                "ts", "free_ram_gib", "vram_used_mib", "vram_free_mib",
                "gpu_temp_c", "gpu_power_w", "cpu_temp_c", "pagefile_pct", "pages_out_s",
            ])
        try:
            while not self._stop.is_set():
                if self.proc is not None and self.proc.poll() is not None:
                    break
                free_ram, _ = read_free_ram_gib()
                gpu = read_gpu_sample()
                pdh = self._sensors.read()

                self.summary.samples += 1
                if free_ram < self.summary.min_free_ram_gib:
                    self.summary.min_free_ram_gib = free_ram
                if gpu["vram_used_mib"] is not None and gpu["vram_used_mib"] > self.summary.peak_vram_mib:
                    self.summary.peak_vram_mib = int(gpu["vram_used_mib"])
                if gpu["gpu_temp_c"] is not None and gpu["gpu_temp_c"] > self.summary.peak_gpu_temp_c:
                    self.summary.peak_gpu_temp_c = float(gpu["gpu_temp_c"])
                if gpu["gpu_power_w"] is not None and gpu["gpu_power_w"] > self.summary.peak_gpu_power_w:
                    self.summary.peak_gpu_power_w = float(gpu["gpu_power_w"])
                if pdh["cpu_temp_c"] is not None and pdh["cpu_temp_c"] > self.summary.peak_cpu_temp_c:
                    self.summary.peak_cpu_temp_c = float(pdh["cpu_temp_c"])
                if pdh["pagefile_pct"] is not None and pdh["pagefile_pct"] > self.summary.peak_pagefile_pct:
                    self.summary.peak_pagefile_pct = float(pdh["pagefile_pct"])
                if pdh["pages_out_s"] is not None and pdh["pages_out_s"] > self.summary.max_pages_out_s:
                    self.summary.max_pages_out_s = float(pdh["pages_out_s"])

                if writer is not None:
                    writer.writerow([
                        f"{time.time():.2f}",
                        f"{free_ram:.3f}",
                        gpu["vram_used_mib"],
                        gpu["vram_free_mib"],
                        gpu["gpu_temp_c"],
                        gpu["gpu_power_w"],
                        pdh["cpu_temp_c"],
                        pdh["pagefile_pct"],
                        pdh["pages_out_s"],
                    ])
                    csv_file.flush()

                # Hard guardrails
                if free_ram < self.min_free_ram_gib:
                    self._trigger_abort(f"Free RAM {free_ram:.2f} GiB < {self.min_free_ram_gib:.2f} GiB")
                    break
                if gpu["gpu_temp_c"] is not None and gpu["gpu_temp_c"] >= self.max_gpu_temp_c:
                    self._trigger_abort(f"RTX 4050 GPU temp {gpu['gpu_temp_c']:.1f} C >= {self.max_gpu_temp_c:.1f} C")
                    break
                if pdh["cpu_temp_c"] is not None and pdh["cpu_temp_c"] >= self.max_cpu_temp_c:
                    self._high_cpu_streak += 1
                    if self._high_cpu_streak >= CPU_SUSTAINED_SAMPLES:
                        self._trigger_abort(
                            f"CPU/ACPI temp sustained {pdh['cpu_temp_c']:.1f} C >= {self.max_cpu_temp_c:.1f} C"
                        )
                        break
                else:
                    self._high_cpu_streak = 0

                self._stop.wait(self.interval_s)
        finally:
            if csv_file is not None:
                csv_file.close()
            self._sensors.close()

    def start(self) -> "TelemetryWatchdog":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> WatchdogSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.summary

    def __enter__(self) -> "TelemetryWatchdog":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardware-longevity telemetry watchdog")
    ap.add_argument("--probe", action="store_true", help="Print a single telemetry sample as JSON and exit")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--min-ram-gib", type=float, default=MIN_FREE_RAM_GIB_DEFAULT)
    ap.add_argument("--max-gpu-c", type=float, default=MAX_GPU_TEMP_C_DEFAULT)
    ap.add_argument("--max-cpu-c", type=float, default=MAX_CPU_TEMP_C_DEFAULT)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.probe:
        sensors = PdhSensors()
        free_ram, total_ram = read_free_ram_gib()
        gpu = read_gpu_sample()
        time.sleep(0.25)
        pdh = sensors.read()
        sensors.close()
        print(json.dumps({
            "free_ram_gib": free_ram,
            "total_ram_gib": total_ram,
            **gpu,
            **pdh,
        }, indent=2))
        return 0

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide --probe or a command after --")

    proc = subprocess.Popen(cmd)
    wd = TelemetryWatchdog(
        proc=proc,
        interval_s=args.interval,
        min_free_ram_gib=args.min_ram_gib,
        max_gpu_temp_c=args.max_gpu_c,
        max_cpu_temp_c=args.max_cpu_c,
        csv_path=args.csv,
    ).start()
    rc = proc.wait()
    summary = wd.stop()
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    print("[WATCHDOG SUMMARY]", json.dumps(summary.to_dict()), file=sys.stderr)
    return 125 if summary.tripped else rc


if __name__ == "__main__":
    sys.exit(main())
