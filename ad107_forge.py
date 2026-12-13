#!/usr/bin/env python3
"""
ad107_forge.py — Hardware-aware audit, swap-safe auto-tuner, and server launcher
for Qwen4-35B-A3B (qwen4exp) on RTX 4050 Mobile (AD107, 6 GB) + i5-13420H + 16 GB DDR5.

Python 3.10+ standard library only.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASALT_DIR = ROOT / "Basalt-Ada"
BASALT_EXE = BASALT_DIR / "bin" / "basalt.exe"
BENCH_EXE = BASALT_DIR / "bin" / "basalt-bench.exe"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_MODEL = ROOT / "models" / "Qwen4-35B-A3B-baseline.basalt"
DEFAULT_PROF = ROOT / "models" / "Qwen4-35B-A3B-baseline.prof"
CONFIG_PATH = ROOT / "basalt_ad107.json"

MIN_FREE_RAM_ABORT_GIB = 1.20


# ------------------------------------------------------------------ Win32 Telemetry (stdlib ctypes)
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


def get_memory_stats() -> dict:
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))

    pi = PERFORMANCE_INFORMATION()
    pi.cb = ctypes.sizeof(pi)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
    ps = pi.PageSize
    gib = float(1 << 30)
    return {
        "ram_total_gib": round(ms.ullTotalPhys / gib, 2),
        "ram_avail_gib": round(ms.ullAvailPhys / gib, 2),
        "ram_load_pct": int(ms.dwMemoryLoad),
        "commit_total_gib": round((pi.CommitTotal * ps) / gib, 2),
        "commit_limit_gib": round((pi.CommitLimit * ps) / gib, 2),
        "commit_peak_gib": round((pi.CommitPeak * ps) / gib, 2),
        "system_cache_gib": round((pi.SystemCache * ps) / gib, 2),
    }


def get_gpu_stats() -> dict:
    info = {
        "name": "unknown",
        "vram_total_mib": -1,
        "vram_used_mib": -1,
        "vram_free_mib": -1,
        "temp_c": -1,
        "power_w": -1.0,
        "processes": [],
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        info["name"] = parts[0]
        info["vram_total_mib"] = int(float(parts[1]))
        info["vram_used_mib"] = int(float(parts[2]))
        info["vram_free_mib"] = int(float(parts[3]))
        info["temp_c"] = int(float(parts[4]))
        info["power_w"] = float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else -1.0
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            if line.strip():
                info["processes"].append(line.strip())
    except Exception:
        pass
    return info


def cuda_env() -> dict[str, str]:
    env = os.environ.copy()
    cuda_paths: list[str] = []
    # Prefer CUDA 13.4+ bin\x64 (required for cublas64_13.dll / cublasLt64_13.dll)
    for base in sorted(
        glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*"),
        reverse=True,
    ):
        x64 = os.path.join(base, "bin", "x64")
        bdir = os.path.join(base, "bin")
        if os.path.isdir(x64):
            cuda_paths.append(x64)
        if os.path.isdir(bdir):
            cuda_paths.append(bdir)
    if cuda_paths:
        env["PATH"] = ";".join(cuda_paths) + ";" + env.get("PATH", "")
    return env


def get_dimm_summary() -> list[str]:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_PhysicalMemory | ForEach-Object { \"$($_.DeviceLocator): $([math]::Round($_.Capacity/1GB))GB DDR5-$($_.ConfiguredClockSpeed)\" }",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        ).strip()
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return []


# ------------------------------------------------------------------ Subcommand: audit
def cmd_audit(_args: argparse.Namespace) -> int:
    gpu = get_gpu_stats()
    mem = get_memory_stats()
    dimms = get_dimm_summary()

    print("=== AD107 + Raptor Lake Live Silicon Audit ===")
    print(f"GPU        : {gpu['name']} ({gpu['temp_c']} C, {gpu['power_w']:.1f} W)")
    print(
        f"VRAM       : {gpu['vram_used_mib']} MiB used / {gpu['vram_total_mib']} MiB total "
        f"({gpu['vram_free_mib']} MiB free)"
    )
    if gpu["vram_used_mib"] > 500:
        print(
            "  [TIP] >500 MiB VRAM is occupied by desktop/display apps. To reclaim ~1.5+ GiB for hot MoE experts,\n"
            "        assign desktop apps (Antigravity, browsers, Electron apps) to 'Power saving (Intel UHD Graphics)'\n"
            "        in Windows Settings -> System -> Display -> Graphics."
        )
    if gpu["processes"]:
        print(f"GPU Procs  : {len(gpu['processes'])} resident")
        for p in gpu["processes"][:8]:
            print(f"             {p}")

    print(
        f"System RAM : {mem['ram_avail_gib']:.2f} GiB free / {mem['ram_total_gib']:.2f} GiB total "
        f"({mem['ram_load_pct']}% used)"
    )
    if dimms:
        print(f"DDR5 DIMMs : {len(dimms)} slot(s) -> {', '.join(dimms)}")
    print(
        f"Commit     : {mem['commit_total_gib']:.2f} GiB / {mem['commit_limit_gib']:.2f} GiB limit "
        f"(peak {mem['commit_peak_gib']:.2f} GiB, file cache {mem['system_cache_gib']:.2f} GiB)"
    )
    commit_ratio = mem["commit_total_gib"] / max(0.1, mem["commit_limit_gib"])
    if mem["ram_avail_gib"] < 6.0 or commit_ratio > 0.80:
        print("  [WARN] RAM headroom is tight — close heavy background apps or run `wsl --shutdown` before serving.")
    else:
        print("  [OK]   Zero-swap RAM headroom looks healthy.")

    print(f"Binary     : {BASALT_EXE} ({'OK' if BASALT_EXE.is_file() else 'MISSING'})")
    print(
        f"Model      : {DEFAULT_MODEL} "
        f"({f'{DEFAULT_MODEL.stat().st_size / (1<<30):.2f} GiB' if DEFAULT_MODEL.is_file() else 'MISSING'})"
    )
    print(
        f"Profile    : {DEFAULT_PROF} "
        f"({f'{DEFAULT_PROF.stat().st_size} B (read-only)' if DEFAULT_PROF.is_file() else 'MISSING'})"
    )
    return 0


# ------------------------------------------------------------------ Guarded Runner
def run_guarded_bench(engine_flags: list[str], model: Path, with_prefill: bool = False) -> dict:
    cmd = [
        str(BENCH_EXE),
        "--model",
        str(model),
        "-t",
        "conv,struct",
        "--seed",
        "42",
        "-o",
        "json",
    ]
    if with_prefill:
        cmd += ["-p", "4096"]
    cmd += ["--"] + engine_flags

    stop_evt = threading.Event()
    peak_vram = get_gpu_stats()["vram_used_mib"]
    min_ram = get_memory_stats()["ram_avail_gib"]
    aborted = False

    proc = subprocess.Popen(
        cmd,
        env=cuda_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def monitor() -> None:
        nonlocal peak_vram, min_ram, aborted
        while not stop_evt.is_set() and proc.poll() is None:
            av = get_memory_stats()["ram_avail_gib"]
            if av < min_ram:
                min_ram = av
            vr = get_gpu_stats()["vram_used_mib"]
            if vr > peak_vram:
                peak_vram = vr
            if av < MIN_FREE_RAM_ABORT_GIB:
                aborted = True
                print(
                    f"  [SWAP GUARD ABORT] Free RAM {av:.2f} GiB < {MIN_FREE_RAM_ABORT_GIB:.2f} GiB — terminating!",
                    flush=True,
                )
                try:
                    proc.terminate()
                    time.sleep(2.0)
                    if proc.poll() is None:
                        proc.kill()
                except Exception:
                    pass
                break
            time.sleep(0.5)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    t0 = time.time()
    out, err = proc.communicate()
    wall_s = round(time.time() - t0, 2)
    stop_evt.set()
    t.join(timeout=2.0)

    if aborted or proc.returncode != 0:
        return {
            "ok": False,
            "aborted_low_ram": aborted,
            "returncode": proc.returncode,
            "peak_vram_mib": peak_vram,
            "min_free_ram_gib": round(min_ram, 2),
            "wall_s": wall_s,
            "error": (err or out)[-600:],
        }

    data = json.loads(out)
    row = {
        "ok": True,
        "aborted_low_ram": False,
        "peak_vram_mib": peak_vram,
        "min_free_ram_gib": round(min_ram, 2),
        "wall_s": wall_s,
        "expert_slots": int(data.get("engine_info", {}).get("expert_slots", 0)),
        "ram_experts_mib": int(data.get("engine_info", {}).get("ram_experts_mib", 0)),
        "spill_experts": int(data.get("engine_info", {}).get("spill_experts", 0)),
    }
    for r in data["results"]:
        if r["test"] == "tg conv":
            row["conv_tps"] = round(r["tok_s"], 2)
            row["conv_hit_pct"] = round(r.get("hit_pct", 0.0), 1)
            row["conv_ms_win"] = round(r.get("ms_per_window", 0.0), 2)
        elif r["test"] == "tg struct":
            row["struct_tps"] = round(r["tok_s"], 2)
            row["struct_hit_pct"] = round(r.get("hit_pct", 0.0), 1)
            row["struct_ms_win"] = round(r.get("ms_per_window", 0.0), 2)
        elif r["test"] == "pp4096":
            row["pp4096_tps"] = round(r["engine_tok_s"], 1)
    row["score"] = round(0.55 * row.get("conv_tps", 0.0) + 0.45 * row.get("struct_tps", 0.0), 2)
    return row


# ------------------------------------------------------------------ Subcommand: tune
def cmd_tune(args: argparse.Namespace) -> int:
    model = Path(args.model).resolve()
    prof = Path(args.profile).resolve()
    if not model.is_file():
        print(f"ERROR: model not found: {model}", file=sys.stderr)
        return 1
    if not BENCH_EXE.is_file():
        print(f"ERROR: basalt-bench.exe not found: {BENCH_EXE}", file=sys.stderr)
        return 1

    # Bounded swap-safe candidate grid tailored to RTX 4050 6 GB (WDDM >= 512 MiB VRAM reserve) + 16 GB DDR5 + verified --compact-ram-floor
    # Note: --kv k8v4 is mutually exclusive with --kv-resident; --kv int8 supports --kv-resident (>=20480)
    candidates = [
        {
            "name": "k8v4_vram512_ram512_spec8",
            "kv": "k8v4",
            "kv_resident": 0,
            "max_context": 16384,
            "vram_reserve_mib": 512,
            "ram_reserve_mib": 512,
            "spec": 8,
            "compact_ram_floor": True,
        },
        {
            "name": "k8v4_vram512_ram768_spec8",
            "kv": "k8v4",
            "kv_resident": 0,
            "max_context": 16384,
            "vram_reserve_mib": 512,
            "ram_reserve_mib": 768,
            "spec": 8,
            "compact_ram_floor": True,
        },
        {
            "name": "k8v4_vram640_ram768_spec8",
            "kv": "k8v4",
            "kv_resident": 0,
            "max_context": 16384,
            "vram_reserve_mib": 640,
            "ram_reserve_mib": 768,
            "spec": 8,
            "compact_ram_floor": True,
        },
        {
            "name": "k8v4_vram512_ram768_spec6",
            "kv": "k8v4",
            "kv_resident": 0,
            "max_context": 16384,
            "vram_reserve_mib": 512,
            "ram_reserve_mib": 768,
            "spec": 6,
            "compact_ram_floor": True,
        },
        {
            "name": "int8_kvres20480_vram512_ram768_spec8",
            "kv": "int8",
            "kv_resident": 20480,
            "max_context": 32768,
            "vram_reserve_mib": 512,
            "ram_reserve_mib": 768,
            "spec": 8,
            "compact_ram_floor": True,
        },
    ]

    print(f"=== AD107 Forge Swap-Safe Auto-Tuner ({len(candidates)} candidates, RAM abort < {MIN_FREE_RAM_ABORT_GIB:.2f} GiB) ===", flush=True)
    results = []
    for idx, c in enumerate(candidates, 1):
        flags = [
            "--kv", c["kv"],
            "--max-context", str(c["max_context"]),
            "--checkpoint-pool-mib", "256",
            "--vram-reserve-mib", str(c["vram_reserve_mib"]),
            "--ram-reserve-mib", str(c["ram_reserve_mib"]),
            "--drafter", "dflash2",
            "--spec", str(c["spec"]),
        ]
        if c["kv_resident"] > 0:
            flags += ["--kv-resident", str(c["kv_resident"])]
        if c["compact_ram_floor"]:
            flags.append("--compact-ram-floor")
        if prof.is_file():
            flags += ["--expert-profile", str(prof)]

        print(f"[{idx}/{len(candidates)}] Testing {c['name']} ...", flush=True)
        res = run_guarded_bench(flags, model, with_prefill=False)
        entry = {**c, "flags": flags, "metrics": res}
        results.append(entry)
        if res["ok"]:
            print(
                f"  -> PASS | conv={res['conv_tps']} t/s ({res['conv_hit_pct']}% hit) | "
                f"struct={res['struct_tps']} t/s | slots={res['expert_slots']} VRAM / "
                f"{res['ram_experts_mib']} MiB RAM / {res['spill_experts']} SSD | "
                f"peakVRAM={res['peak_vram_mib']} MiB | minRAM={res['min_free_ram_gib']} GiB | score={res['score']}",
                flush=True,
            )
        else:
            print(
                f"  -> SKIP/ABORT | aborted_low_ram={res['aborted_low_ram']} rc={res['returncode']} "
                f"minRAM={res['min_free_ram_gib']} GiB",
                flush=True,
            )

    passing = [r for r in results if r["metrics"]["ok"] and r["metrics"]["min_free_ram_gib"] >= MIN_FREE_RAM_ABORT_GIB]
    if not passing:
        print("ERROR: No candidate passed swap-safe guard!", file=sys.stderr)
        return 2

    winner = max(passing, key=lambda r: r["metrics"]["score"])
    print(f"\n=== WINNER: {winner['name']} (score={winner['metrics']['score']}) ===", flush=True)
    print("Running final verification pass with pp4096 prefill ...", flush=True)
    final_metrics = run_guarded_bench(winner["flags"], model, with_prefill=True)
    print(f"Final verified metrics: {json.dumps(final_metrics)}", flush=True)

    cfg = {
        "schema": "ad107_forge_v1",
        "hardware": {
            "gpu": get_gpu_stats()["name"],
            "ram_total_gib": get_memory_stats()["ram_total_gib"],
        },
        "model": str(model),
        "profile": str(prof) if prof.is_file() else "",
        "quant_tag": "UD-IQ2_S+Q8_0_Engram",
        "winner_name": winner["name"],
        "server": {
            "host": "0.0.0.0",
            "port": 8080,
        },
        "engine_flags": winner["flags"],
        "winner_params": {k: v for k, v in winner.items() if k not in ("flags", "metrics")},
        "final_metrics": final_metrics,
        "sweep_results": [
            {"name": r["name"], "metrics": r["metrics"]} for r in results
        ],
    }
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved winning config to {CONFIG_PATH}", flush=True)
    return 0


def _resolve_repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


# ------------------------------------------------------------------ Subcommand: serve
def cmd_serve(args: argparse.Namespace) -> int:
    cfg_path = _resolve_repo_path(args.config) if getattr(args, "config", None) else CONFIG_PATH
    if not cfg_path.is_file():
        print(
            f"ERROR: {cfg_path} not found. Run `python ad107_forge.py tune` "
            "or copy `basalt_ad107.example.json` to `basalt_ad107.json` first.",
            file=sys.stderr,
        )
        return 1
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = _resolve_repo_path(cfg["model"])
    prof = _resolve_repo_path(cfg["profile"]) if cfg.get("profile") else Path("")
    basalt_exe = _resolve_repo_path(cfg["engine_exe"]) if cfg.get("engine_exe") else BASALT_EXE
    host = args.host or cfg.get("server", {}).get("host", "0.0.0.0")
    port = int(args.port or cfg.get("server", {}).get("port", 8080))

    mem = get_memory_stats()
    gpu = get_gpu_stats()
    print(f"[ad107_forge] Launching Qwen4-35B-A3B ({cfg.get('winner_name')}) on http://{host}:{port}/v1", flush=True)
    print(
        f"[ad107_forge] Live headroom: VRAM free={gpu['vram_free_mib']} MiB ({gpu['vram_used_mib']} used) | "
        f"RAM avail={mem['ram_avail_gib']:.2f}/{mem['ram_total_gib']:.2f} GiB | "
        f"Commit={mem['commit_total_gib']:.2f}/{mem['commit_limit_gib']:.2f} GiB",
        flush=True,
    )
    if mem["ram_avail_gib"] < 7.0:
        print(
            "[ad107_forge] WARNING: Free physical RAM is below 7.0 GiB — consider closing heavy apps or running "
            "`wsl --shutdown` for optimal zero-swap throughput.",
            flush=True,
        )
    if gpu["vram_used_mib"] > 500:
        print(
            f"[ad107_forge] TIP: {gpu['vram_used_mib']} MiB VRAM is held by desktop apps. Moving desktop apps to "
            "Intel UHD iGPU in Windows Graphics Settings frees ~1.5+ GiB for hot MoE experts.",
            flush=True,
        )

    # Filter out any --expert-profile-save to guarantee read-only .prof in daily serving
    engine_flags = []
    raw_flags = list(cfg["engine_flags"])
    i = 0
    while i < len(raw_flags):
        if raw_flags[i] == "--expert-profile-save":
            i += 2
            continue
        if raw_flags[i] == "--expert-profile" and i + 1 < len(raw_flags):
            ep = _resolve_repo_path(raw_flags[i + 1])
            if ep.is_file():
                engine_flags += ["--expert-profile", str(ep)]
            i += 2
            continue
        engine_flags.append(raw_flags[i])
        i += 1
    if prof.is_file() and "--expert-profile" not in engine_flags:
        engine_flags += ["--expert-profile", str(prof)]

    py_exe = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
    cmd = [
        str(basalt_exe),
        "serve",
        str(model),
        "--python",
        py_exe,
        "--host",
        host,
        "--port",
        str(port),
    ] + engine_flags

    print("[ad107_forge] Command:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=cuda_env())


def main() -> int:
    ap = argparse.ArgumentParser(description="AD107 + Raptor Lake Qwen4-35B-A3B Forge CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit", help="Inspect live RTX 4050 VRAM, DDR5 RAM, commit charge, and files")

    p_tune = sub.add_parser("tune", help="Run bounded swap-safe tuning sweep and write basalt_ad107.json")
    p_tune.add_argument("--model", default=str(DEFAULT_MODEL))
    p_tune.add_argument("--profile", default=str(DEFAULT_PROF))

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible server using a forge config JSON")
    p_serve.add_argument("--config", default=str(CONFIG_PATH), help="Path to config JSON (default: basalt_ad107.json)")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    args = ap.parse_args()
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "tune":
        return cmd_tune(args)
    if args.cmd == "serve":
        return cmd_serve(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
