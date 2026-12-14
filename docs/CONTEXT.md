# Qwen4 AD107 Forge — Engineering Context & Blueprint

## 1. Mission & Delivered System

Engineer, compile, pack, A/B-benchmark, and verify a hardware-bespoke **`Qwen4-35B-A3B`** (`qwen4exp`) local inference engine and tooling stack on **native Windows 11 x64**, custom-built for the exact silicon physics of a 6 GB VRAM / 1×16 GB DDR5 laptop — scaling cleanly from a **16K max-throughput profile** (`45–104 tok/s`, `81.70%` strict IFEval) up to a **Safe-Max 65,536 (64K) long-context profile** (`30–36 tok/s`, `0.0%` SSD decode spill, `3/3` 61K NIAH recall, `58–60°C` GPU, `2.47 GiB` min free RAM).

### Delivered Stack
1. **Verified Native Binaries (`Basalt-Ada`, `sm_89` + `qwen4exp`):**
   - **Safe-Max 64K Build (`ad107-64k-safe-max`, `2c0ddeb35`):** Based on `Basalt-Ada` `v0.7.2-ada.6+` (`cc07e2290`: PR #2 `sm_89` fused HC + split GDN, PR #7 `k8v4` paged KV streaming, Ada FP8 `hc_fp8_mix_read`, `tier2` SSD/RAM adaptive policy, `POST /v1/trim`), with both `--compact-ram-floor` and the Windows WDDM spin-graph deadlock fixes ported (`patches/ada6-64k/`).
   - **Intact 16K Fallback (`forge/ad107-raptorlake`, `4ba72801`):** Preserved in `Basalt-Ada/bin-b79df2a0/` + `patches/0001-compact-ram-floor.patch` + `patches/0002-win32-wddm-deadlock-fix.patch`.
2. **Three Bitwise-Verified Model Packs (`models/`):**
   - **Baseline (`UD-IQ2_S`, `34.50 GiB`):** `Qwen4-35B-A3B-baseline.basalt` + standalone **`Q8_0` NVMe Engram** (`20.27 GiB`, 14× lower RMSE than bundled `IQ4_NL`) + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (`514.9 MiB`), verified `1022/1022` tensors (`0` differ), with read-only `.prof`.
   - **SC117 Abliterated (`UD-IQ2_XS`, `33.51 GiB`):** `Qwen4-35B-A3B-sc117-ablit.basalt` + `Q8_0` Engram + `DFlash2` + `.prof` (fastest 64K decode at `36.6–39.8 tok/s`, `3/3` 61K NIAH, `85%` strict IFEval-20).
   - **Swift (`GSQ-RCO IQ3_XXS`, `36.83 GiB`):** `Qwen4-35B-A3B-swift-gsqrco-iq3xxs.basalt` + `Q8_0` Engram + `DFlash2` + `.prof`, packed reproducibly via `scripts/convert_gsq_rco_to_basalt.py` (`1022/1022` tensors verified, `0` differ; `33.9–35.6 tok/s` at 64K with `0.0%` SSD spill, `-23.5%` fewer `xhigh` thinking tokens and `-11.2%` faster wall-clock vs `SC117`).
3. **Zero-Dependency Windows Tooling (Python 3.10+ stdlib only + native PowerShell):**
   - `ad107_forge.py` — Hardware audit, swap-safe auto-tuner, and multi-config server launcher (`--config` + optional `engine_exe`).
   - `qwen4-64k` / `qwen4-64k-ablit` / `qwen4-64k-swift` (`.ps1` + `.cmd` + `start-*.ps1`) — One-command Safe-Max 64K lifecycle controllers (`start|stop|restart|chat|trim|status|logs`).
   - `qwen4.ps1` / `qwen4.cmd` / `start-qwen4.ps1` / `try-qwen4.ps1` — One-command 16K fallback launchers.
   - `chat_qwen4.py` — Streaming SSE terminal chat UI (`<think>` separation, live TTFT + tok/s, `/mode code`, `/mode fast`, `/bench`, `/status`).
4. **Hardware-Longevity & Verification Harness (`scripts/`):**
   - `scripts/convert_gsq_rco_to_basalt.py` — Reproducible GSQ-RCO GGUF → Basalt-Ada v2 converter & bitwise verifier (20 BF16 `attn_k/v → Q8_0`, vocab padding compat, `blk.40` MTP drop, direct `Q8_0` Engram & `dflash2/data` streaming reuse).
   - `scripts/telemetry_watchdog.py` — 2s live monitor enforcing non-negotiable ceilings (`< 1.20 GiB` free RAM, `>= 82°C` GPU, sustained `>= 88°C` CPU).
   - `scripts/bench_64k_suite.py` — Real-corpus 16K/32K/64K sweep, `POST /v1/trim` verification, and 3-depth 61K NIAH runner.
   - `scripts/ifeval_runner.py` / `scripts/run_ifeval.ps1` — Stock `lm-eval` 541-prompt Google IFEval harness with half-second RAM/paging telemetry.

---

## 2. Target Silicon & Physical Constraints

| Subsystem | Observed Hardware / State | Engineering Design Response |
|---|---|---|
| **OS / Workspace** | Native Windows 11 x64 (`10.0.26300.0`) | Native Win32/WDDM/CUDA 13.4; zero WSL2 paths. |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (AD107, `sm_89`, 20 SMs, 80 4th-gen Tensor Cores, 24 MiB L2 reported by CUDA, **6,141 MiB GDDR6** 96-bit 192 GB/s, 77W cap, PCIe 4.0 x8 ~11.9–12.6 GB/s H2D, Driver `617.42`, CUDA `13.4.59`) | Desktop/external monitor (`Disp.A: On`) holds ~1.9–2.1 GiB at idle; `UserGpuPreferences` (`GpuPreference=1;`) moves browsers/Electron apps to Intel UHD iGPU. Enforce `--vram-reserve-mib 512` (above `256 MiB` WDDM stall floor). Use PR #7 paged `--kv k8v4 --kv-resident 20480` to fit 64K cleanly. |
| **CPU** | Intel Core i5-13420H (Raptor Lake-H: **4 P-cores** `EffClass 1` LPs `0–7` + **4 E-cores** `EffClass 0` LPs `8–11`, single L3, `AVX2 + AVX-VNNI + BMI2`, no AVX-512) | Dynamic lock-free work-stealing (`ExpertPool`) benefits from Gracemont E-cores' AVX-VNNI units under Windows 11 Intel Thread Director (hard pinning regressed `-1.7%` to `-12.3%` in ABBA testing). |
| **System RAM** | **1×16 GB DDR5-5600 @ 5200 MT/s** (single DIMM / single channel, **35.2 GB/s** measured read — `2.96×` faster than PCIe 4.0 x8), `15.63 GiB` usable | Enforce hard `< 1.20 GiB` free RAM abort (`>= 1.50 GiB` daily target). Combine `--compact-ram-floor` + `--checkpoint-pool-mib 256` + `--conversation-cache-mib 0` + `POST /v1/trim` to keep `2.47 GiB` free at 64K with zero swap thrashing. |
| **Storage** | Bare M.2 PCIe 4.0 NVMe slots (secondary 1 TB Kingston NV3 `SNV3S1000G` linked via `models/` junction) | Low-TBW discipline: direct-streamed `Q8_0` Engram, zero pagefile thrashing, read-only `.prof`, single incremental Ninja build dirs (`-j 3` to prevent `ptxas` OOM). |

---

## 3. Hard Hardware-Longevity Guardrails (Non-Negotiable)

- **Free Physical RAM:** Hard abort `< 1.20 GiB` (verified steady-state `2.47 GiB` at 64K, `1.74–2.08 GiB` at 16K).
- **RTX 4050 Core Temp:** Hard abort `>= 82°C`, daily target `<= 75°C` (verified **`58–60°C`** across sustained 64K runs).
- **CPU / ACPI Thermal Zone:** Hard abort sustained `>= 88°C` (verified `74–81°C` across sustained 64K runs).
- **Zero Hardware Mods:** No GPU/VRAM overclocking, no VBIOS flashing, no disabling thermal/power limits.
- **Build Hygiene:** Always build `Basalt-Ada` with `-j 3` (never `-j 8` on 16 GB RAM), `-DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded`, and `.venv\Scripts` on `PATH` before `vcvars64.bat`.

---

## 4. Empirical Verdicts Summary

For full numbers, see [BENCHMARKS.md](BENCHMARKS.md) and [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md):
- **Kept & Verified Wins:** `v0.7.2-ada.6+` (`+28.2%` `pp4096` prefill, PR #2 `sm_89` kernels, PR #7 paged `k8v4` KV streaming, `POST /v1/trim`), `--compact-ram-floor` (`+7.12%` pp / `+3.31%` struct / `+1.17%` conv), Windows WDDM spin-graph deadlock fix (`0` stalls across 541 IFEval + 8 stress turns + 3-depth 61K NIAH), `DFlash2 spec=8` (`+15–20%` net 64K decode over `spec=0`).
- **Reverted / Rejected After Testing:** `--hybrid-pin` (3 topologies, `-1.7%` to `-12.3%`), `--dm-iq3` (`-4.1%` to `-5.9%`), `--l2-persist` (`-3.9%` to `-12.4%`), `--hit-coupled-spec` (`-0.3%` to `-0.6%`), `int8 --kv-resident 20480` at 64K (`-47%` prefill vs `k8v4`), elastic `k8v4` without `--kv-resident` (`51,200` ceiling under desktop VRAM load).
