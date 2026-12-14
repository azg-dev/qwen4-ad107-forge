# AGENTS.md — Qwen4 AD107 Forge Engineering Reference

Authoritative project context, build rules, verified baselines, and hard guardrails for coding agents operating in `qwen4-ad107-forge` on **native Windows 11 x64** (never WSL2).

---

## 1. Hardware & Workspace Layout

- **GPU:** NVIDIA GeForce RTX 4050 Laptop (`AD107`, `sm_89`, 20 SMs, `6,141 MiB` GDDR6 192 GB/s, PCIe 4.0 x8 ~12 GB/s H2D, 77W cap) + Intel UHD iGPU.
- **CPU:** Intel Core i5-13420H (4 P-cores `EffClass 1` + 4 E-cores `EffClass 0`, AVX2 + AVX-VNNI + BMI2, no AVX-512).
- **RAM:** `1×16 GB` single-channel DDR5-5200 (`15.63 GiB` usable, `35.2 GB/s` read — `2.96×` faster than PCIe 4.0 x8).
- **Storage:** Secondary 1 TB PCIe 4.0 NVMe (`models/` directory junction) holding four verified `.basalt` packs (each with standalone `Q8_0` Engram + `DFlash2` + read-only `.prof`):
  - `Qwen4-35B-A3B-baseline.basalt` (`34.50 GiB`, `UD-IQ2_S`) + `.prof`
  - `Qwen4-35B-A3B-sc117-ablit.basalt` (`33.51 GiB`, `SC117 Abliterated UD-IQ2_XS`) + `.prof`
  - `Qwen4-35B-A3B-swift-gsqrco-iq3xxs.basalt` (`36.83 GiB`, `ukisai/Swift GSQ-RCO IQ3_XXS`) + `.prof`
  - `Qwen4-35B-A3B-panda1-writing.basalt` (`34.49 GiB`, `aicodeking2/panda-1` LoRA `r=64` spliced onto `UD-IQ2_S`) + `.prof`
- **Two Preserved Engine Builds:**
  - **Safe-Max 64K (`ad107-64k-safe-max`, `2c0ddeb35`):** `Basalt-Ada/bin-ada6-64k/` (based on `v0.7.2-ada.6+` / `cc07e2290` + `patches/ada6-64k/`). 64K-default CLI via `scripts/qwen4_profile_ctl.ps1` (with smart hot-swap + `-64k` aliases): `qwen4` (`basalt_ad107_64k.json`), `qwen4-ablit` (`basalt_ad107_64k_ablit.json`), `qwen4-swift` (`basalt_ad107_64k_swift_iq3.json`), `qwen4-writing` (`basalt_ad107_64k_writing.json`, chat defaults to `--mode fast`).
  - **Legacy 16K Fallback (`forge/ad107-raptorlake`, `4ba72801`):** `Basalt-Ada/bin-b79df2a0/` (based on `b79df2a0` + `patches/0001` & `0002`). Launched via `qwen4-16k` / `start-qwen4-16k.ps1` / `basalt_ad107.json`.

---

## 2. Hard Invariants & Build Rules (Do Not Violate)

1. **Never delete** `models/Qwen4-35B-A3B-baseline.basalt`, `models/Qwen4-35B-A3B-sc117-ablit.basalt`, `models/Qwen4-35B-A3B-swift-gsqrco-iq3xxs.basalt`, `models/Qwen4-35B-A3B-panda1-writing.basalt`, their `.prof` files, `Basalt-Ada/bin-b79df2a0/`, `basalt_ad107.json`, `basalt_ad107_64k.json`, `basalt_ad107_64k_ablit.json`, `basalt_ad107_64k_swift_iq3.json`, or `basalt_ad107_64k_writing.json`.
2. **Native Windows x64 only:** Zero WSL2 paths. Custom orchestration/chat/watchdog scripts (`ad107_forge.py`, `chat_qwen4.py`, `scripts/telemetry_watchdog.py`, `scripts/bench_64k_suite.py`) must remain **Python 3.10+ stdlib only** (`Basalt-Ada` server tooling uses `.venv` Python 3.12+).
3. **MSVC + Ninja Build Command (`-j 3` max on 16 GB RAM):**
   - Always stop `qwen4` / `qwen4-64k` before rebuilding so `basalt.exe` isn't locked.
   - Prepend `.venv\Scripts` to `PATH` **before** calling `vcvars64.bat`.
   - Always pass `-DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` (`/Z7`, avoids `mspdbsrv.exe` IPC errors), `-DCMAKE_CUDA_ARCHITECTURES=89`, `-DBASALT_MODELS=qwen4exp`, and `-j 3` (never `-j 8`, which OOMs `ptxas`).
4. **CUDA 13.4 DLL Path:** `basalt.exe` requires `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64` on `PATH` (`ad107_forge.py` injects this automatically).
5. **Windows WDDM Spin-Graph Rule:** Never allow CUDA kernels or `cudaMemcpyAsync` to launch *after* `cudaGraphLaunch` while the verify graph spins on `h_flag_` (`taps_hook_`, deferred `ba_thr` copies, `early_sample`). All three must remain guarded by `#ifdef _WIN32` (`patches/ada6-64k/0002-...`).
6. **VRAM / RAM / Thermal Ceilings (enforced by `scripts/telemetry_watchdog.py`):**
   - Keep `--vram-reserve-mib >= 512` (above `Basalt-Ada`'s `256 MiB` WDDM stall floor).
   - Hard aborts: `< 1.20 GiB` free RAM (daily target `>= 1.50 GiB`), `>= 82°C` GPU (daily target `<= 75°C`), sustained `>= 88°C` CPU.
   - Never enable `--expert-profile-save` in daily serving (`.prof` stays read-only).
   - Desktop VRAM hygiene: keep `brave.exe` on native dGPU (`GpuPreference=0;`) when using a dGPU-wired external monitor; close or offload non-browser VRAM hogs (e.g., `hex.exe`, which consumed `1.15 GiB` idle VRAM).

---

## 3. Verified Baselines (Reference Targets)

| Profile | VRAM State | Prefill (`tok/s`) | Conv Decode (`tok/s`) | Struct Decode (`tok/s`) | VRAM Slots / Hit% | Min Free RAM | Peak GPU / CPU | Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **16K (`v0.7.2-ada.6+`, `basalt-bench`)** | Clean (`5.2 GiB` free) | **`875.1`** (`pp4096`) | **`47.15`** | **`106.36`** (`7,230` tok) | `1,975` slots (`2.1 GiB`) | `2.38 GiB` | `59°C` / `72.1°C` | Watchdog `0` trips |
| **64K Paged `k8v4` (`basalt_ad107_64k.json`, Baseline `UD-IQ2_S`)** | Clean (`5.2 GiB` free) | **`1,006–1,061`** (`~54s` @ 58K) | **`32.1`** | **`35.1`** | `cuda0=3.6 GiB` / **`78.8%`** (`0.0%` SSD) | `1.76 GiB` | `59°C` / `72.1°C` | `POST /v1/trim` OK |
| **64K Paged `k8v4` (`basalt_ad107_64k_ablit.json`, SC117 `UD-IQ2_XS`)** | Clean (`5.1 GiB` free) | `953–986` (`~60s` @ 59K) | **`36.6`** | **`39.8`** | `cuda0=3.5 GiB` / **`81.9%`** (`0.0%` SSD) | `1.97 GiB` | `59°C` / `69.1°C` | `3/3` 61K NIAH · `85%` IFEval-20 |
| **64K Paged `k8v4` (`basalt_ad107_64k_swift_iq3.json`, Swift `GSQ-RCO IQ3_XXS`)** | Clean (`5.1 GiB` free) | `803–826` (`~72s` @ 59K) | **`33.9`** | **`35.6`** | `cuda0=3.6 GiB` / **`79.5%`** (`0.0%` SSD) | `1.86 GiB` | **`58°C`** / `71.1°C` | `1022/1022` verify · `-23.5%` `xhigh` think vs SC117 |
| **64K Paged `k8v4` (`basalt_ad107_64k_writing.json`, Panda-1 `LoRA r=64`)** | Clean (`5.1 GiB` free) | `920–937` (`~64s` @ 60K) | **`33.9`** (`32K`: `41.0`) | **`41.9`** (`32K`: `44.9`) | `cuda0=3.6 GiB` / **`83.3%`** (`0.0%` SSD) | `1.74 GiB` | `59°C` / `72.1°C` | `310/310` LoRA splice verified · `4/4` voice check |
| **64K Elastic `k8v4`** (no `--kv-resident`) | Clean (`5.2 GiB` free) | `973–1,060` (`~55s` @ 58K) | `31.0` | **`36.4`** | `cuda0=3.7 GiB` / `75.6%` (`0.0%` SSD) | `1.88 GiB` | `60°C` / `73.1°C` | Drops to `51.2K` if VRAM contested |
| **64K Paged `k8v4` (`basalt_ad107_64k.json`)** | Contested (`3.9 GiB` free) | `374–496` (`32K`: `498`) | `30.8` | `30.3` (`32K`: `35.9`) | `cuda0=2.4 GiB` / `64.4%` (`0.0%` SSD) | `2.47 GiB` | `60°C` / `81.1°C` | **`3/3` 61K NIAH PASS** |
| **16K (`b79df2a0` fallback)** | Contested (`3.9 GiB` free) | `507.1` (`pp4096`) | `45.17` | `89.38` | `941` slots (`5.5 GiB` RAM) | `1.88 GiB` | — | **541-prompt IFEval `81.70%`** |

---

## 4. Known Dead Ends (Do Not Repeat)

- **Hard P/E thread pinning (`--hybrid-pin`):** Regressed `-1.7%` to `-12.3%` across 3 topologies (`ExpertPool` lock-free work-stealing benefits from Gracemont AVX-VNNI E-cores under Windows 11 Thread Director).
- **Forced 0%-PCIe `dm_` on `IQ3` (`--dm-iq3`):** Regressed `-4.1%` to `-5.9%` (cost ~50 VRAM slots and removed useful `T=4..8` PCIe batch offload).
- **AD107 L2 `Streaming` persistence (`--l2-persist`):** Regressed `-3.9%` to `-12.4%` (`missProp=Streaming` evicted dense weights/KV/experts).
- **Trailing hit-rate `spec_k` clamp (`--hit-coupled-spec`):** Noise / `-0.3%` to `-0.6%` vs upstream `DraftPolicy`.
- **`--kv int8 --kv-resident 20480` at 64K:** `-47%` slower prefill (`200 tok/s`) and `-10%` slower decode (`27.7 tok/s`) than paged `k8v4`.
- **`--spec 0` (no DFlash2) at 64K:** `-15%` to `-20%` slower net decode (`25.2–26.8` vs `30.3–35.1 tok/s`), despite faster prefill when VRAM is contested.
- **`--kv nvfp4` at 64K on `sm_89`:** `-8%` slower decode (`29.2 / 32.7` vs `32.1 / 35.1 tok/s`) because Ada lacks native FP4 tensor cores.
- **`--kv-resident 40960`, `--pool-workers 7`, `--adapt-swaps 0/12/24` at 64K:** All regressed vs. default `k8v4 --kv-resident 20480`, `pool-workers 5`, and `adapt 1/96` (`--adapt-swaps 0` collapsed VRAM hit rate from `78.8%` to `26%`). Always pass `--conversation-cache-slots 0` alongside `--conversation-cache-mib 0` to truly disable `613 MiB` conversation parking.
