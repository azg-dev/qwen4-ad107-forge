# Qwen4 AD107 Forge

**Hardware-bespoke local inference stack for `Qwen4-35B-A3B` at up to 65,536 (64K) context on 6 GB VRAM / 16 GB RAM Windows 11 laptops.**

Built on [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.7.2-ada.6+`, `sm_89`, `qwen4exp`), engineered, patched, and ABBA-verified specifically for an **NVIDIA GeForce RTX 4050 Laptop GPU (AD107, 6 GB GDDR6, PCIe 4.0 x8)** + **Intel Core i5-13420H (4P + 4E, AVX-VNNI)** + **1×16 GB single-channel DDR5-5200** + **PCIe 4.0 NVMe SSD** — running a 35B MoE model with a **Q8_0 NVMe Engram** and **DFlash2 speculative decoding** at **47–106 tok/s (16K)** and **32–36 tok/s @ >1,000 tok/s prefill (64K)** with **`81.70%` strict IFEval**, **`3/3` verbatim 61K NIAH recall**, **`59°C` peak GPU**, and **zero Windows pagefile swap thrashing**.

## Demo

https://github.com/user-attachments/assets/f4f642df-f224-4329-8579-9e9cd1687e36

---

## Headline Verified Achievements (6 GB VRAM · 1×16 GB DDR5 · Native Windows 11)

| Capability / Metric | Verified Result | Workload & Hardware Proof |
| :--- | :---: | :--- |
| **Safe-Max 64K Context (`65,536` tok)** | **`1,006–1,061 tok/s` prefill · `32.1` conv / `35.1` struct tok/s** | Real non-repetitive C++/CUDA corpus (`57.7K` prompt, `~54s` prefill), **`78.8%` VRAM hit, `0.0%` SSD spill**, `5.2 GiB` free VRAM |
| **16K Peak (`v0.7.2-ada.6+`, `basalt-bench`)** | **`875.1 tok/s` `pp4096` · `47.15` conv · `106.36 tok/s` struct** | **`+78.7%` prefill vs stock `b79df2a0`**, `1,975` VRAM expert slots (`2.1 GiB`), `59.0°C` GPU, `72.1°C` CPU |
| **3-Depth 61K Needle-in-a-Haystack** | **`3 / 3` Exact Verbatim Recall** (`10%`, `50%`, `90%`) | `61,121–61,130` tok real code/doc haystacks, `temp=0`, zero NaN/`!!!!`/loops, `58°C` GPU, `2.47 GiB` min free RAM |
| **Full Google IFEval (541 Prompts)** | **`81.70%` Prompt-Strict · `87.17%` Inst-Strict** | `442/541` strict (`454/541` / `83.92%` loose), `541/541` HTTP 200, `39.87 tok/s` mean over `1h44m`, `1.74 GiB` min RAM |
| **Live OpenAI API Stress Test (16K)** | **Up to `104.8 tok/s` · `331–672 ms` TTFT · `87.9%` VRAM hit** | `8/8` continuous turns (`1,178` tok in `46s`), zero WDDM stalls |
| **Hardware Longevity & Swap Safety** | **`58–60°C` GPU · `72–81°C` CPU · `1.76–2.47 GiB` min RAM** | Monitored across `1,300+` 2s telemetry samples (`scripts/telemetry_watchdog.py`), `0` trips, flat `2.3–2.7%` pagefile |

> **Desktop VRAM Hygiene:** Closing idle GPU-resident background apps (e.g., `hex.exe` holding `1.15 GiB` Vulkan VRAM) while leaving Brave on native dGPU (`24 MiB`, zero cross-adapter lag) increased free VRAM from `3.9 GiB` to **`5.2 GiB`**, jumping `pp4096` from `650.2 → 875.1 tok/s`, `tg struct` from `73.1 → 106.4 tok/s`, and 64K prefill from `374–386 → 1,006–1,061 tok/s` (`9,216`-token chunks).

---

## Performance Progression: Stock Baseline → Tuned 16K → Safe-Max 64K

Measured on native Windows 11 x64 (`CUDA 13.4.59`, `MSVC 19.44`, Driver `617.42`) while desktop apps occupied `~1.9–2.1 GiB` VRAM (`Disp.A: On`):

| Profile / Engine | Max Ctx | Prefill (`tok/s`) | Conv Decode (`tok/s`) | Struct Decode (`tok/s`) | GPU Hit / SSD Spill | Peak VRAM / Min Free RAM | Peak GPU / CPU Temp | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 0: Stock `b79df2a0`** (cold, no `.prof`) | `16K` | — | `33.0` | `73.7` | `—` / `5,224` SSD | `5,736 MiB` / `2.62 GiB` | — | `basalt-bench` |
| **Checkpoint 1: Stock `b79df2a0`** (`+ .prof`) | `16K` | `489.8` (`pp4096`) | `37.64` | `81.72` | `55.5–65.2%` / `5,164` SSD | `5,700 MiB` / `2.15 GiB` | — | `basalt-bench` |
| **Tuned 16K (`b79df2a0` + `0001`/`0002`)** | `16K` | `507.1` (`+3.5%`) | **`45.17`** (`+20.0%`) | **`89.38`** (`+9.4%`) | `55.4–68.8%` / `4,518` SSD | `5,757 MiB` / `1.88 GiB` | — | **IFEval `81.70%` (`541/541`)** |
| **Upgraded 16K (`v0.7.2-ada.6+` + `0001`/`0002`)** | `16K` | **`650.2`** (**`+32.7%`**) | `38.05` (`67.8 ms/win`) | `73.14` (`7,230` tok) | `—` / `4,591` SSD | `5,549 MiB` / `1.72 GiB` | `60.0°C` / `77.1°C` | Watchdog `0` trips |
| **64K Head-to-Head: `int8` + `--kv-resident 20480`** | `64K` | `200.0` (`295s` @ 59K) | `30.1` (`32K`) | `27.7` (`64K`) | `55.7%` / `0.0%` | `5,548 MiB` / `2.26 GiB` | `60.0°C` / `82.1°C` | Lost (`-47%` pp) |
| **64K Ablation: `k8v4` + `--kv-resident 20480` + `spec=0`** | `64K` | **`772–797`** (`69.5s` @ 54K) | `26.8` (`64K`) | `25.2` (`64K`) | `68.7–73.1%` / `0.0–0.1%` | `5,447 MiB` / `2.18 GiB` | `60.0°C` / `74.1°C` | Lost (`-15%` tg) |
| **Safe-Max 64K (Contested `3.9 GiB` VRAM, `k8v4` + `kv-res 20480`)** | `64K` | `374–496` (`32K`: `498`) | `30.8` (`64K`) | `30.3` (`64K`) / `35.9` (`32K`) | `60.7–64.4%` / **`0.0%`** | `5,543 MiB` / **`2.47 GiB`** | `60.0°C` / `81.1°C` | **`3/3` 61K NIAH PASS** |
| **Uncontested 16K (`v0.7.2-ada.6+`, `5.2 GiB` VRAM)** | `16K` | **`875.1`** (**`+78.7%`**) | **`47.15`** | **`106.36`** (`7,230` tok) | `1,975` slots / `3,491` SSD | `5,503 MiB` / **`2.38 GiB`** | **`59.0°C`** / **`72.1°C`** | Watchdog `0` trips |
| **Uncontested 64K Elastic (`k8v4`, no `kv-res`, `5.2 GiB` VRAM)** | `64K` | **`973–1,060`** (`~55s` @ 58K) | `31.0` (`64K`) | **`36.4`** (`64K`) | `72.7–75.6%` / **`0.0%`** | `5,508 MiB` / `1.88 GiB` | `60.0°C` / `73.1°C` | Watchdog `0` trips |
| **Uncontested 64K Winner (`k8v4` + `kv-res 20480`, `5.2 GiB` VRAM)** | **`64K`** | **`1,006–1,061`** (`~54s` @ 58K) | **`32.1`** (`64K`) | **`35.1`** (`64K`) | **`77.6–78.8%`** / **`0.0%`** | **`5,501 MiB`** / `1.76 GiB` | **`59.0°C`** / **`72.1°C`** | **`3/3` 61K NIAH PASS** |

> *Note on 16K decode comparison:* Under contested VRAM (`3.9 GiB` free), `v0.7.2-ada.6+` reads `38.05 / 73.14` vs. `b79df2a0`'s `45.17 / 89.38` due to fewer VRAM expert slots (`868` vs `941` at `--vram-reserve-mib 512`), exact Leviathan rejection sampling, and an updated `7,230`-token `tg struct` fixture. Once `5.2 GiB` VRAM is free (`1,975` slots), `v0.7.2-ada.6+` surpasses `b79df2a0` across **every** metric (`875.1` pp4096, `47.15` conv, `106.36 tok/s` struct). Both `qwen4` (16K) and `qwen4-64k` (64K) remain available.
>
> **Full empirical data:** Every 4-arm ABBA patch experiment (including all reverted attempts), the complete 16K/32K/64K KV & drafter sweep matrix, 3-depth 61K NIAH transcripts, 8-turn live API stress test, and 541-prompt IFEval breakdown live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

---

## Five Breakthroughs That Make 35B @ 64K Work on 6 GB / 16 GB

Generic local-LLM configs assume 12–24 GB VRAM, 32–64 GB RAM, and PCIe x16. On an RTX 4050 6 GB + 1×16 GB DDR5 laptop, five concrete systems discoveries unlock this stack:

1. **Paged `k8v4` KV Streaming (Basalt-Ada PR #7, commit `cc07e2290`):** Without `--kv-resident`, full-VRAM elastic `k8v4` hits a `51,200`-token ceiling whenever desktop apps hold ~1.9 GiB VRAM. Streaming far KV from pinned RAM while keeping `20,480` hot cells (`~159 MiB`) in VRAM unlocks the full **`65,536`-token** window, beats `int8 --kv-resident 20480` by **+87% on 64K prefill** and **+10% on 64K decode**, keeps **`0.0%` SSD expert spill** during decode, and preserves **`2.47 GiB`** free physical RAM.
2. **`--compact-ram-floor` (`patches/ada6-64k/0001-...` & `patches/0001-compact-ram-floor.patch`):** Upstream `Basalt-Ada` stacks `3.5 GiB` of desktop post-plan cushions plus a `4,096 MiB` default checkpoint pool on top of `--ram-reserve-mib`. Trimming those cushions under DirectDecode and pairing with `--checkpoint-pool-mib 256` + `--conversation-cache-mib 0` reclaims **~4.4 GiB of DDR5** for hot MoE experts (`+7.12%` prefill, `+3.31%` struct, `+1.17%` conv in isolated 4-arm ABBA testing) while keeping `1.7–2.5 GiB` free RAM.
3. **Windows 11 WDDM Spin-Graph Deadlock Fix (`patches/ada6-64k/0002-...` & `patches/0002-win32-wddm-deadlock-fix.patch`):** On Windows 11 WDDM (`CUDA 13.4`), launching CUDA work (`dflash2.commit_after` in `taps_hook_`, `ba_thr` deferred adaptive `cudaMemcpyAsync`, or `early_sample`'s `sample_tokens_probe`) *after* `cudaGraphLaunch` while the verify graph spins on `h_flag_` can deadlock WDDM submission for 60 seconds. Guarding all three sites on `#ifdef _WIN32` eliminates 100% of live serving hangs while keeping full `DFlash2` + adaptive swap throughput (`541/541` IFEval + `8/8` stress turns + `3/3` 61K NIAH with zero stalls).
4. **High-Precision `Q8_0` NVMe Engram + `DFlash2` Speculative Decoding:** Packs Unsloth's `UD-IQ2_S` backbone (`13.06 GiB`) with the standalone **`Q8_0` Engram** (`20.27 GiB`, 14× lower RMSE than bundled `IQ4_NL`) streamed directly from PCIe 4.0 NVMe without RAM bloat, paired with `RadixArk/Qwen4-35B-A3B-Dflash2` (`spec=8`, verified **+15% to +20% faster net decode** than `spec=0` even at 64K) and a read-only routing profile (`.prof`).
5. **Evidence-Only Engineering + Active Hardware-Longevity Watchdog:** Every candidate C++/CUDA patch was gated by deterministic correctness checks and symmetric 4-arm ABBA testing (`A1 → B1 → B2 → A2`). Ideas that regressed on real Raptor Lake + AD107 silicon (hard P/E thread pinning, forced 0%-PCIe `dm_` on `IQ3`, L2 `Streaming` persistence, trailing hit-rate `spec_k` clamping) were **reverted** and documented. Long runs are protected by `scripts/telemetry_watchdog.py` (instant abort on `< 1.20 GiB` RAM, `>= 82°C` GPU, or sustained `>= 88°C` CPU) and `POST /v1/trim` (reclaiming up to `+2,066 MiB` RAM between requests).

---

## Four Side-by-Side 64K Local Profiles (`v0.7.2-ada.6+`, Uncontested VRAM)

All four packs share the identical `k8v4 --kv-resident 20480` 64K engine build, standalone `Q8_0` Engram, `DFlash2` (`spec=8`), and `0.0%` live SSD decode spill (full breakdown & writing/coding evaluations in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#8-four-way-local-profile-scorecard-baseline-vs-sc117-vs-swift-vs-panda-1-writing)):

| Local Profile | Launcher | Pack Size (`experts`) | 32K Prefill / Conv / Struct | 64K Prefill / Conv / Struct | 64K VRAM Hit / SSD | Min Free RAM / Peak GPU | Highlights |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`UD-IQ2_S`)** | `qwen4` | `34.50 GiB` (`10.67 GiB`) | `946–966` / `33.2` / `38.2 tok/s` | **`1,006–1,061`** / `32.1` / `35.1 tok/s` | `78.8%` / `0.0%` | `1.76 GiB` / `59°C` | `81.70%` 541-prompt IFEval · `3/3` 61K NIAH |
| **SC117 (`UD-IQ2_XS`)** | `qwen4-ablit` | `33.51 GiB` (`9.48 GiB`) | **`1,000`** / `38.9` / `42.7 tok/s` | `953–986` / **`36.6`** / `39.8 tok/s` | `81.9%` / `0.0%` | **`1.97 GiB`** / `59°C` | Fastest 64K conv · `3/3` 61K NIAH · `85%` IFEval-20 |
| **Swift (`GSQ-RCO IQ3_XXS`)** | `qwen4-swift` | `36.83 GiB` (`11.28 GiB`) | `770` / `31.7` / `37.1 tok/s` | `803–826` / `33.9` / `35.6 tok/s` | `79.5%` / `0.0%` | `1.86 GiB` / **`58°C`** | Tighter `xhigh` reasoning (`-23.5%` think tokens vs `SC117`) |
| **Panda-1 Writing (`LoRA r=64`)** | `qwen4-writing` | `34.49 GiB` (`10.67 GiB`) | `925–959` / **`41.0`** / **`44.9 tok/s`** | `920–937` / `33.9` / **`41.9 tok/s`** | **`83.3%`** / `0.0%` | `1.74 GiB` / `59°C` | Human prose voice (thinking OFF default) · `0.0%` SSD spill |

---

## Daily Usage (64K-Default Profiles + Smart Hot-Swap + 16K Fallback)

All profiles serve on `http://127.0.0.1:8080/v1` (OpenAI- and Anthropic-compatible) and can be controlled globally once the repo folder is on your User `PATH`. Running `<profile>` toggles that model ON/OFF; calling a different `<profile>` (or `<profile> start` / `<profile> chat`) while another profile is active automatically hot-swaps cleanly (stops the old server, waits for full VRAM release, and loads the requested model). Backward-compatible `qwen4-64k*` aliases are preserved.

```powershell
# Primary 64K-default profiles (65,536 context, k8v4 paged KV, v0.7.2-ada.6+)
qwen4                  # Baseline UD-IQ2_S: toggle (or start|stop|restart|chat|trim|status|logs)
qwen4-ablit            # SC117 Abliterated UD-IQ2_XS: same commands
qwen4-swift            # Swift GSQ-RCO IQ3_XXS: same commands
qwen4-writing          # Panda-1 Writing (LoRA r=64): same commands (`chat` defaults to --mode fast / thinking OFF)
.\start-qwen4.ps1 / .\start-qwen4-ablit.ps1 / .\start-qwen4-swift.ps1 / .\start-qwen4-writing.ps1  # Foreground

# Explicit legacy 16K fallback (16,384 context, b79df2a0) & backward-compatible -64k shims
qwen4-16k              # Legacy 16K fallback (same commands)
qwen4-64k / qwen4-64k-ablit / qwen4-64k-swift / qwen4-64k-writing  # Thin aliases -> 64K-default commands
.\try-qwen4.ps1        # One-command auto-start + chat launcher

# Hardware audit, swap-safe tuning & telemetry
python .\ad107_forge.py audit                 # Live RTX 4050 VRAM, DDR5 DIMMs & commit check
python .\scripts\telemetry_watchdog.py --probe # Instant RAM / GPU / CPU / paging snapshot
python .\ad107_forge.py tune                  # Re-run swap-safe 16K parameter sweep
```

### OpenAI-Compatible Endpoint
- **Base URL:** `http://127.0.0.1:8080/v1` (works with Continue, Open WebUI, Cline, OpenCode, Python `openai` SDK)
- **API Key:** `not-needed` (any non-empty string)
- **Model ID:** query `GET http://127.0.0.1:8080/v1/models`
- **Memory Trim Endpoint:** `POST http://127.0.0.1:8080/v1/trim` (reclaims ~`250–2,066 MiB` of idle host RAM between long-context requests; verified up to `+1,497 MiB` on Baseline, `+1,862 MiB` on SC117, and `+2,066 MiB` on Swift)

---

## Reproducing From Scratch (Native Windows 11 x64)

### 1. Prerequisites
- **OS:** Native Windows 11 x64 (do not run from WSL2)
- **GPU:** NVIDIA Ada Lovelace (`sm_89`, e.g., RTX 4050/4060/4070 Mobile) with current driver
- **Toolchain:** Git for Windows, Visual Studio 2022 Build Tools (`Desktop development with C++`), CUDA Toolkit 13.4+, Python 3.12+
- **Disk Space:** ~75 GB free on a PCIe NVMe SSD during conversion (~35 GB after raw GGUF cleanup)

### 2. Clone, Patch & Build `Basalt-Ada` (`v0.7.2-ada.6+` Safe-Max 64K)

```powershell
git clone https://github.com/nethangabrielb/qwen4-ad107-forge.git
cd qwen4-ad107-forge

python -m venv .venv
.\.venv\Scripts\pip install cmake ninja huggingface_hub hf_transfer

git clone https://github.com/KurrynDev13/Basalt-Ada.git
cd Basalt-Ada
git checkout cc07e2290
git apply ..\patches\ada6-64k\0001-perf-qwen4exp-port-compact-ram-floor-to-v0.7.2-ada.6.patch
git apply ..\patches\ada6-64k\0002-fix-qwen4exp-serve-port-Windows-WDDM-spin-graph-dead.patch
..\.venv\Scripts\pip install -r requirements.txt
```

Compile with MSVC x64 + Ninja (set `.venv\Scripts` on `PATH` **before** calling `vcvars64.bat`, and cap `-j 3` on 16 GB RAM so parallel `ptxas` jobs never OOM):

```cmd
set "PATH=%CD%\..\.venv\Scripts;%PATH%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build-ada6-64k -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
cmake --build build-ada6-64k --target basalt basalt-bench -j 3
```

*(To reproduce the legacy `b79df2a0` 16K build instead, checkout `b79df2a0` and apply `patches/0001-compact-ram-floor.patch` + `patches/0002-win32-wddm-deadlock-fix.patch`.)*

### 3. Pack `Qwen4-35B-A3B` (`UD-IQ2_S` + `Q8_0` Engram + `DFlash2`)

> **Low-SSD-wear tip:** Download only shard `00001-of-00002.gguf` of `UD-IQ2_S` (`13.06 GiB`), standalone `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`20.27 GiB`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.74 GiB`). On tight `C:` drives, link a secondary NVMe via `mklink /J models D:\Qwen4-models`.

1. Download from `unsloth/Qwen4-35B-A3B-GGUF` and `RadixArk/Qwen4-35B-A3B-Dflash2`.
2. Stamp the `Q8_0` Engram as split `2/2` via `engram/set_split.py`, convert with `Basalt-Ada/tools/convert/convert.py` (`--no-vision --compat-bf16` + DFlash2) into `models/Qwen4-35B-A3B-baseline.basalt`, and verify bitwise (`convert.py --verify` → `1022/1022` tensors, `0` differ).
3. Generate a one-time routing profile `models/Qwen4-35B-A3B-baseline.prof` (`--expert-profile-save`; never enabled in daily serving).
4. Copy `basalt_ad107_64k.example.json` → `basalt_ad107_64k.json` (and `basalt_ad107.example.json` → `basalt_ad107.json`) and launch `qwen4 chat`.

*(To pack `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`, use [scripts/convert_gsq_rco_to_basalt.py](scripts/convert_gsq_rco_to_basalt.py). To splice a dense/attention/GDN PEFT LoRA such as `aicodeking2/panda-1` directly into `baseline.basalt` without re-downloading GGUFs, use [scripts/merge_lora_into_basalt.py](scripts/merge_lora_into_basalt.py) with `--verify`.)*

---

## Repository Layout

```text
qwen4-ad107-forge/
├── README.md                              # Project overview, verified 64K/16K/IFEval/NIAH benchmarks & setup
├── LICENSE                                # MIT License
├── .gitignore / .gitattributes            # Excludes local binaries/models/configs; locks .patch to LF
├── ad107_forge.py                         # Hardware audit, swap-safe auto-tuner & multi-config server launcher
├── chat_qwen4.py                          # Streaming terminal chat UI (<think> separation + live TTFT & tok/s)
├── basalt_ad107_64k.example.json          # Portable Safe-Max 64K reference config (k8v4 + kv-resident 20480)
├── basalt_ad107.example.json              # Portable 16K reference config
├── qwen4.ps1 / .cmd                       # 64K-default Baseline controller (alias: qwen4-64k)
├── qwen4-ablit.ps1 / .cmd                 # 64K-default SC117 Abliterated controller (alias: qwen4-64k-ablit)
├── qwen4-swift.ps1 / .cmd                 # 64K-default Swift GSQ-RCO controller (alias: qwen4-64k-swift)
├── qwen4-writing.ps1 / .cmd               # 64K-default Panda-1 Writing controller (alias: qwen4-64k-writing)
├── qwen4-16k.ps1 / .cmd                   # Explicit legacy 16K fallback controller
├── start-qwen4*.ps1                       # Foreground launchers (primary + -64k aliases + -16k)
├── try-qwen4.ps1                          # One-command auto-start + chat launcher
├── patches/
│   ├── ada6-64k/                          # Ported v0.7.2-ada.6+ (cc07e2290) patches (64K stack)
│   │   ├── 0001-perf-qwen4exp-port-compact-ram-floor-to-v0.7.2-ada.6.patch
│   │   └── 0002-fix-qwen4exp-serve-port-Windows-WDDM-spin-graph-dead.patch
│   ├── 0001-compact-ram-floor.patch       # Legacy b79df2a0 --compact-ram-floor patch
│   └── 0002-win32-wddm-deadlock-fix.patch # Legacy b79df2a0 Windows WDDM deadlock fix
├── scripts/
│   ├── qwen4_profile_ctl.ps1              # Shared lifecycle & smart hot-swap controller for all profiles
│   ├── convert_gsq_rco_to_basalt.py       # Reproducible GSQ-RCO GGUF -> Basalt-Ada v2 converter & verifier
│   ├── merge_lora_into_basalt.py          # Zero-redownload PEFT LoRA -> Basalt-Ada v2 splicer & verifier
│   ├── telemetry_watchdog.py              # Hardware-longevity watchdog (RAM, GPU temp/VRAM, CPU/ACPI, paging)
│   ├── bench_64k_suite.py                 # Real-corpus 16K/32K/64K sweep, 3-depth 61K NIAH & IFEval suite
│   ├── ifeval_runner.py                   # Stock lm-eval 541-prompt Google IFEval harness with RAM/paging guard
│   └── run_ifeval.ps1                     # PowerShell wrapper for IFEval runs
└── docs/
    ├── BENCHMARKS.md                      # Complete 64K scorecard, NIAH, IFEval, ABBA matrix & live API logs
    ├── ARCHITECTURE_AUDIT.md              # Source-level C++/CUDA audit of Basalt-Ada on AD107 + Raptor Lake
    └── CONTEXT.md                         # Engineering blueprint, silicon constraints & safety guardrails
```

---

## Acknowledgments

- **[Basalt](https://basalt.jgulfo.com)** by Jesús Gulfo (`jesdga95`) — upstream local inference engine (`MIT License`).
- **[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** maintained by `KurrynDev13` — Ada Lovelace (`sm_89`) fork powering this stack (`MIT License`).
- **[Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** — `UD-IQ2_S` dynamic quant and standalone `Q8_0` Engram shards.
- **[SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)** — `Qwen4-35B-A3B` abliterated `UD-IQ2_XS` dynamic quant.
- **[ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF)** — `Swift-Qwen4-35B-A3B` GSQ-RCO `IQ3_XXS` GGUF quant.
- **[aicodeking2/panda-1](https://huggingface.co/aicodeking2/panda-1)** — `Panda-1` (`r=64` SMPO) natural human writing LoRA adapter for `Qwen4-35B-A3B`.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `DFlash2` 5-layer block-diffusion speculative drafter.
- **Qwen Team** — `Qwen4-35B-A3B`.

## License

Released under the [MIT License](LICENSE).
