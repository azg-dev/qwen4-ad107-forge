# Qwen4 AD107 Forge — Complete Benchmarks, ABBA Matrix & Verification Report

Complete empirical telemetry recorded on native Windows 11 x64 (`10.0.26300.0`) with `Basalt-Ada` (`sm_89`, `qwen4exp`, CUDA `13.4.59`, MSVC `19.44`, Driver `617.42`) on an **RTX 4050 Laptop GPU (6 GB GDDR6)** + **Intel Core i5-13420H (4P + 4E)** + **1×16 GB single-channel DDR5-5200** + **PCIe 4.0 NVMe SSD**.

Every benchmark below ran with **zero lossy routing or relaxed-drafting flags**, under an active physical-RAM / thermal watchdog (hard abort `< 1.20 GiB` free RAM, `>= 82°C` GPU, sustained `>= 88°C` CPU).

---

## Executive Summary (Headline Results)

| Milestone | Best Verified Result | Context / Details |
| :--- | :--- | :--- |
| **16K Peak (`v0.7.2-ada.6+`, Uncontested VRAM)** | **`875.1` pp4096 · `47.15` conv · `106.36 tok/s` struct** | `1,975` VRAM slots (`2.1 GiB`), `59.0°C` GPU, `72.1°C` CPU, `2.38 GiB` min RAM, `0` watchdog trips |
| **64K Peak (`65,536` tok, Uncontested VRAM)** | **`1,061 tok/s` prefill (`~54s` @ 58K) · `32.1–36.4 tok/s` decode** | **`78.8%` VRAM hit, `0.0%` SSD spill**, `9,216`-tok chunks (peak `1,107 tok/s`), `59°C` GPU, `72.1°C` CPU |
| **64K Contested VRAM (`~1.9 GiB` desktop load)** | **`30.8` conv / `30.3` struct tok/s** (`32K`: **`35.9 tok/s`**) | `--kv k8v4 --kv-resident 20480`, `DFlash2 spec=8`, `0.0%` SSD spill, `2.47 GiB` min free RAM |
| **3-Depth 61K Needle-in-a-Haystack** | **`3 / 3` Exact Verbatim Recall** (`10%`, `50%`, `90%`) | `61,121–61,130` tok real haystacks, `temp=0`, `58.0°C` peak GPU, `2.469 GiB` min free RAM, `0` trips |
| **Full Google IFEval (541 Prompts)** | **`81.70%` Prompt-Strict (`442/541`) · `87.17%` Inst-Strict (`727/834`)** | `83.92%` prompt-loose / `88.85%` inst-loose, `541/541` HTTP 200, `39.87 tok/s` mean over `1h44m` |
| **16K Live OpenAI API Stress Test** | **Up to `104.8 tok/s` · `331–672 ms` TTFT · `87.9%` VRAM hit** | `8/8` continuous turns (`1,178` tok in `46s`), zero WDDM stalls |
| **Hardware-Longevity Proof** | **`58–60°C` GPU · `72–81°C` CPU · `1.76–2.47 GiB` min RAM** | Zero watchdog trips across `1,300+` telemetry samples (`2.3–2.7%` flat pagefile usage) |

---

## 1. Hardware Roofline (`basalt-bench --hardware`)

| Component | Specification | Measured Live Performance |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (AD107, `sm_89`, 20 SMs, 6,141 MiB GDDR6, 24 MiB L2 reported by CUDA, 77W cap) | **PCIe 4.0 x8 H2D:** `11.9 GB/s` (engine probe: `12.6 GB/s`); **Peak Clocks:** `2,685 MHz` SM / `8,001 MHz` Mem |
| **CPU** | 13th Gen Intel Core i5-13420H (4P + 4E, 12T, AVX2 + AVX-VNNI + BMI2, no AVX-512) | 8 physical cores (`EffClass 1`: LPs `0–7`; `EffClass 0`: LPs `8–11`) |
| **System RAM** | `1×16 GB` DDR5-5600 @ `5200 MT/s` (single DIMM / single channel, `15.63 GiB` usable) | **DDR5 Read:** **`35.2 GB/s`** (`2.96×` faster than PCIe 4.0 x8) |
| **NVMe SSD (`D:`)** | Kingston NV3 `SNV3S1000G` 1 TB PCIe 4.0 NVMe (`models/` junction) | Direct-streamed `20.27 GiB` `Q8_0` Engram + cold expert spill |

---

## 2. Model Pack Specification (`UD-IQ2_S` + `Q8_0` Engram + `DFlash2`)

- **File:** `models/Qwen4-35B-A3B-baseline.basalt` (**`34.50 GiB`**, `37,041,808,626` bytes, 13 sections)
- **Bitwise Verification (`convert.py --verify`):** **`1022/1022` tensors checked, `0` differ** (`OK in 121 s`)
- **Composition:**
  - **Backbone:** Unsloth `UD-IQ2_S` (`10.672 GiB` routed experts — `IQ2_S`/`IQ3_XXS` gate & up, `IQ3_XXS`/`IQ3_S` down; `0.754 GiB` dense; `0.339 GiB` `hc8`)
  - **Engram Table:** Standalone **`Q8_0`** (`20.266 GiB`, `160,003,584 × 128`, relative RMSE **`0.0053`** — **14× lower RMSE** than bundled `IQ4_NL`'s `0.0758`)
  - **Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`514.9 MiB`, 5-layer block-diffusion speculative drafter)
  - **Routing Profile:** `models/Qwen4-35B-A3B-baseline.prof` (`81,940 B`, loaded read-only at serve time)

---

## 3. Safe-Max 64K Context Upgrade (`v0.7.2-ada.6+` / `ad107-64k-safe-max`)

Upgraded `Basalt-Ada` on isolated branch `ad107-64k-safe-max` (`2c0ddeb35` on top of `origin/main` `cc07e2290` / `v0.7.2-ada.6+`), bringing PR #2 `sm_89` fused 2048-wide HC + segmented split GDN, PR #7 `k8v4` paged KV streaming, Ada FP8 Tensor Core `hc_fp8_mix_read`, `tier2` SSD/RAM adaptive policy, and `POST /v1/trim`, with both local patches ported (`patches/ada6-64k/`). Original `b79df2a0` binaries remain archived in `Basalt-Ada/bin-b79df2a0/` alongside the intact `basalt_ad107.json` (16K) fallback.

All long-context runs used **real, non-repetitive C++/CUDA source code and markdown docs** (zero repeated filler that would fake draft acceptance), `enable_thinking: false`, `temp=0.0`, `seed=42`, `320–384` generated tokens per turn, `POST /v1/trim` between requests, and `scripts/telemetry_watchdog.py` (2s polling), while desktop/display processes still held `~1.9 GiB` VRAM (`Disp.A: On`).

### 3.1 Master Before-vs-After Scorecard (16K Baseline vs. 64K Sweeps)

| Profile | Engine / Commit | Max Ctx | Prefill (`tok/s` / wall) | Conv Decode (`tok/s`) | Struct Decode (`tok/s`) | Peak VRAM / Placement | GPU Hit / SSD Spill | Draft Len (`dl`) | Min Free RAM | Peak GPU / CPU Temp | 61K NIAH |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Old 16K Baseline** (`basalt-bench`) | `b79df2a0` + `0001`/`0002` | `16,384` | `507.1` (`pp4096`) | `45.17` | `89.38` | `5,757 MiB` (`941` slots, `5.5 GiB` RAM) | `55.4–68.8%` / `4,518` SSD | `—` (`spec=8`) | `1.88 GiB` | `—` | N/A |
| **New `ada.6+` 16K** (`basalt-bench`) | `2c0ddeb35` (`k8v4`, `spec=8`) | `16,384` | **`650.2`** (**`+28.2%`**, `6.5s`) | `38.05` (`67.8 ms/win`) | `73.14` (`7,230` tok fixture) | `5,549 MiB` (`868` slots, `5.2 GiB` RAM) | `—` / `4,591` SSD | `2.39` / `6.87` | `1.72 GiB` | `60.0°C` / `77.1°C` | N/A |
| **`k8v4` Elastic** (no `--kv-resident`) | `2c0ddeb35`, `spec=8` | `51,200` cap | `572–583` (`16K`), `414–433` (`32K`), **400 refused at 60K** | `33.3` (`16K`), `30.8` (`32K`) | `32.5` (`16K`), `29.2` (`32K`) | `5,645 MiB` (`cuda0=2.6 GiB`, `ram=5.2 GiB`) | `54–67%` / `0.0–0.1%` | `1.8–2.5` | `1.78 GiB` | `60.0°C` / `79.1°C` | Blocked (`51.2K` cap) |
| **`int8` + `--kv-resident 20480`** | `2c0ddeb35`, `spec=8` | `65,536` | `200.0` (`295s` at 59.2K; 59.6K CONV refused pre-trim) | `30.1` (`32K`) | `27.7` (`64K`) | `5,548 MiB` | `55.7%` / `0.0%` | `2.2` | `2.26 GiB` | `60.0°C` / `82.1°C` | Skipped (lost) |
| **`k8v4` + `--kv-resident 20480` + `spec=0`** | `2c0ddeb35`, no DFlash2 | `65,536` | **`772–797`** (`69.5s` at 53.7K, `5120` chunks) | `26.8` (`64K`) | `25.2` (`64K`) | `5,447 MiB` (`cuda0=2.8 GiB`, `ram=5.0 GiB`) | `68.7–73.1%` / `0.0–0.1%` | `1.0` (off) | `2.18 GiB` | `60.0°C` / `74.1°C` | — |
| **`k8v4` + `--kv-resident 20480` (`vram384/ram512`)** | `2c0ddeb35`, `spec=8` | `65,536` | `369` → **`496`** post-trim (`116s` at 57.7K) | `28.6` (`64K`) | **`31.2`** (`64K`) | `5,665 MiB` (`cuda0=2.5 GiB`, `ram=4.8 GiB`) | `57.3–59.0%` / `0.1%` | `2.1–2.4` | `2.48 GiB` | `60.0°C` / `76.1°C` | — |
| **WINNER (Contested): `k8v4` + `--kv-resident 20480` (`vram512/ram768`)** | `2c0ddeb35` (`3.9 GiB` free VRAM) | **`65,536`** | `374–386` (`155s` @ 59.6K; `496–498` @ 32K) | `30.8` (`64K`), `30.1` (`32K`) | `30.3` (`64K`), `35.9` (`32K`) | `5,543 MiB` (`cuda0=2.4 GiB`, `ram=4.8 GiB`) | `60.7–64.4%` / **`0.0%`** | `2.3–2.4` | **`2.47 GiB`** | `60.0°C` / `81.1°C` | **`3/3` PASS** |
| **UNCONTESTED 16K (`basalt-bench`)** | **`2c0ddeb35`** (`5.2 GiB` free VRAM) | `16,384` | **`875.1`** (`4.83s` wall, **`+78.7%`** vs stock) | **`47.15`** (`54.4 ms/win`) | **`106.36`** (`7,230` tok) | **`5,503 MiB`** (**`1,975` slots**, `2.1 GiB` VRAM) | `—` / `3,491` SSD | `2.46` / `6.89` | **`2.38 GiB`** | **`59.0°C` / `72.1°C`** | N/A |
| **UNCONTESTED 64K Elastic (`k8v4`, no `--kv-resident`)** | `2c0ddeb35` (`5.2 GiB` free VRAM) | `65,536` | **`973–1,060`** (`~55s` @ 57.7K) | `31.0` (`64K`) | **`36.4`** (`64K`) | `5,508 MiB` (`cuda0=3.7 GiB`, `ram=5.3 GiB`) | `72.7–75.6%` / **`0.0%`** | `2.1–2.4` | `1.88 GiB` | `60.0°C` / `73.1°C` | — |
| **UNCONTESTED 64K WINNER (`k8v4` + `--kv-resident 20480`)** | **`2c0ddeb35` (`basalt_ad107_64k.json`)** | **`65,536`** | **`1,006–1,061`** (`~54s` @ 57.7K, **`9216` chunks**) | **`32.1`** (`64K`) | **`35.1`** (`64K`) | **`5,501 MiB`** (`cuda0=3.6 GiB`, `ram=4.7 GiB`) | **`77.6–78.8%`** / **`0.0%`** | `2.1–2.4` | **`1.76 GiB`** | **`59.0°C` / `72.1°C`** | **`3/3` PASS** |

### 3.2 Depth Scaling of Winning Safe-Max 64K Profile (`k8v4_kvres20480_spec8`)

| Context Depth | Prompt Tokens | Prefill Speed / Wall | Decode Speed | Draft Acc / Length | VRAM Hit / SSD Spill | `POST /v1/trim` Reclaimed |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16K Conv** | `11,997` | `424 tok/s` (`28.3s`) | `27.5 tok/s` (`320` tok) | `66%` / `dl=2.3` | `63.1%` / `0.1%` | `2,759 → 3,447 MiB` (`+688 MiB`) |
| **16K Struct** | `13,104` | `471 tok/s` (`27.8s`) | `34.5 tok/s` (`384` tok) | `66%` / `dl=2.6` | `60.6%` / `0.1%` | `2,764 → 3,618 MiB` (`+854 MiB`) |
| **32K Conv** | `28,525` | `496 tok/s` (`57.5s`) | `30.1 tok/s` (`320` tok) | `58%` / `dl=1.8` | `65.3%` / `0.0%` | `2,740 → 3,721 MiB` (`+981 MiB`) |
| **32K Struct** | `29,270` | **`498 tok/s`** (`58.8s`) | **`35.9 tok/s`** (`384` tok) | `66%` / `dl=2.5` | `61.5%` / `0.0%` | `2,718 → 3,865 MiB` (`+1,147 MiB`) |
| **64K Conv** | `59,614` | `386 tok/s` (`154.5s`) | **`30.8 tok/s`** (`320` tok) | `63%` / `dl=2.4` | **`64.4%`** / **`0.0%`** | `2,720 → 3,941 MiB` (**`+1,221 MiB`**) |
| **64K Struct** | `59,236` | `374 tok/s` (`158.6s`) | **`30.3 tok/s`** (`384` tok) | `63%` / `dl=2.3` | `60.7%` / **`0.0%`** | `2,781 → 3,938 MiB` (`+1,157 MiB`) |

### 3.3 3-Depth 61K Needle-in-a-Haystack Verification (`k8v4_kvres20480_spec8`)

Verified on real non-repetitive C++/CUDA/doc haystacks (`~61,125` tokens, `enable_thinking: false`, `temp=0.0`, `seed=42`, `0` watchdog trips across `387` samples / `13m28s`):

| Depth | Prompt Tokens | Embedded Needle | Exact Recall | Decode (`tok/s`) | Raw Output Sanity |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **10%** | `61,127` | `KESTREL-9472-OMEGA` + port `48192` | **PASS** | `24.7` | Coherent, verbatim match, zero NaN/`!!!!`/loops |
| **50%** | `61,130` | `VALKYRIE-3185-DELTA` + `614.7 kPa` | **PASS** | `24.3` | Coherent, verbatim match (cited surrounding `docs/changelog/0.5.5.md`) |
| **90%** | `61,121` | `QUASAR-7604-SIGMA` + `rack B-19` | **PASS** | **`31.8`** | Coherent, verbatim match, zero NaN/`!!!!`/loops |

- **Watchdog Summary (387 samples):** `tripped=false` · Min Free RAM: **`2.469 GiB`** · Peak VRAM: **`5,487 MiB`** · Peak GPU Temp: **`58.0°C`** (`47.1W`) · Peak CPU Temp: **`81.1°C`** · Peak Pagefile: **`2.719%`**.
- **Key Physics Takeaways at 64K:**
  1. **Why paged `k8v4` (`--kv-resident 20480`) beats both elastic `k8v4` and paged `int8`:** Elastic `k8v4` hits a `51,200` ceiling under 1.9 GiB desktop VRAM load; paged `int8` (`1,056 B/cell` vs `816 B/cell`) starves VRAM slots and slows 64K prefill by `-47%` (`200` vs `374–386 tok/s`). Paged `k8v4` hits the full `65,536` window with `0.0%` SSD decode spill and `2.47 GiB` free RAM.
  2. **Why `DFlash2` (`spec=8`) still wins at 64K — and why freeing `1.15 GiB` background VRAM (`hex.exe`) unlocked >1,000 tok/s prefill:** Under contested VRAM (`3.9 GiB` free), reclaiming DFlash2's ~740 MiB (`spec=0`) doubled prefill (`797 tok/s`) but dropped decode `-15%` to `-20%` (`25.2–26.8` vs `30.3–30.8 tok/s`). Once `hex.exe` (`1,176.9 MiB` idle Vulkan VRAM) was closed — while keeping Brave fast on the native RTX 4050 (`24 MiB`) — free VRAM jumped to `5,219 MiB` (`1,975` expert slots at 16K; `cuda0=3.6 GiB` at 64K), propelling `spec=8` to **`1,006–1,061 tok/s` 64K prefill** (`9,216`-tok chunks, peak `1,107 tok/s`), **`32.1–35.1 tok/s` 64K decode** (`78.8%` hit rate), **`875.1 tok/s` `pp4096`**, and **`106.36 tok/s` `tg struct`** at just **`59.0°C` GPU / `72.1°C` CPU**!
  3. **Why `basalt_ad107_64k.json` keeps `--kv-resident 20480` over elastic `k8v4`:** When VRAM is uncontested (`5.2 GiB` free), paged `k8v4` (`1,006–1,061 tok/s` pp, `32.1` conv / `35.1` struct, `78.8%` hit) and full-VRAM elastic `k8v4` (`973–1,060 tok/s` pp, `31.0` conv / `36.4` struct, `75.6%` hit) perform virtually identically — **but** `--kv-resident 20480` stays guaranteed at full `65,536` context even if background desktop apps consume ~1.9 GiB VRAM (where elastic `k8v4` drops to a `51,200` ceiling).
  4. **Uncontested 64K Tier 1 Ablation Results (confirming winner optimality):** Every alternative knob tested on the same `53.7K` / `57.7K` prompts (`5.0–5.2 GiB` free VRAM, `0` watchdog trips, `59–60°C` GPU) trailed `k8v4 --kv-resident 20480` + default `adapt 1/96` + `pool-workers 5`:
     - `--kv nvfp4` (full VRAM): `1,055–1,058` pp · `29.2` / `32.7 tok/s` (`-8%` — Ada `sm_89` lacks native FP4 tensor cores)
     - `--kv k8v4 --kv-resident 40960`: `862–934` pp · `29.4` / `35.0 tok/s` (extra 160 MiB KV evicted ~150 expert slots)
     - `--adapt-every 4 --adapt-swaps 24`: `1,013–1,024` pp · `32.0` / `33.3 tok/s` (`+355 MiB` free RAM, lagged on topic switch)
     - `--adapt-every 1 --adapt-swaps 12`: `935–973` pp · `29.1` / `32.1 tok/s` (slow post-prefill cache warm-up)
     - `--pool-workers 7`: `923–957` pp · `30.1` / `33.7 tok/s` (extra E-core contention vs auto `5` workers)
     - `--adapt-swaps 0`: `1,017` pp · `23.7` / `27.3 tok/s` (hit rate collapsed `78.8% → 26%`, proving adaptive swaps are worth `+30%` decode)
     - **Kept fix from `--decode-timing` X-ray:** Added `--conversation-cache-slots 0` to `basalt_ad107_64k.json` (eliminates silent `613 MiB` RAM conversation parking that persisted under `--conversation-cache-mib 0` alone).

---

## 4. 16K Baseline Progression & Custom Patch ABBA Matrix (`b79df2a0`)

All `basalt-bench` runs below used `--seed 42`, `--drafter dflash2`, `--checkpoint-pool-mib 256`, and read-only `.prof` (except Stage 0).

### 4.1 16K Progression

| Stage | Config / Commit | `pp4096` (`tok/s`) | `tg conv` (`tok/s`) | `tg struct` (`tok/s`) | VRAM Slots / Peak VRAM | RAM Experts / SSD Spill | Min Free RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 (Cold, no `.prof`)** | Stock `b79df2a0`, `k8v4`, `vram-res 384`, `ram-res 1024`, `spec 8` | — | `33.0` (`59.5%` acc, `dl 2.88`) | `73.7` (`96.8%` acc, `dl 6.82`) | `~856` / `5,736 MiB` | `~4.5 GiB` / `5,224` SSD | `2.62 GiB` |
| **Checkpoint 1 Baseline (`.prof`)** | Stock `b79df2a0`, `k8v4`, `vram-res 384`, `ram-res 1024`, `spec 8` | `489.8` | `37.64` (`55.5%` hit, `71.28 ms/win`) | `81.72` (`65.2%` hit, `93.18 ms/win`) | `856` / `5,700 MiB` | `4,864 MiB` / `5,164` SSD | `2.15 GiB` |
| **Final Tuned `b79df2a0`** | `9a751b24` (`--compact-ram-floor`, `k8v4`, `vram-res 256`, `ram-res 768`, `spec 8`) | `507.1` (`+3.5%`) | **`45.17`** (**`+20.0%`**, `55.4%` hit, `68.29 ms/win`) | **`89.38`** (**`+9.4%`**, `68.8%` hit, `84.86 ms/win`) | **`941`** (`+85`) / `5,757 MiB` | **`5,504 MiB`** (`+640 MiB`) / **`4,518` SSD** | `1.88 GiB` |
| **Upgraded `v0.7.2-ada.6+`** | `2c0ddeb35` (`--compact-ram-floor`, `k8v4`, `vram-res 512`, `ram-res 768`, `spec 8`) | **`650.2`** (**`+32.7%`**) | `38.05` (`67.82 ms/win`, Leviathan exact) | `73.14` (`7,230` tok new fixture) | `868` / `5,549 MiB` | `5,200 MiB` / `4,591` SSD | `1.72 GiB` |

### 4.2 Custom Patch ABBA Verification Matrix (`A1 → B1 → B2 → A2`, `--seed 42`)

Every custom patch was gated by deterministic greedy correctness checks + 4-arm symmetric cold ABBA runs to cancel thermal drift:

| Patch Experiment | Base Arm | Patch Arm | `tg conv` Mean (A → B) | `tg struct` Mean (A → B) | `pp4096` (A → B) | Min Free RAM (B) | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Patch 1a:** `--hybrid-pin` (5 workers: `P[2,4,6,1,3]`, `io=E[8..11]`) | Stock | `--hybrid-pin` | `39.72 → 38.27` (`-3.63%`) | `81.39 → 79.98` (`-1.73%`) | `455.4 → 441.6` (`-3.03%`) | `2.06 GiB` | **REVERTED** (SMT sibling contention) |
| **Patch 1b:** `--hybrid-pin --pool-workers 3` (pure 4P `LP[0,2,4,6]`, `io=E[8..11]`) | Stock | `--hybrid-pin --pool-workers 3` | `39.80 → 37.11` (`-6.73%`) | `81.13 → 77.20` (`-4.84%`) | `454.9 → 447.0` (`-1.74%`) | `2.06 GiB` | **REVERTED** (idling 4 AVX-VNNI E-cores lost throughput) |
| **Patch 1c:** `--hybrid-pin` refined (4P+2E `LP[0,2,4,6,8,9]`, `io=E[10,11]`) | Stock | `--hybrid-pin` | `37.86 → 33.20` (`-12.32%`) | `77.79 → 72.16` (`-7.24%`) | `456.5 → 429.7` (`-5.87%`) | `2.45 GiB` | **REVERTED** (hard masks hindered Thread Director + NVMe I/O) |
| **Patch 2a:** `--dm-iq3` (Single-GPU fused `dm_` for `IQ3_XXS`/`IQ3_S`, 0% PCIe) | Stock | `--dm-iq3` | `40.36 → 38.00` (`-5.85%`) | `82.75 → 79.32` (`-4.14%`) | `462.8 → 461.2` (`-0.35%`) | `2.07 GiB` | **REVERTED** (cost ~50 VRAM slots & removed `T=4..8` PCIe offload) |
| **Patch 2b:** **`--compact-ram-floor`** (16 GB DirectDecode RAM floor trim) | Stock | `--compact-ram-floor` | **`41.59 → 42.07` (`+1.17%`)** | **`83.81 → 86.58` (`+3.31%`)** | **`471.7 → 505.3` (`+7.12%`)** | **`2.13 GiB`** | **KEPT & PORTED** (`9a751b24` → `82d735ad8`) |
| **Patch 3a:** `--l2-persist --iq-down-vnni` (AD107 24 MiB L2 `accessPolicyWindow`) | `--compact-ram-floor` | `+ --l2-persist --iq-down-vnni` | `41.66 → 36.52` (`-12.35%`) | `82.91 → 79.66` (`-3.92%`) | `454.1 → 468.3` (`+3.13%`) | `2.09 GiB` | **REVERTED** (`missProp=Streaming` evicted dense weights/KV/experts) |
| **Patch 3b:** `--hit-coupled-spec` (16-token trailing hit-rate DFlash2 clamp) | `--compact-ram-floor` | `+ --hit-coupled-spec` | `41.66 → 41.53` (`-0.32%`) | `86.44 → 85.94` (`-0.58%`) | `498.8 → 494.5` (`-0.86%`) | `2.16 GiB` | **REVERTED** (noise vs upstream `DraftPolicy`) |
| **Patch 4:** **Windows WDDM Spin-Graph Deadlock Fix** (`taps_hook`, `ba_thr`, `early_sample`) | Stock WDDM (60s hangs) | `#ifdef _WIN32` guards | **0 stalls** (`39.9–104.8 tok/s` live) | **0 stalls** (`541/541` IFEval, `3/3` 61K NIAH) | Unchanged | `1.74–2.47 GiB` | **KEPT & PORTED** (`4ba72801` → `2c0ddeb35`) |

---

## 5. Auto-Tuner Swap-Safe Sweep (`ad107_forge.py tune`, 16K)

All 5 candidates ran on `9a751b24` (`--compact-ram-floor`, `--checkpoint-pool-mib 256`, `--drafter dflash2`, read-only `.prof`, live RAM abort `< 1.20 GiB`). Scoring formula: `0.55 * conv_tps + 0.45 * struct_tps`.

| Candidate | KV / Context | Reserves (VRAM / RAM) | Spec | `tg conv` (`tok/s`, hit%) | `tg struct` (`tok/s`, hit%) | VRAM Slots / RAM MiB / SSD Spill | Peak VRAM | Min Free RAM | Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k8v4_vram256_ram512_spec8` | `k8v4` / `16K` | `256` / `512 MiB` | `8` | `40.85` (`57.5%`) | `89.08` (`69.4%`) | `941` / `5,504` / `4,518` | `5,764 MiB` | `1.98 GiB` | `62.55` |
| **`k8v4_vram256_ram768_spec8` (16K WINNER)** | **`k8v4` / `16K`** | **`256` / `768 MiB`** | **`8`** | **`45.22`** (`55.4%`) | **`89.60`** (`68.8%`) | **`941` / `5,504` / `4,518`** | **`5,757 MiB`** | **`2.08 GiB`** | **`65.19`** |
| `k8v4_vram384_ram768_spec8` | `k8v4` / `16K` | `384` / `768 MiB` | `8` | `40.33` (`55.1%`) | `85.53` (`66.1%`) | `866` / `5,503` / `4,549` | `5,677 MiB` | `2.10 GiB` | `60.67` |
| `k8v4_vram256_ram768_spec6` | `k8v4` / `16K` | `256` / `768 MiB` | `6` | `41.55` (`57.6%`) | `84.10` (`69.2%`) | `949` / `5,504` / `4,510` | `5,765 MiB` | `2.10 GiB` | `60.70` |
| `int8_kvres20480_vram256_ram768_spec8` | `int8` + `kv-res 20480` / `32K` | `256` / `768 MiB` | `8` | `41.09` (`54.5%`) | `85.79` (`65.3%`) | `778` / `5,164` / `5,004` | `5,666 MiB` | `2.40 GiB` | `61.21` |

*(Daily WDDM configs enforce `--vram-reserve-mib 512` for `> 440 MiB` free VRAM headroom above `Basalt-Ada`'s `256 MiB` WDDM stall line.)*

---

## 6. Live OpenAI API Smoke & 8-Turn Continuous Stress Tests

Measured live through [chat_qwen4.py](../chat_qwen4.py) streaming SSE from `http://127.0.0.1:8080/v1`:

| Test | Mode | Prompt Summary | TTFT | Output Tokens | Live Decode | Server Telemetry | Quality Check |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Coding Smoke** | `/mode fast` | Strict TypeScript O(1) generic `LRUCache<K, V>` with TTL eviction | `1,808 ms` | `760` | **`44.4 tok/s`** | `acc=66%`, `dl=3.5`, `hit=53.3%`, `pcie=9.2%`, `ssd=10.8%` | **PASS** — clean generics, O(1) `Map`, lazy TTL, zero loops |
| **Reasoning Smoke** | `/mode code` (`<think>`) | Two-train meeting time & distance (`08:15 @ 84 km/h` vs `09:00 @ 96 km/h`, `315 km`) | `2,169 ms` | `1,024` | **`61.0 tok/s`** | `acc=80%`, `dl=4.9`, `hit=61.2%`, `pcie=9.6%`, `ssd=6.1%` | **PASS** — exact `10:24`, `180.6 km`, verified sum `315.0 km` |

### Post-WDDM-Fix 8-Turn Continuous Stress Test (`max_tokens=2048`, `--vram-reserve-mib 512`)
**8/8 turns · 1,178 tokens in 46 s total (including 6 s load) · 0 stalls · 0 restarts:**

| Turn | Mode | Prompt | TTFT | Output Tokens | Live Decode | Server Telemetry |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | `/mode code` | `"Test. Hello Qwen!"` | `659 ms` | `137` | `39.9 tok/s` | `acc=47%`, `dl=2.6`, `hit=71.8%`, `ssd=6.1%` |
| **2** | `/mode code` | `"hi"` | **`357 ms`** | `43` | **`104.8 tok/s`** | `acc=97%`, `dl=5.4`, **`hit=87.9%`**, **`ssd=1.8%`** |
| **3** | `/mode code` | `"What is 2 + 2?"` | `443 ms` | `83` | `50.5 tok/s` | `acc=56%`, `dl=3.0`, `hit=77.9%`, `ssd=3.4%` |
| **4** | `/mode fast` | `"hello"` | **`331 ms`** | `9` | `32.8 tok/s` | `acc=23%`, `dl=1.5`, `hit=85.2%`, `ssd=2.0%` |
| **5** | `/mode code` | Explain spinlock (2 sentences) | `538 ms` | `200` | `46.3 tok/s` | `acc=59%`, `dl=2.4`, `hit=75.9%`, `ssd=3.1%` |
| **6** | `/mode fast` | 10-line Python binary search | `621 ms` | `250` | **`53.2 tok/s`** | `acc=72%`, `dl=4.5`, `hit=61.7%`, `ssd=8.8%` |
| **7** | `/mode code` | Train 90 km/h for 40 min | `672 ms` | `167` | **`59.7 tok/s`** | `acc=70%`, `dl=4.2`, `hit=70.1%`, `ssd=5.0%` |
| **8** | `/mode fast` | 3 tips for low-VRAM CUDA | `589 ms` | `289` | `44.5 tok/s` | `acc=57%`, `dl=2.6`, `hit=71.8%`, `ssd=4.0%` |

---

## 7. Capability Benchmarks — Full Google IFEval (541 Prompts / 834 Instructions)

Run via `scripts/run_ifeval.ps1` using stock `lm-eval[api,ifeval]==0.4.13` (`local-chat-completions`, zero-shot, `temperature=0.0`, `seed=42`, `max_tokens=2048`, `enable_thinking: false`, all 541 rows of [Google IFEval `train`](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84)):

| IFEval Metric | Passed / Total | Accuracy |
| :--- | :---: | :---: |
| **`prompt_level_strict_acc`** | **442 / 541** | **`81.70%`** |
| **`inst_level_strict_acc`** | **727 / 834** | **`87.17%`** |
| **`prompt_level_loose_acc`** | **454 / 541** | **`83.92%`** |
| **`inst_level_loose_acc`** | **741 / 834** | **`88.85%`** |

- **Runtime & Speed:** `1h 44m 38s` (`6,278.34 s`) · **`39.87 tok/s`** arithmetic mean server decode rate across all 541 requests.
- **RAM & Paging Proof:** **`1.739 GiB`** minimum free physical RAM · Pagefile stayed flat between `1.385%` and `1.575%` · Median page-out rate **`0.0` pages/sec** (zero swap thrashing).
- **Reply Integrity:** **`541 / 541` HTTP 200**, `534` normal stops, `7` cap hits at `2,048` tokens, **zero thinking leakage**, 100% verbatim match between raw API content and scored responses.
- **Formatting Highlights:** Wrapped titles `37/37` (`100%`), required endings `26/26` (`100%`), JSON `16/17` (`94.1%`) under strict scoring.

---

## 8. Four-Way Local Profile Scorecard (`Baseline` vs. `SC117` vs. `Swift` vs. `Panda-1 Writing`)

All four packs run on the identical pinned `Basalt-Ada` `v0.7.2-ada.6+` (`2c0ddeb35`) binary under `scripts/telemetry_watchdog.py` (`0` trips), with uncontested clean VRAM (`5.1–5.2 GiB` free), standalone `Q8_0` Engram (`20.27 GiB`), byte-identical `DFlash2` (`spec=8`, `539,893,760 B`, SHA-256 `e914eb40...3b742468`), and dedicated read-only `.prof` routing profiles. `Swift` was packed reproducibly via [scripts/convert_gsq_rco_to_basalt.py](../scripts/convert_gsq_rco_to_basalt.py) (`1,022/1,022` tensors bitwise-verified, `0` differ); `Panda-1 Writing` was spliced zero-redownload from `baseline.basalt` + `aicodeking2/panda-1` (`r=64, alpha=128`, 310 dense/attention/GDN/shared-expert weights merged, 0 routed experts touched) via [scripts/merge_lora_into_basalt.py](../scripts/merge_lora_into_basalt.py) (`VERIFY OK`, `0` problems).

### 8.1 Pack Composition & 16K / 32K / 64K Throughput

| Metric | **Baseline (`UD-IQ2_S`)** | **SC117 (`UD-IQ2_XS`)** | **Swift (`GSQ-RCO IQ3_XXS`)** | **Panda-1 Writing (`LoRA r=64`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Total `.basalt` / `experts` / `dense` (GiB)** | `34.50` / `10.67` / `0.75` | `33.51` / `9.48` / `0.75` | `36.83` / `11.28` / `1.70`* | `34.49` / `10.67` / `0.75` |
| **16K `basalt-bench` (`pp4096` / `conv` / `struct`)** | `875.1` / **`47.15`** / **`106.36`** | **`1,037.4`** / `46.32` / `97.70` | `652.3` / `37.62` / `81.61` | *(32K/64K focus per user)* |
| **32K Prefill / Conv / Struct (`tok/s`)** | `946–966` / `33.2` / `38.2` | **`1,000`** / `38.9` / `42.7` | `770` / `31.7` / `37.1` | `925–959` / **`41.0`** / **`44.9`** |
| **64K Prefill (`58K–60K` real corpus)** | **`1,006–1,061 tok/s`** (`53–54s`) | `953–986 tok/s` (`60–62s`) | `803–826 tok/s` (`72–74s`) | `920–937 tok/s` (`64–65s`) |
| **64K Conv / Struct Decode (`tok/s`)** | `32.1` / `35.1` | **`36.6`** / `39.8` | `33.9` / `35.6` | `33.9` / **`41.9`** |
| **64K DFlash2 (`acc%` / `dl`)** | `59–67%` / `2.1–2.4` | `63–65%` / `2.0–2.5` | `62–64%` / `2.3–2.6` | `53–68%` / `1.8–2.6` |
| **64K VRAM Hit % / Live SSD Spill %** | `77.6–78.8%` / **`0.0%`** | `79.3–81.9%` / **`0.0%`** | `78.6–79.5%` / **`0.0%`** | **`81.9–83.3%`** / **`0.0%`** |
| **64K `POST /v1/trim` Reclaim** | `+246` / `+1,497 MiB` | `+1,713` / `+1,862 MiB` | **`+1,777` / `+2,066 MiB`** | `+666` / `+692 MiB` (`32K`: `+1,423 MiB`) |
| **64K Watchdog (`min RAM` / `GPU` / `CPU`)** | `1.762 GiB` / `59°C` / `72.1°C` | `1.968 GiB` / `59°C` / `69.1°C` | `1.855 GiB` / **`58°C`** / `71.1°C` | `1.744 GiB` / `59°C` / `72.1°C` |
| **61K 3-Depth NIAH (`10/50/90%`, `temp=0`)** | `3/3` verbatim | `3/3` verbatim | `2/3` literal (50%/90% verbatim; 10% localized & refused `"passcode"`) | `2/3` literal (50%/90% verbatim; 10% localized exact `"CRITICAL AUDIT NOTE"` & refused `"passcode"`) |

*\*`Swift`'s `dense` section includes `0.95 GiB` `BF16` `token_embd.weight` on disk, which `qwen4exp` skips from the VRAM dense pool (`model.cpp`) and serves from mapped host RAM via `NativeEmbed`.*

### 8.2 Coding + Reasoning Efficiency Head-to-Head (`reasoning_effort="xhigh"`, Swift vs. SC117)

Tested on 5 identical hard coding/debugging/algorithm prompts (`Dinic max-flow/min-cut`, `O(1) TTL-LRU bug fix`, `Merge-K-Stones interval DP`, `5-field POSIX cron next-run`, `Linear-time Thompson NFA regex`) via top-level OpenAI `/v1/chat/completions` JSON key `"reasoning_effort": "xhigh"` (`temp=0.0`, `seed=42`, `max_tokens=8192`, default `--answer-room auto` → `6,144` thinking cap):

| Metric (5 Hard Coding Prompts, `xhigh`) | **SC117 (`UD-IQ2_XS`)** | **Swift (`GSQ-RCO IQ3_XXS`)** | Delta (`Swift` vs. `SC117`) |
| :--- | :---: | :---: | :---: |
| **Auto-Tested Pass Rate** | `1 / 5` (`20%`) | **`2 / 5`** (`40%`) | **+1 task (`2×`)** |
| **Mean Thinking Tokens** | `6,144.0` *(hit cap on 5/5)* | **`4,703.0`** *(stopped early on 3/5)* | **`-23.5%` fewer thinking tokens** |
| **Mean Total Output Tokens** | `7,580.8` | **`6,215.4`** | **`-18.0%` fewer output tokens** |
| **Mean Wall-Clock to Final Answer** | `148.41 s` (`742.03 s` total) | **`131.77 s`** (`658.86 s` total) | **`-11.2%` faster wall-clock** |
| **Highlight (`debug_ttl_lru_cache`)** | `6,144` think · `148.67 s` (PASS) | **`1,071` think · `35.55 s` (PASS)** | **`5.7×` fewer thinking tokens, `4.18×` faster** |
| **Watchdog (`min RAM` / `GPU` / `CPU`)** | `2.583 GiB` / `62°C` / `77.1°C` | `2.514 GiB` / `62°C` / `80.1°C` | `0` trips on both |
