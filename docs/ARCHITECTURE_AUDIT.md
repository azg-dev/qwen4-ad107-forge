# Qwen4 AD107 Forge — Basalt-Ada Source Architecture Audit

> **Status & Post-Upgrade Update (`v0.7.2-ada.6+` / `cc07e2290`):** This audit originally analyzed `b79df2a0` prior to custom patching and was later re-verified during the `ad107-64k-safe-max` upgrade to `v0.7.2-ada.6+` (`2c0ddeb35`).
> - **Resolved upstream in `v0.7.2-ada.6+`:** PR #2 `sm_89` fused 2048-wide `hc_fused.cu` (`cp.async`), segmented split GDN, warp `resident_plan`, Ada FP8 Tensor Core `hc_fp8_mix_read`, PR #7 `k8v4` paged KV streaming (`--kv-resident` unlocked for `k8v4`!), `tier2` SSD/RAM adaptive promotion, and `POST /v1/trim` (reclaiming up to `+1.22 GiB` idle RAM between requests).
> - **Still required and ported in `patches/ada6-64k/`:**
>   1. `--compact-ram-floor` (`src/core/expert_source.cpp`, `src/models/qwen4exp/load/resident_load.cpp`, `flags.cpp`, `help.cpp`) — upstream still stacks `3.5 GiB` desktop DirectDecode cushions on top of `--ram-reserve-mib`.
>   2. Windows WDDM spin-graph deadlock fix (`execution.cpp`, `batch.cpp`, `qfn_solo.cpp`, `tiers.cpp`) — upstream still launches `taps_hook_`, deferred `ba_thr` copies, and `early_sample` after `cudaGraphLaunch` while the verify graph spins on `h_flag_`, which deadlocks Windows 11 WDDM (`CUDA 13.4`).
> - **Empirical ABBA verdicts & 64K measurements:** See [BENCHMARKS.md](BENCHMARKS.md).

Target hardware:
- **GPU:** NVIDIA RTX 4050 Mobile (AD107, `sm_89`, 20 SMs, 24 MiB L2 reported by CUDA, 6 GB GDDR6 192 GB/s, PCIe 4.0 x8)
- **CPU:** Intel Core i5-13420H (4 P-cores `EffClass 1` LPs `0–7`, 4 E-cores `EffClass 0` LPs `8–11`, single L3 cache, AVX2 + AVX-VNNI + BMI2, no AVX-512)
- **RAM:** 1×16 GB DDR5-5200 (single DIMM, 35.2 GB/s measured read, tight headroom)
- **Storage:** 1 TB PCIe 4.0 NVMe SSD (`models/` directory)

---

## 1. `.basalt` v2 Container & Per-Expert Mixed-Precision Feasibility

- **Container layout (`include/basalt/core/model_format.hpp:21-22`, `tools/convert/model_sections.py:340-394`):**
  - 64 KiB header (`BASALTMF`, v2), up to 511 sections aligned to 2 MiB.
  - Routed experts live in section `experts` indexed by `experts.layout` (v5/v7): one row per layer (`layer gu_type d_type offset blob_bytes [up_type]`).
  - **Per-layer** mixed quant (including distinct `gu_type`, `up_type`, `d_type`) is already supported; **per-expert** mixed quant within a single layer is **not** supported today.
- **Exact blockers in `qwen4exp`:**
  - `ExpertLayout` (`include/basalt/kernels/cpu/expert_layout.hpp:17-33`, `src/kernels/cpu/expert_layout.cpp:152-221`) stores 1 `NativeFmt`, 1 `offset`, and 1 `blob_bytes` per layer, computing `blob_offset(l, e) = layer_offset(l) + e * blob_bytes(l)`.
  - `ExpertCache` (`include/basalt/core/expert_cache.hpp:74-76, 138-142`) already supports variable per-slot offsets (`open_sized`) and `Verifier::dm_sync()` uploads a per-expert pointer table `ptab0[l * n_expert + e]`, **but** `ExpertCache::replace()` and `FileExpertSource::exchange_cache_complement()` assume uniform `blob_bytes(l)` within each layer.
  - `Verifier::WindowRecorder::post()` (`src/models/qwen4exp/decode/verify/record_moe.cpp:48-56`) and `dec_moe.cuh:1027-1059` invoke one statically-templated `<TG, TD>` GPU MoE kernel per layer; `expert_pool_dispatch_multi()` (`src/models/qwen4exp/decode/expert_dispatch.cpp:326-331`) dispatches one `NativeFmt` per layer on CPU.
- **Pragmatic Engineering Assessment:**
  - **Stage 1 Baseline Pack:** `UD-IQ2_S` backbone (`13.06 GiB`) + standalone swapped **`Q8_0` Engram** (`20.27 GiB`, 14× lower RMSE vs bundled `IQ4_NL`) + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter.
  - **Static Two-Tier Mixed-Precision Shortcut (Patch 4 candidate):** If hot VRAM-resident experts in layer `l` share one uniform format (`UD-Q4_K_XL` / `IQ4_XS`) and cold RAM-resident experts share one uniform format (`UD-IQ2_S`) with cross-tier adaptive swaps disabled, **zero GPU decode MoE kernel (`dec_moe.cuh`) edits are needed** — only `experts.layout` v8, `ExpertLayout`, `FileExpertSource`, `ExpertPool` cold format lookup, and prefill format handling.

---

## 2. VRAM Expert Cache Miss Path & PCIe vs. CPU Co-Execution

- **Key Discovery — PCIe 4.0 x8 Bypass Is ALREADY Active by Default in `dm_` Mode:**
  - Both batch-1 decode (`T=1`) and DFlash2 verify (`T=1+spec_k`) run through `Verifier::run(T, ...)`.
  - `Verifier::dm_init()` (`src/models/qwen4exp/decode/verify/expert_resources.cpp:46-226`) enables Device-Planned MoE (`dm_`) by default for all `DM_PAIRS` formats (including `IQ2_S`, `IQ2_XXS`, `IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) when `max_t * K <= 256`.
  - In `dm_` mode, **100% of single-GPU VRAM misses execute in-place on the CPU** (`include/basalt/models/qwen4exp/kernels/dec_moe.hpp:11`, `expert_dispatch.cpp:122-124` bypasses PCIe staging completely).
  - CPU writes FP32 partial outputs (`h_ymiss_`) into pinned mapped host memory; GPU `dec_moe_combine` reads them over PCIe and sums with VRAM hits + shared expert.
- **CPU AVX-VNNI Audit (Raptor Lake: AVX2 + AVX-VNNI + BMI2):**
  - `IQ2_S` / `IQ2_XXS` / `IQ4_XS` Gate/Up: **already uses AVX-VNNI (`vpdpwssd`) + BMI2 `pdep` for all `nt >= 1`** (`native_expert.cpp:317-325`, `iq_avx2_rows.inc`).
  - `IQ4_NL` Down: **already uses AVX-VNNI (`vpdpbusd`) for all `nt >= 1`** (`native_expert.cpp:384-387`).
  - **Net-New Gaps Found:**
    1. `IQ2_S` / `IQ4_XS` Down at `nt == 1` falls back to plain AVX2 (`ggml_dots_avx2`, `native_expert.cpp:436`).
    2. `Q4_K` Gate/Up and Down have **zero AVX-VNNI** on CPU (`kq_avx2.cpp` + `ggml_dots_avx2`, compiled without `__AVXVNNI__` in `CMakeLists.txt:112, 2008-2011`).
    3. `h_ymiss_` transfers FP32 (`T * K * N * 4` bytes); negligible at `T=1` (~64 KB), minor at `T=8` (~512 KB).

---

## 3. Windows CPU Thread Pinning & Hybrid 4P + 4E Topology

- **CRITICAL GAP — Zero Threads Are Pinned in `qwen4exp` on Windows:**
  - `detect_cpu_topology()` (`src/platform/cpu.cpp:74-185`) properly detects `is_hybrid = true`, `p_cores = 4`, `e_cores = 4`, and computes `topo.host_core = 0`, **but `topo.host_core` is never applied anywhere**.
  - `ExpertPool` (`src/kernels/cpu/pool.cpp:110-126`) spawns `auto_pool_workers()` = `max(1, 4-1) + 4/2` = **5 completely unpinned threads**.
  - The only call to `pin_thread_to_cpus()` (`pool.cpp:295-320`, `split_by_groups()`) is never called by `qwen4exp` and immediately returns `false` on single-L3 CPUs (`groups.size() < 2`).
  - All auxiliary threads (`PleReader` worker, `DirectFile` 16+8+8 IOCP threads, HTTP/serving/adapt threads, and the spinning CUDA poll thread `Verifier::serve_poll`) are unpinned.
- **Hardware Impact on Core i5-13420H (4P+4E):**
  - 5 compute workers + 1 spinning CUDA host thread = 6 runnable compute threads on 4 P-cores → Windows Thread Director spills compute workers onto **E-cores** (causing straggler stalls at every layer's `wait_done` barrier) and **SMT siblings** (halving AVX2/VNNI execution port throughput per thread), while I/O & HTTP threads preempt P-cores.
  - **Fix (Patch 1):** Use `GetSystemCpuSetInformation` / `EfficiencyClass` to pin:
    - Expert compute workers strictly to distinct **P-core primary LPs** (configurable `--hybrid-pin`, benchmarking 3 workers on P-cores `{2,4,6}` + CUDA poll host on P-core `{0}` vs 4 workers on `{0,2,4,6}`),
    - `DirectFile` / `PleReader` NVMe I/O threads and HTTP/adapt threads strictly to **E-cores `{8,9,10,11}`**.

---

## 4. NVMe Engram / PLE Read Path (`qwen4exp`)

- **Quant Support (`src/models/qwen4exp/kernels/ngram.cpp:232-247`):**
  - Natively supports `IQ4_NL`, `Q5_0`, `Q5_1`, **`Q8_0`**, and `BF16` directly from the `.basalt` `gguf` section (`per_layer_token_embd.weight`).
  - For Qwen4-35B-A3B (`head_dim = 128`), `Q8_0` is `136 B/row` (20.27 GiB total) backed by a bounded 8-way set-associative in-RAM `RowCache` (default 1M rows ≈ ~140 MB).
- **Layer-0 Async Prefetching — ALREADY Implemented:**
  - PLE lookup is consumed at Layer 1 (`record_layer.cpp:57`).
  - `Verifier::run_begin()` (`src/models/qwen4exp/decode/verify/execution.cpp:109-117`) ALREADY hashes n-gram rows and issues async `prefetch_batch(ple_rows, T)` **before `cudaGraphLaunch` (prior to Layer 0)**, overlapping NVMe reads with Layer 0 (plus side stream `ple_s_` overlapping PLE GEMVs with Layer 0 MoE).
- **Windows Direct I/O Finding (`src/platform/direct_file.cpp:202-237`):**
  - Uses Win32 `OVERLAPPED` + IOCP + 16 worker threads (no `IORING`).
  - Because `PleReader::open()` (`src/ngram/ple_reader.cpp:381`) passes `mapped_elsewhere = true`, `DirectFile::open()` omits `FILE_FLAG_NO_BUFFERING` on Windows (preventing NTFS serialization with mapped views, but allowing buffered Standby List cache growth). Pinning `DirectFile`'s 16/8 threads to E-cores eliminates P-core preemption; evaluating `FILE_FLAG_NO_BUFFERING` / trimming Standby RAM pressure will be checked carefully under WDDM/16 GB RAM telemetry.

---

## 5. AD107 12 MB L2 Cache Persistence (`cudaAccessPropertyPersisting`)

- **Current Status:** **0 occurrences** of `accessPolicyWindow`, `cudaAccessPropertyPersisting`, or `cudaStreamSetAttribute` anywhere in `Basalt-Ada`.
- **Hot Working Set Analysis (`src/models/qwen4exp/decode/verify/lifecycle.cpp:153-185`):**
  - GDN recurrent states total **~66 MiB** across 30 layers (~2.2 MiB/layer) — too large for static persistence of all layers simultaneously in 12 MB L2.
  - However, `Verifier::arena_`'s per-layer hot activation/residual/router/partial buffers (`R_`, `xn_`, `mixed_`, `bo_`, `shared_`, `inj_`, `inj2_`, `lo_`, `rs_`, `xq_`, `sh_xq_`, `nat_xq_`, `logits_`, `w_`, `ids_`, `parts_`, `hit_scratch_`) total only **~1.8 MiB** at `T=8` and are read/written **80× per decode step**!
  - Currently `carve()` interleaves large cold buffers (`qkv_L_`, `h_L_`, `scores_`, `attn_scratch_`, `staging_`) between `xq_` and `logits_`/`parts_`.
  - **Fix (Patch 3a):** Pack the ~1.8 MiB hot band contiguously at the front of `Verifier::arena_` and apply `cudaStreamSetAttribute(cs_, cudaStreamAttributeAccessPolicyWindow, ...)` with `cudaAccessPropertyPersisting` (`hitRatio = 1.0`, `persistingL2CacheMaxSize` capped to ~4 MiB) behind a toggle flag (`--l2-persist`).

---

## 6. DFlash2 Speculative Drafting & Trailing Hit-Rate Coupling

- **Current Implementation (`src/spec/draft_policy.cpp`, `src/program/serve/session_engine.cpp:985-1014`):**
  - `QfnDflash2` proposes up to 7 tokens in parallel with per-token calibrated confidences (`out_probs[]`).
  - `DraftPolicy::window()` picks verify width `T` maximizing `E(t) / cost_ms(t)`, where `cost_ms(t)` uses a slow wall-clock EMA (`kScaleAlpha=0.2`, `kCostAlpha=0.1`, `kStale=64` rounds) initialized from static `off_card_share`.
- **Gap & Fix (Patch 3b):**
  - `rt_.session().expert_counts()` (`cache_hits`, `cache_refused`) is already maintained per layer in `expert_dispatch.cpp`, but only sampled at request start/end.
  - Adding a **trailing 16-token VRAM hit-rate ring buffer** in `SessionRequest` (and `basalt-bench` if exercised) feeding `DraftPolicy` lets `spec_k` react within 1–2 rounds to cold-expert topic shifts on 6 GB VRAM (widening to `K=6..8` when warm, tightening to `K=2..3` during cold miss bursts) behind `--hit-coupled-spec`.

---

## Ranked Optimization Plan (Post-Checkpoint 1 on `forge/ad107-raptorlake`)

| Priority | Patch | Scope | Risk | Expected Impact |
|---|---|---|---|---|
| **Patch 1** | **Intel Hybrid 4P+4E Pinning (`GetSystemCpuSetInformation`)** | `cpu.cpp`, `pool.cpp`, `direct_file.cpp`, `ple_reader.cpp`, `execution.cpp` | Very Low | **Highest (+10–25% CPU MoE / lower barrier jitter)** |
| **Patch 2** | **CPU AVX-VNNI for `nt==1` IQ down & `Q4_K` + Windows Direct I/O / Standby RAM guard** | `native_expert.cpp`, `CMakeLists.txt`, `direct_file.cpp` | Low–Med | **Medium–High (+5–20% cold decode & zero RAM creep)** |
| **Patch 3** | **AD107 12 MB L2 Persistence (`accessPolicyWindow`) + Trailing 16-Token Hit-Rate DFlash2 Coupling** | `lifecycle.cpp`, `execution.cpp`, `draft_policy.{hpp,cpp}`, `session_engine.cpp` | Low | **Medium (+3–10% mixed/cold bursts + lower GPU L2 thrash)** |
| **Patch 4** | **Static Two-Tier Zipf Mixed-Precision (`UD-Q4_K_XL` Hot VRAM + `UD-IQ2_S` Cold RAM + `Q8_0` NVMe Engram)** | `tools/zipf_pack.py`, `expert_layout.{hpp,cpp}`, `expert_source.cpp`, `expert_dispatch.cpp` | Medium–High | **High Quality-per-Byte (~Q4 quality on hottest ~20% experts in ~8–10 GB RAM)** |
