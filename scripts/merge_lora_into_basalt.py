#!/usr/bin/env python3
"""
merge_lora_into_basalt.py — Zero-redownload PEFT LoRA splice into a Basalt-Ada v2 `.basalt` pack.

Merges a HuggingFace PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`)
directly into an existing Qwen4-35B-A3B `.basalt` pack in a single streaming write pass:
  - Applies `W_new = W_base + scale * perm(B @ A)` in FP32, respecting Qwen4 GatedDeltaNet
    value-head reordering (`gdn_block_source` / `gdn_index`) between HF checkpoints and GGUF.
  - Re-quantizes each merged tensor back into its exact original GGML dtype (`BF16`, `Q8_0`,
    `Q6_K`, `Q5_K`, `Q4_K`) using ggml reference quantizers.
  - Stream-copies every untouched section (`experts`, `hc8`, `dflash2/data`, `tokenizer/*`,
    `dense.index`, `experts.layout`) and every untouched tensor inside `dense` and `gguf`
    (including the 20.27 GiB `Q8_0` Engram) byte-for-byte from the base pack.
  - Supports `--self-test` (quantizer round-trip check against `ggufq.dequantize` on base
    tensors) and `--verify` (full section SHA-256, byte-identical untouched tensor checks,
    and FP32 finite/accuracy validation of all merged tensors).

Uses Basalt-Ada's `tools/model_file.py`, `tools/ggufq.py`, and `tools/convert/model_sections.py`
without mutating `Basalt-Ada`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASALT_TOOLS = ROOT / "Basalt-Ada" / "tools"
BASALT_CONVERT = BASALT_TOOLS / "convert"
sys.path.insert(0, str(BASALT_TOOLS))
sys.path.insert(0, str(BASALT_CONVERT))

import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import COPY_CHUNK, ModelFile, SECTION_ALIGN  # noqa: E402

EXPECTED_DFLASH2_SHA256 = "e914eb40f680d0f46c29a8e472a9fb050660a6eca3b79fd6a231980d3b742468"

# HF module suffix -> (GGUF tensor suffix, GDN layout transform)
# Verified against Basalt-Ada/tools/convert/checkpoint.py:LAYER (lines 622-650)
HF_TO_GGUF: dict[str, tuple[str, str]] = {
    "linear_attn.in_proj_a": ("ssm_alpha.weight", "heads"),
    "linear_attn.in_proj_b": ("ssm_beta.weight", "heads"),
    "linear_attn.in_proj_qkv": ("attn_qkv.weight", "vrows"),
    "linear_attn.in_proj_z": ("attn_gate.weight", "zrows"),
    "linear_attn.out_proj": ("ssm_out.weight", "vcols"),
    "self_attn.q_proj": ("attn_q.weight", "id"),
    "self_attn.k_proj": ("attn_k.weight", "id"),
    "self_attn.v_proj": ("attn_v.weight", "id"),
    "self_attn.o_proj": ("attn_output.weight", "id"),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp.weight", "id"),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp.weight", "id"),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp.weight", "id"),
}

LORA_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+?)\.(lora_A|lora_B)(?:\.[^.]+)?\.weight$"
)


# ------------------------------------------------------------------ Pure-NumPy SafeTensors Reader
class SafeTensorsReader:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        self.data_start = 8 + hdr_len
        self.metadata = hdr.pop("__metadata__", {})
        self.tensors: dict[str, dict[str, Any]] = hdr

    def read_f32(self, key: str) -> np.ndarray:
        info = self.tensors[key]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        a, b = info["data_offsets"]
        raw = np.fromfile(self.path, dtype=np.uint8, count=b - a, offset=self.data_start + a)
        if dt == "F32":
            return raw.view("<f4").reshape(shape).copy()
        if dt == "F16":
            return raw.view("<f2").astype(np.float32).reshape(shape)
        if dt == "BF16":
            u16 = raw.view("<u2").astype(np.uint32)
            return (u16 << 16).view(np.float32).reshape(shape)
        raise ValueError(f"{key}: unsupported safetensors dtype {dt}")


# ------------------------------------------------------------------ GGML Quantizers (Q4_K / Q5_K / Q6_K / Q8_0 / BF16)
def _nearest_int(x: np.ndarray) -> np.ndarray:
    """Match ggml's `nearest_int`: floor(x + 0.5) for non-negative, or standard half-away/nearest."""
    # ggml uses (int)roundf(x) or (int)(x + 0.5f) for positive; np.floor(x + 0.5) matches positive values exactly
    return np.floor(x + np.float32(0.5))


def _make_qkx2_quants_vec(
    x: np.ndarray,
    nmax: int,
    rmin: float,
    rdelta: float,
    nstep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized port of ggml_quants.c:make_qkx2_quants for (M, 32) float32 sub-blocks (use_mad=false).

    Returns (scales[M], mins[M]) where mins >= 0 (positive magnitude of negative offset).
    """
    M = x.shape[0]
    # Weights: av_x + |x|
    av_x = np.sqrt(np.mean(x * x, axis=1, keepdims=True, dtype=np.float32))
    w = av_x + np.abs(x)
    sum_w = np.sum(w, axis=1, dtype=np.float32)
    sum_x = np.sum(w * x, axis=1, dtype=np.float32)

    xmin = np.minimum(np.min(x, axis=1), np.float32(0.0))
    xmax = np.max(x, axis=1)
    span = xmax - xmin
    nonzero = span > np.float32(0.0)
    safe_span = np.where(nonzero, span, np.float32(1.0))

    iscale = np.where(nonzero, np.float32(nmax) / safe_span, np.float32(0.0))
    best_scale = np.where(nonzero, safe_span / np.float32(nmax), np.float32(0.0))
    best_min = xmin.copy()  # <= 0

    l0 = np.clip(_nearest_int(iscale[:, None] * (x - xmin[:, None])), 0.0, float(nmax)).astype(np.float32)
    diff0 = best_scale[:, None] * l0 + best_min[:, None] - x
    best_err = np.sum(w * (diff0 * diff0), axis=1, dtype=np.float32)

    for step in range(nstep + 1):
        factor = np.float32(rmin + rdelta * step + nmax)
        isc = np.where(nonzero, factor / safe_span, np.float32(0.0))
        l_cur = np.clip(_nearest_int(isc[:, None] * (x - xmin[:, None])), 0.0, float(nmax)).astype(np.float32)
        wl = w * l_cur
        sum_l = np.sum(wl, axis=1, dtype=np.float32)
        sum_l2 = np.sum(wl * l_cur, axis=1, dtype=np.float32)
        sum_xl = np.sum(wl * x, axis=1, dtype=np.float32)
        D = sum_w * sum_l2 - sum_l * sum_l
        valid = nonzero & (D > np.float32(0.0))
        safe_D = np.where(valid, D, np.float32(1.0))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_D
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_D
        pos_min = this_min > np.float32(0.0)
        safe_l2 = np.where(sum_l2 > np.float32(0.0), sum_l2, np.float32(1.0))
        this_scale = np.where(pos_min, np.where(sum_l2 > np.float32(0.0), sum_xl / safe_l2, np.float32(0.0)), this_scale)
        this_min = np.where(pos_min, np.float32(0.0), this_min)
        diff = this_scale[:, None] * l_cur + this_min[:, None] - x
        cur_err = np.sum(w * (diff * diff), axis=1, dtype=np.float32)
        better = valid & (cur_err < best_err)
        best_err = np.where(better, cur_err, best_err)
        best_scale = np.where(better, this_scale, best_scale)
        best_min = np.where(better, this_min, best_min)

    return np.maximum(best_scale, np.float32(0.0)), np.maximum(-best_min, np.float32(0.0))


def _pack_k4_scales(ls: np.ndarray, lm: np.ndarray) -> np.ndarray:
    """Pack (nb, 8) uint8 6-bit scales `ls` and mins `lm` into (nb, 12) uint8 matching Q4_K/Q5_K."""
    nb = ls.shape[0]
    scales = np.empty((nb, 12), dtype=np.uint8)
    scales[:, 0:4] = (ls[:, 0:4] & 0x3F) | ((ls[:, 4:8] & 0x30) << 2)
    scales[:, 4:8] = (lm[:, 0:4] & 0x3F) | ((lm[:, 4:8] & 0x30) << 2)
    scales[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)
    return scales


def _quantize_q4_k_chunk(xb: np.ndarray) -> np.ndarray:
    """Quantize (nb, 256) float32 -> (nb, 144) uint8 matching ggml quantize_row_q4_K_ref."""
    nb = xb.shape[0]
    sub = xb.reshape(nb * 8, 32)
    sc_f, mn_f = _make_qkx2_quants_vec(sub, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20)
    sc_f = sc_f.reshape(nb, 8)
    mn_f = mn_f.reshape(nb, 8)

    max_sc = np.max(sc_f, axis=1)
    max_mn = np.max(mn_f, axis=1)
    inv_sc = np.where(max_sc > 0.0, np.float32(63.0) / np.where(max_sc > 0.0, max_sc, np.float32(1.0)), np.float32(0.0))
    inv_mn = np.where(max_mn > 0.0, np.float32(63.0) / np.where(max_mn > 0.0, max_mn, np.float32(1.0)), np.float32(0.0))

    ls = np.clip(_nearest_int(inv_sc[:, None] * sc_f), 0, 63).astype(np.uint8)
    lm = np.clip(_nearest_int(inv_mn[:, None] * mn_f), 0, 63).astype(np.uint8)
    d16 = (max_sc / np.float32(63.0)).astype(np.float16)
    dmin16 = (max_mn / np.float32(63.0)).astype(np.float16)

    d_eff = d16.astype(np.float32)[:, None] * ls.astype(np.float32)  # (nb, 8)
    dm_eff = dmin16.astype(np.float32)[:, None] * lm.astype(np.float32)  # (nb, 8)

    x8 = xb.reshape(nb, 8, 32)
    safe_d = np.where(d_eff > 0.0, d_eff, np.float32(1.0))[:, :, None]
    q = np.where(
        d_eff[:, :, None] > 0.0,
        np.clip(_nearest_int((x8 + dm_eff[:, :, None]) / safe_d), 0, 15),
        0,
    ).astype(np.uint8)

    # Pack qs: 4 pairs of 32-value sub-blocks -> 128 bytes
    q_pairs = q.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)

    out = np.empty((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin16.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = _pack_k4_scales(ls, lm)
    out[:, 16:144] = qs
    return out


def _quantize_q5_k_chunk(xb: np.ndarray) -> np.ndarray:
    """Quantize (nb, 256) float32 -> (nb, 176) uint8 matching ggml quantize_row_q5_K_ref."""
    nb = xb.shape[0]
    sub = xb.reshape(nb * 8, 32)
    sc_f, mn_f = _make_qkx2_quants_vec(sub, nmax=31, rmin=-0.5, rdelta=0.1, nstep=15)
    sc_f = sc_f.reshape(nb, 8)
    mn_f = mn_f.reshape(nb, 8)

    max_sc = np.max(sc_f, axis=1)
    max_mn = np.max(mn_f, axis=1)
    inv_sc = np.where(max_sc > 0.0, np.float32(63.0) / np.where(max_sc > 0.0, max_sc, np.float32(1.0)), np.float32(0.0))
    inv_mn = np.where(max_mn > 0.0, np.float32(63.0) / np.where(max_mn > 0.0, max_mn, np.float32(1.0)), np.float32(0.0))

    ls = np.clip(_nearest_int(inv_sc[:, None] * sc_f), 0, 63).astype(np.uint8)
    lm = np.clip(_nearest_int(inv_mn[:, None] * mn_f), 0, 63).astype(np.uint8)
    d16 = (max_sc / np.float32(63.0)).astype(np.float16)
    dmin16 = (max_mn / np.float32(63.0)).astype(np.float16)

    d_eff = d16.astype(np.float32)[:, None] * ls.astype(np.float32)
    dm_eff = dmin16.astype(np.float32)[:, None] * lm.astype(np.float32)

    x8 = xb.reshape(nb, 8, 32)
    safe_d = np.where(d_eff > 0.0, d_eff, np.float32(1.0))[:, :, None]
    q = np.where(
        d_eff[:, :, None] > 0.0,
        np.clip(_nearest_int((x8 + dm_eff[:, :, None]) / safe_d), 0, 31),
        0,
    ).astype(np.uint8)

    ql_part = (q & np.uint8(0x0F)).reshape(nb, 4, 2, 32)
    qs = (ql_part[:, :, 0, :] | (ql_part[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)

    qh_bits = (q >> np.uint8(4)) & np.uint8(1)  # (nb, 8, 32)
    shifts = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
    qh = np.bitwise_or.reduce(qh_bits << shifts, axis=1)  # (nb, 32)

    out = np.empty((nb, 176), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dmin16.view(np.uint8).reshape(nb, 2)
    out[:, 4:16] = _pack_k4_scales(ls, lm)
    out[:, 16:48] = qh
    out[:, 48:176] = qs
    return out


def quantize_tensor(x: np.ndarray, type_name: str, pool: ThreadPoolExecutor | None = None) -> bytes:
    """Quantize float32 array `x` into exact GGML bytes for `type_name`."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite values before {type_name} quantization")
    if type_name == "BF16":
        return ggufq.BF16.quantize(x).tobytes()
    if type_name == "F32":
        return x.astype("<f4").tobytes()
    if type_name == "F16":
        return x.astype("<f2").tobytes()
    if type_name == "Q8_0":
        return S.q8_0(x)

    if type_name in ("Q4_K", "Q5_K", "Q6_K"):
        nb = x.size // 256
        blocks = x.reshape(nb, 256)
        chunk_blocks = 2048
        slices = [blocks[i : i + chunk_blocks] for i in range(0, nb, chunk_blocks)]
        if type_name == "Q6_K":
            fn = lambda sl: np.frombuffer(S.q6_k(sl), dtype=np.uint8)
        elif type_name == "Q4_K":
            fn = _quantize_q4_k_chunk
        else:
            fn = _quantize_q5_k_chunk
        if pool is not None and len(slices) > 1:
            parts = list(pool.map(fn, slices))
        else:
            parts = [fn(sl) for sl in slices]
        return b"".join(p.tobytes() for p in parts)

    raise NotImplementedError(f"Unsupported target ggml_type: {type_name}")


def dequantize_tensor(raw: np.ndarray, type_name: str, shape_c: tuple[int, ...]) -> np.ndarray:
    """Dequantize raw uint8 bytes into C-order float32 array of `shape_c`."""
    if type_name == "F32":
        return raw.view("<f4").reshape(shape_c).copy()
    if type_name == "F16":
        return raw.view("<f2").astype(np.float32).reshape(shape_c)
    if type_name == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape_c)
    qt = ggufq.GGMLQuantizationType[type_name]
    vals = ggufq.dequantize(raw, qt)
    return np.ascontiguousarray(vals, dtype=np.float32).reshape(shape_c)


# ------------------------------------------------------------------ Adapter & Mapping Logic
def load_adapter_plan(adapter_dir: Path, allow_experts: bool = False) -> tuple[dict[str, Any], float, dict[str, tuple[str, str, str]], SafeTensorsReader]:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported peft_type: {cfg.get('peft_type')}")
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not supported by this script")
    if cfg.get("fan_in_fan_out"):
        raise ValueError("fan_in_fan_out=True is not supported")
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / float(r)

    st = SafeTensorsReader(st_path)
    pairs: dict[tuple[int, str], dict[str, str]] = {}
    for k in st.tensors:
        m = LORA_KEY_RE.match(k)
        if not m:
            raise ValueError(f"Unrecognized LoRA key: {k}")
        layer_idx, mod_suffix, ab = int(m.group(1)), m.group(2), m.group(3)
        if not allow_experts and ("experts" in mod_suffix or "ffn_" in mod_suffix and "_exps" in mod_suffix):
            raise ValueError(f"SAFETY GATE: adapter targets routed MoE experts ({k}); refusing to merge")
        pairs.setdefault((layer_idx, mod_suffix), {})[ab] = k

    # Map to GGUF tensor name -> (lora_A_key, lora_B_key, gdn_how)
    plan: dict[str, tuple[str, str, str]] = {}
    for (layer_idx, mod_suffix), ab_map in sorted(pairs.items()):
        if "lora_A" not in ab_map or "lora_B" not in ab_map:
            raise ValueError(f"Incomplete LoRA pair for layer {layer_idx} {mod_suffix}: {ab_map}")
        if mod_suffix not in HF_TO_GGUF:
            raise ValueError(f"No GGUF mapping for HF module suffix: {mod_suffix}")
        gguf_suffix, how = HF_TO_GGUF[mod_suffix]
        gguf_name = f"blk.{layer_idx}.{gguf_suffix}"
        plan[gguf_name] = (ab_map["lora_A"], ab_map["lora_B"], how)

    return cfg, scale, plan, st


def compute_lora_delta(
    st: SafeTensorsReader,
    key_a: str,
    key_b: str,
    how: str,
    scale: float,
    gdn_geom: tuple[int, int, int],
) -> np.ndarray:
    """Compute FP32 delta `(scale * (B @ A))` in GGUF row/col order `(ne1, ne0)`."""
    A = st.read_f32(key_a)  # (r, in)
    B = st.read_f32(key_b)  # (out, r)
    delta = (np.float32(scale) * (B @ A)).astype(np.float32, copy=False)
    k_heads, v_heads, head_dim = gdn_geom
    gdn_first = 2 * k_heads * head_dim
    if how == "id":
        return delta
    if how == "heads":
        idx = S.gdn_block_source(v_heads, k_heads)
        return np.ascontiguousarray(delta[idx, :])
    if how == "vrows":
        idx = S.gdn_index(delta.shape[0], gdn_first, v_heads, k_heads, head_dim)
        return np.ascontiguousarray(delta[idx, :])
    if how == "zrows":
        idx = S.gdn_index(delta.shape[0], 0, v_heads, k_heads, head_dim)
        return np.ascontiguousarray(delta[idx, :])
    if how == "vcols":
        idx = S.gdn_index(delta.shape[1], 0, v_heads, k_heads, head_dim)
        return np.ascontiguousarray(delta[:, idx])
    raise ValueError(f"Unknown GDN transform: {how}")


def parse_dense_index(raw: bytes) -> dict[str, tuple[int, int, str]]:
    """Return {name: (offset, length, kind)} for tensors physically stored in the `dense` section."""
    out: dict[str, tuple[int, int, str]] = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        r = line.split()
        if r[2] == "0" and r[4] == "0":
            continue
        out[r[0]] = (int(r[3]), int(r[4]), r[2])
    return out


def read_gdn_geom(meta: dict[str, Any]) -> tuple[int, int, int]:
    kv = meta["gguf_kv"]
    return (
        int(kv["qwen4exp.ssm.group_count"]),
        int(kv["qwen4exp.ssm.time_step_rank"]),
        int(kv["qwen4exp.ssm.state_size"]),
    )


# ------------------------------------------------------------------ Self-Test
def run_self_test(base_path: Path, workers: int) -> int:
    print(f"=== Quantizer Round-Trip Self-Test on {base_path.name} ===")
    m = ModelFile(str(base_path))
    meta = json.loads(m.read("meta"))
    gguf_off, _ = m.section("gguf")
    samples = {
        "Q8_0": "blk.0.ssm_alpha.weight",
        "Q4_K": "blk.0.attn_gate.weight",
        "Q5_K": "blk.0.ffn_gate_shexp.weight",
        "Q6_K": "blk.11.attn_k.weight",
    }
    ok = True
    with ThreadPoolExecutor(workers) as pool:
        for qtype, tname in samples.items():
            e = meta["tensors"][tname]
            assert e["type"] == qtype, f"{tname} is {e['type']}, expected {qtype}"
            ne0, ne1 = int(e["shape"][0]), int(e["shape"][1])
            raw = np.fromfile(base_path, dtype=np.uint8, count=e["bytes"], offset=gguf_off + e["offset"])
            w0 = dequantize_tensor(raw, qtype, (ne1, ne0))
            t0 = time.perf_counter()
            re_bytes = quantize_tensor(w0, qtype, pool=pool)
            dt = time.perf_counter() - t0
            assert len(re_bytes) == e["bytes"], f"{qtype} size mismatch: {len(re_bytes)} vs {e['bytes']}"
            w1 = dequantize_tensor(np.frombuffer(re_bytes, dtype=np.uint8), qtype, (ne1, ne0))
            diff = w1 - w0
            rmse = float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))
            w_rms = float(np.sqrt(np.mean(w0 * w0, dtype=np.float64)))
            rel_rmse = rmse / max(w_rms, 1e-12)
            max_abs = float(np.max(np.abs(diff)))
            status = "OK" if rel_rmse < 0.02 and np.isfinite(w1).all() else "FAIL"
            if status != "OK":
                ok = False
            print(f"  [{status}] {qtype:4s} ({tname}, {ne1}x{ne0}): rel_rmse={rel_rmse:.6f} max_abs={max_abs:.6f} time={dt:.2f}s")
    return 0 if ok else 1


# ------------------------------------------------------------------ Streaming Section Patcher
def stream_patched_section(
    src_path: Path,
    sec_off: int,
    sec_size: int,
    patches: list[tuple[int, bytes]],
):
    """Yield chunks of `[sec_off, sec_off + sec_size)` with non-overlapping `(rel_off, new_bytes)` spliced in."""
    patches_sorted = sorted(patches, key=lambda p: p[0])
    cursor = 0
    with open(src_path, "rb") as f:
        for rel_off, data in patches_sorted:
            if rel_off < cursor:
                raise ValueError(f"Overlapping patch at offset {rel_off} < cursor {cursor}")
            if rel_off > cursor:
                f.seek(sec_off + cursor)
                left = rel_off - cursor
                while left > 0:
                    b = f.read(min(COPY_CHUNK, left))
                    if not b:
                        raise IOError("Short read while streaming untouched gap")
                    yield b
                    left -= len(b)
            yield data
            cursor = rel_off + len(data)
        if cursor < sec_size:
            f.seek(sec_off + cursor)
            left = sec_size - cursor
            while left > 0:
                b = f.read(min(COPY_CHUNK, left))
                if not b:
                    raise IOError("Short read while streaming trailing bytes")
                yield b
                left -= len(b)


# ------------------------------------------------------------------ Build / Splice
def run_merge(
    base_path: Path,
    adapter_dir: Path,
    out_path: Path,
    name: str,
    workers: int,
    force: bool,
) -> int:
    t_start = time.perf_counter()
    if out_path.exists() and not force:
        raise SystemExit(f"Output exists: {out_path} (pass --force to overwrite)")

    cfg, scale, plan, st = load_adapter_plan(adapter_dir)
    m = ModelFile(str(base_path))
    meta = json.loads(m.read("meta"))
    gdn_geom = read_gdn_geom(meta)
    dense_map = parse_dense_index(m.read("dense.index"))

    print(f"Base pack : {base_path} ({base_path.stat().st_size / (1 << 30):.3f} GiB, {len(m.names())} sections)")
    print(f"Adapter   : {adapter_dir} (r={cfg['r']}, alpha={cfg['lora_alpha']}, scale={scale:.4f}, targets={len(plan)})")
    print(f"GDN geom  : k_heads={gdn_geom[0]}, v_heads={gdn_geom[1]}, head_dim={gdn_geom[2]}")

    # Verify every planned tensor exists in base_path and log dtype breakdown
    dtype_counts = Counter()
    dense_targets = 0
    gguf_off, gguf_size = m.section("gguf")
    dense_off, dense_size = m.section("dense")

    for tname in plan:
        if tname not in meta["tensors"]:
            raise ValueError(f"Targeted tensor missing from base pack meta.tensors: {tname}")
        e = meta["tensors"][tname]
        if e.get("section", "gguf") != "gguf":
            raise ValueError(f"Unexpected section for {tname}: {e.get('section')}")
        dtype_counts[e["type"]] += 1
        if tname in dense_map:
            dense_targets += 1

    print(f"Target dtype breakdown: {dict(dtype_counts)} (of which {dense_targets} also updated as BF16 in `dense`)")

    # Compute merged bytes for all targeted tensors (one tensor at a time -> low peak RAM)
    gguf_patches: list[tuple[int, bytes]] = []
    dense_patches: list[tuple[int, bytes]] = []
    merged_stats: dict[str, dict[str, Any]] = {}
    q8_shas: dict[str, tuple[str, float]] = {}

    t_q0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        for idx_i, (tname, (key_a, key_b, how)) in enumerate(sorted(plan.items()), 1):
            e = meta["tensors"][tname]
            qtype = e["type"]
            ne0, ne1 = int(e["shape"][0]), int(e["shape"][1])
            nbytes = int(e["bytes"])
            rel_off = int(e["offset"])

            raw_base = np.fromfile(base_path, dtype=np.uint8, count=nbytes, offset=gguf_off + rel_off)
            w_base = dequantize_tensor(raw_base, qtype, (ne1, ne0))
            delta = compute_lora_delta(st, key_a, key_b, how, scale, gdn_geom)
            if delta.shape != w_base.shape:
                raise ValueError(f"{tname}: shape mismatch base={w_base.shape} vs delta={delta.shape}")

            w_new = w_base + delta
            if not np.isfinite(w_new).all():
                raise ValueError(f"{tname}: non-finite values after LoRA merge")

            new_gguf_bytes = quantize_tensor(w_new, qtype, pool=pool)
            if len(new_gguf_bytes) != nbytes:
                raise ValueError(f"{tname}: re-quantized length {len(new_gguf_bytes)} != {nbytes}")
            gguf_patches.append((rel_off, new_gguf_bytes))

            # Check quant rounding vs FP32 target
            w_re = dequantize_tensor(np.frombuffer(new_gguf_bytes, dtype=np.uint8), qtype, (ne1, ne0))
            q_err = w_re - w_new
            q_rmse = float(np.sqrt(np.mean(q_err * q_err, dtype=np.float64)))
            d_rms = float(np.sqrt(np.mean(delta * delta, dtype=np.float64)))
            w_rms = float(np.sqrt(np.mean(w_base * w_base, dtype=np.float64)))

            merged_stats[tname] = {
                "type": qtype,
                "how": how,
                "delta_rms": round(d_rms, 7),
                "rel_delta": round(d_rms / max(w_rms, 1e-12), 6),
                "requant_rel_rmse": round(q_rmse / max(w_rms, 1e-12), 6),
            }

            # If tensor is also in `dense` (e.g., ssm_alpha / ssm_beta BF16), update `dense` directly from FP32 w_new
            if tname in dense_map:
                d_off, d_len, d_kind = dense_map[tname]
                if d_kind != "4":
                    raise ValueError(f"{tname}: unexpected dense.index kind {d_kind} (expected 4=BF16)")
                bf16_bytes = quantize_tensor(w_new, "BF16")
                if len(bf16_bytes) != d_len:
                    raise ValueError(f"{tname}: dense BF16 len {len(bf16_bytes)} != {d_len}")
                dense_patches.append((d_off, bf16_bytes))
                bf16_vals = (np.frombuffer(bf16_bytes, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(ne1, ne0)
                max_bf16_err = float(np.max(np.abs(bf16_vals.astype(np.float64) - w_re.astype(np.float64))))
                q8_shas[tname] = (hashlib.sha256(new_gguf_bytes).hexdigest(), max_bf16_err)

            if idx_i % 50 == 0 or idx_i == len(plan):
                print(
                    f"  merged {idx_i:3d}/{len(plan)} ({tname:32s} {qtype:4s} "
                    f"rel_delta={merged_stats[tname]['rel_delta']:.4f} "
                    f"requant_err={merged_stats[tname]['requant_rel_rmse']:.5f}) "
                    f"[{time.perf_counter() - t_q0:.1f}s]",
                    flush=True,
                )

    # Summarize requant error per dtype
    print("\n=== Re-Quantization Error Summary (single extra rounding pass) ===")
    for qt in sorted(dtype_counts):
        errs = [v["requant_rel_rmse"] for v in merged_stats.values() if v["type"] == qt]
        deltas = [v["rel_delta"] for v in merged_stats.values() if v["type"] == qt]
        print(
            f"  {qt:4s} ({len(errs):3d} tensors): "
            f"mean_rel_delta={np.mean(deltas):.4f} (max={np.max(deltas):.4f}) | "
            f"mean_requant_rel_rmse={np.mean(errs):.5f} (max={np.max(errs):.5f})"
        )

    # Update meta provenance
    new_meta = json.loads(json.dumps(meta))
    new_meta["name"] = name
    # Update conversions entries for dense-mirrored tensors (ssm_alpha / ssm_beta)
    if "conversions" in new_meta and isinstance(new_meta["conversions"].get("tensors"), list):
        for rec in new_meta["conversions"]["tensors"]:
            if isinstance(rec, dict) and rec.get("name") in q8_shas:
                sha_hex, max_err = q8_shas[rec["name"]]
                rec["source_sha256"] = sha_hex
                rec["max_abs_err"] = max_err
                rec["method"] = "lora-merge(fp32)->bf16 round-to-nearest-even"
    new_meta["lora_merge"] = {
        "base_pack": base_path.name,
        "adapter_dir": adapter_dir.name,
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        "r": int(cfg["r"]),
        "lora_alpha": float(cfg["lora_alpha"]),
        "scale": scale,
        "tensors_merged_gguf": len(gguf_patches),
        "tensors_merged_dense": len(dense_patches),
        "dtype_breakdown": dict(dtype_counts),
        "gdn_geom": {"k_heads": gdn_geom[0], "v_heads": gdn_geom[1], "head_dim": gdn_geom[2]},
    }
    meta_bytes = json.dumps(new_meta, ensure_ascii=False).encode("utf-8")

    # Write output pack atomically via stage_pack / publish_pack
    print(f"\nStreaming spliced pack to {out_path} ...", flush=True)
    t_w0 = time.perf_counter()
    partial, w = S.stage_pack(out_path)
    try:
        for sec_name in m.names():
            s_off, s_size = m.section(sec_name)
            if sec_name == "dense":
                written = w.add_chunks("dense", stream_patched_section(base_path, dense_off, dense_size, dense_patches))
                assert written == dense_size, f"dense written {written} != {dense_size}"
                print(f"  wrote patched section  dense ({written / (1 << 30):.3f} GiB) [{time.perf_counter() - t_w0:.1f}s]", flush=True)
            elif sec_name == "gguf":
                written = w.add_chunks("gguf", stream_patched_section(base_path, gguf_off, gguf_size, gguf_patches))
                assert written == gguf_size, f"gguf written {written} != {gguf_size}"
                print(f"  wrote patched section  gguf ({written / (1 << 30):.3f} GiB) [{time.perf_counter() - t_w0:.1f}s]", flush=True)
            elif sec_name == "meta":
                w.add_bytes("meta", meta_bytes)
                print(f"  wrote updated section  meta ({len(meta_bytes):,} B)", flush=True)
            else:
                w.add_file(sec_name, str(base_path), offset=s_off, size=s_size)
                print(f"  copied untouched       {sec_name:28s} ({s_size / (1 << 30):.3f} GiB) [{time.perf_counter() - t_w0:.1f}s]", flush=True)
        w.close()
        S.publish_pack(partial, out_path, force=force)
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        partial.unlink(missing_ok=True)
        raise

    print(f"\nDone: {out_path} ({out_path.stat().st_size:,} B / {out_path.stat().st_size / (1 << 30):.3f} GiB) in {time.perf_counter() - t_start:.1f}s")
    return 0


# ------------------------------------------------------------------ Verify
def _hash_range(path: Path, offset: int, size: int) -> str:
    h = hashlib.sha256()
    left = size
    with open(path, "rb") as f:
        f.seek(offset)
        while left > 0:
            b = f.read(min(COPY_CHUNK, left))
            if not b:
                raise IOError(f"{path}: short read at {offset}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def run_verify(base_path: Path, adapter_dir: Path, out_path: Path) -> int:
    t0 = time.perf_counter()
    print(f"=== Verifying Spliced Pack: {out_path.name} ===")
    mb = ModelFile(str(base_path))
    mo = ModelFile(str(out_path))
    problems: list[str] = []

    def fail(msg: str) -> None:
        problems.append(msg)
        print(f"  FAIL: {msg}", flush=True)

    # 1. Section alignment, internal SHA-256, and untouched section exact SHA-256 match
    if mb.names() != mo.names():
        fail(f"Section list mismatch: {mo.names()} vs {mb.names()}")

    print("1) Checking all section SHA-256 digests and 2 MiB alignment:")
    with ThreadPoolExecutor(4) as ex:
        sec_ok = dict(zip(mo.names(), ex.map(mo.verify, mo.names())))

    patched_sections = {"dense", "gguf", "meta"}
    for sec in mo.names():
        o_off, o_sz, o_dig = mo.sections[sec]
        b_off, b_sz, b_dig = mb.sections[sec]
        aligned = (o_off % SECTION_ALIGN == 0)
        if not sec_ok[sec]:
            fail(f"Section {sec}: internal SHA-256 mismatch")
        if not aligned:
            fail(f"Section {sec}: offset {o_off} not 2 MiB aligned")
        if sec not in patched_sections:
            if o_sz != b_sz or o_dig != b_dig:
                fail(f"Untouched section {sec} differs from base pack!")
            tag = "IDENTICAL to base"
        else:
            tag = "patched (sha256 ok)"
        print(f"  {sec:30s} size={o_sz:13d} sha256={o_dig.hex()[:16]}... [{tag}]")

    # Explicit dflash2/data SHA-256 check
    df_sha = mo.sections["dflash2/data"][2].hex()
    if df_sha != EXPECTED_DFLASH2_SHA256:
        fail(f"dflash2/data SHA-256 {df_sha} != expected {EXPECTED_DFLASH2_SHA256}")
    else:
        print(f"  [OK] dflash2/data exact SHA-256 verified: {df_sha}")

    # 2. Untouched tensors inside `dense` and `gguf` byte-identical to base pack
    cfg, scale, plan, st = load_adapter_plan(adapter_dir)
    meta_b = json.loads(mb.read("meta"))
    meta_o = json.loads(mo.read("meta"))
    gdn_geom = read_gdn_geom(meta_o)
    dense_map = parse_dense_index(mo.read("dense.index"))

    b_dense_off, _ = mb.section("dense")
    o_dense_off, _ = mo.section("dense")
    b_gguf_off, _ = mb.section("gguf")
    o_gguf_off, _ = mo.section("gguf")

    print("2) Verifying all untouched tensors in `dense` and `gguf` are byte-identical to base:")
    untouched_dense_ok = 0
    for tname, (rel_off, nbytes, _) in dense_map.items():
        if tname in plan:
            continue
        if _hash_range(base_path, b_dense_off + rel_off, nbytes) != _hash_range(out_path, o_dense_off + rel_off, nbytes):
            fail(f"Untouched dense tensor differs: {tname}")
        else:
            untouched_dense_ok += 1

    untouched_gguf_ok = 0
    for tname, e in meta_o["tensors"].items():
        if e.get("section", "gguf") != "gguf" or tname in plan:
            continue
        rel_off, nbytes = int(e["offset"]), int(e["bytes"])
        if _hash_range(base_path, b_gguf_off + rel_off, nbytes) != _hash_range(out_path, o_gguf_off + rel_off, nbytes):
            fail(f"Untouched gguf tensor differs: {tname}")
        else:
            untouched_gguf_ok += 1
    print(f"  [OK] Untouched dense tensors byte-identical: {untouched_dense_ok}/{len(dense_map) - len([k for k in plan if k in dense_map])}")
    print(f"  [OK] Untouched gguf tensors byte-identical : {untouched_gguf_ok}/{len(meta_o['tensors']) - len(plan)}")

    # 3. Validate all 310 merged tensors in `gguf` + 60 in `dense` (finite, changed, accurate)
    print("3) Verifying all merged tensors (finite, non-zero delta, accuracy vs FP32 target):")
    max_rel_err_by_type: dict[str, float] = {}
    checked_gguf = 0
    checked_dense = 0
    for tname, (key_a, key_b, how) in sorted(plan.items()):
        e = meta_o["tensors"][tname]
        qtype = e["type"]
        ne0, ne1 = int(e["shape"][0]), int(e["shape"][1])
        rel_off, nbytes = int(e["offset"]), int(e["bytes"])

        raw_b = np.fromfile(base_path, dtype=np.uint8, count=nbytes, offset=b_gguf_off + rel_off)
        raw_o = np.fromfile(out_path, dtype=np.uint8, count=nbytes, offset=o_gguf_off + rel_off)
        if np.array_equal(raw_b, raw_o):
            fail(f"Merged gguf tensor unchanged vs base: {tname}")
            continue
        w_b = dequantize_tensor(raw_b, qtype, (ne1, ne0))
        w_o = dequantize_tensor(raw_o, qtype, (ne1, ne0))
        if not np.isfinite(w_o).all():
            fail(f"Non-finite values in merged gguf tensor: {tname}")
            continue
        delta = compute_lora_delta(st, key_a, key_b, how, scale, gdn_geom)
        target = w_b + delta
        err = w_o - target
        rel_rmse = float(np.sqrt(np.mean(err * err, dtype=np.float64))) / max(float(np.sqrt(np.mean(target * target, dtype=np.float64))), 1e-12)
        max_rel_err_by_type[qtype] = max(max_rel_err_by_type.get(qtype, 0.0), rel_rmse)
        tol = {"Q8_0": 0.008, "Q6_K": 0.025, "Q5_K": 0.045, "Q4_K": 0.085}.get(qtype, 0.085)
        if rel_rmse > tol:
            fail(f"{tname} ({qtype}): rel_rmse={rel_rmse:.5f} exceeds tol={tol}")
        checked_gguf += 1

        if tname in dense_map:
            d_off, d_len, _ = dense_map[tname]
            raw_db = np.fromfile(base_path, dtype=np.uint8, count=d_len, offset=b_dense_off + d_off)
            raw_do = np.fromfile(out_path, dtype=np.uint8, count=d_len, offset=o_dense_off + d_off)
            if np.array_equal(raw_db, raw_do):
                fail(f"Merged dense tensor unchanged vs base: {tname}")
                continue
            wd_o = dequantize_tensor(raw_do, "BF16", (ne1, ne0))
            if not np.isfinite(wd_o).all():
                fail(f"Non-finite values in merged dense tensor: {tname}")
                continue
            derr = wd_o - target
            d_rel = float(np.sqrt(np.mean(derr * derr, dtype=np.float64))) / max(float(np.sqrt(np.mean(target * target, dtype=np.float64))), 1e-12)
            max_rel_err_by_type["BF16(dense)"] = max(max_rel_err_by_type.get("BF16(dense)", 0.0), d_rel)
            if d_rel > 0.005:
                fail(f"{tname} (dense BF16): rel_rmse={d_rel:.5f} exceeds 0.005")
            checked_dense += 1

    print(f"  [OK] Merged gguf tensors verified : {checked_gguf}/{len(plan)}")
    print(f"  [OK] Merged dense tensors verified: {checked_dense}/{len([k for k in plan if k in dense_map])}")
    print(f"  Max rel_rmse vs exact FP32 target : { {k: round(v, 6) for k, v in sorted(max_rel_err_by_type.items())} }")

    dt = time.perf_counter() - t0
    if problems:
        print(f"\nVERIFY FAILED ({len(problems)} problems) in {dt:.1f}s")
        return 1
    print(f"\nVERIFY OK in {dt:.1f}s (0 problems)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Splice a HuggingFace PEFT LoRA adapter into a Basalt-Ada v2 .basalt pack")
    ap.add_argument("--base", type=Path, required=True, help="Source .basalt pack (never modified)")
    ap.add_argument("--adapter", type=Path, help="Directory with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", type=Path, help="Destination .basalt pack")
    ap.add_argument("--name", default="Qwen4-35B-A3B LoRA Merged", help="Model display name in meta")
    ap.add_argument("--workers", type=int, default=4, help="Quantization worker threads")
    ap.add_argument("--force", action="store_true", help="Overwrite --out if it exists")
    ap.add_argument("--self-test", action="store_true", help="Run quantizer round-trip self-test on --base and exit")
    ap.add_argument("--verify", action="store_true", help="Verify --out against --base + --adapter and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.base, args.workers)
    if not args.adapter or not args.out:
        ap.error("--adapter and --out are required unless --self-test is passed")
    if args.verify:
        return run_verify(args.base, args.adapter, args.out)
    return run_merge(args.base, args.adapter, args.out, args.name, args.workers, args.force)


if __name__ == "__main__":
    sys.exit(main())
