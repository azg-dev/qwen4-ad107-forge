#!/usr/bin/env python3
"""
scripts/convert_gsq_rco_to_basalt.py — Reproducible GSQ-RCO GGUF -> Basalt-Ada v2 converter.

Wraps Basalt-Ada/tools/convert/convert.py and verify_pack.py without mutating Basalt-Ada
source files, applying all 4 verified GSQ-RCO conversion fixes:

  1. 20 Full-Attention BF16 attn_k.weight / attn_v.weight -> Q8_0:
     Detects the 10 full-attention layers' BF16 attn_k.weight and attn_v.weight
     ([2048, 512], 2 MiB each) and quantizes strictly those 20 projection tensors
     in memory to Q8_0 via ggml reference symmetric rounding (d = amax / 127 in FP16,
     8-bit signed codes), keeping every other non-pool tensor byte-identical.
  2. Vocab Padding Compatibility (basalt#1539):
     Validates vocabulary equivalence with convert.same_tokens(), treating llama.cpp's
     243 [PADn] and HF/tiktoken <|reserved_token_n|> unused padding slots as equivalent
     without altering token IDs or tokenizer behavior.
  3. Shard 2 Split Metadata + Clean 40-Layer Body:
     Aligns Shard 2's 4-byte INT32 split.tensors.count to shard1_tensors + 1 (either
     patching a standalone Shard 2 GGUF header or synthesizing a header-only descriptor
     that streams Q8_0 per_layer_token_embd.weight directly from an existing .basalt
     pack with zero extra SSD write), allowing qwen4exp.drop_nextn() to cleanly drop
     the blk.40.* MTP layer (41 -> 40 layers) with zero orphan bytes in experts.
  4. Byte-Identical dflash2/data Carryover:
     Preserves meta["dflash2"] and streams dflash2/data (539,893,760 B) byte-for-byte
     from the reference .basalt pack in a single write pass, verifying exact SHA-256.

Usage:
  # Convert reusing Q8_0 Engram + dflash2/data from baseline.basalt (zero extra SSD staging):
  .venv\\Scripts\\python.exe scripts/convert_gsq_rco_to_basalt.py ^
      --shard1 D:\\Qwen4-models\\_stage_swift_iq3xxs\\Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
      --engram-from models/Qwen4-35B-A3B-baseline.basalt ^
      --dflash2-from models/Qwen4-35B-A3B-baseline.basalt ^
      --out models/Qwen4-35B-A3B-swift-gsqrco-iq3xxs.basalt ^
      --name "Swift-Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 Engram"

  # Or with a standalone Shard 2 ngram-Q8_0 GGUF:
  .venv\\Scripts\\python.exe scripts/convert_gsq_rco_to_basalt.py ^
      --shard1 ...-00001-of-00002.gguf --shard2 ...-ngram-Q8_0.gguf_file ^
      --dflash2-from models/Qwen4-35B-A3B-baseline.basalt --out ...

  # Bitwise verify an existing pack:
  .venv\\Scripts\\python.exe scripts/convert_gsq_rco_to_basalt.py --verify models/Qwen4-35B-A3B-swift-gsqrco-iq3xxs.basalt ^
      --shard1 ...-00001-of-00002.gguf --engram-from models/Qwen4-35B-A3B-baseline.basalt ^
      --dflash2-from models/Qwen4-35B-A3B-baseline.basalt
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "Basalt-Ada" / "tools"
CONVERT_DIR = TOOLS_DIR / "convert"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(CONVERT_DIR))

import arch as A  # noqa: E402
import convert as C  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack as V  # noqa: E402
from gguf_reader import GGUFFile, GGUF_MAGIC  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

EXPECTED_DFLASH2_BYTES = 539_893_760
EXPECTED_DFLASH2_SHA_PREFIX = "e914eb40"
EXPECTED_DFLASH2_SHA_SUFFIX = "742468"
PLE_TENSOR_NAME = "per_layer_token_embd.weight"


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_virtual_shard2_header(path: Path, ple_meta: dict, total_tensors: int) -> None:
    """Write a minimal GGUF v3 header-only stub for Shard 2 (split.no=1, split.count=2)."""
    buf = bytearray()
    # Header: magic, version=3, n_tensors=1, n_kv=3
    buf += struct.pack("<IIQQ", GGUF_MAGIC, 3, 1, 3)
    # KV 1: split.no = 1 (u16 / u32 -> type 4 = u32)
    buf += _gguf_str("split.no") + struct.pack("<II", 4, 1)
    # KV 2: split.count = 2 (type 4 = u32)
    buf += _gguf_str("split.count") + struct.pack("<II", 4, 2)
    # KV 3: split.tensors.count = total_tensors (type 5 = i32)
    buf += _gguf_str("split.tensors.count") + struct.pack("<Ii", 5, int(total_tensors))
    # Tensor info: per_layer_token_embd.weight
    shape = [int(d) for d in ple_meta["shape"]]
    buf += _gguf_str(PLE_TENSOR_NAME)
    buf += struct.pack("<I", len(shape))
    for d in shape:
        buf += struct.pack("<Q", d)
    buf += struct.pack("<IQ", int(ple_meta["type_id"]), 0)
    # Pad to 32-byte alignment
    pad = (-len(buf)) % 32
    buf += b"\0" * pad
    path.write_bytes(bytes(buf))


def patch_shard2_split_tensor_count(shard2_path: Path, expected_total: int) -> tuple[int, int]:
    """Inspect Shard 2's GGUF KV header and patch the 4-byte INT32/UINT32 split.tensors.count if needed."""
    with shard2_path.open("r+b") as fh:
        magic = struct.unpack("<I", fh.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"{shard2_path}: not a GGUF v3 file (magic {magic:#x})")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if version != 3:
            raise ValueError(f"{shard2_path}: unsupported GGUF version {version}")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", fh.read(8))
            return fh.read(n).decode("utf-8", "replace")

        def skip_val(vtype: int) -> None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in fixed:
                fh.seek(fixed[vtype], os.SEEK_CUR)
            elif vtype == 8:
                (n,) = struct.unpack("<Q", fh.read(8))
                fh.seek(n, os.SEEK_CUR)
            elif vtype == 9:
                et, count = struct.unpack("<IQ", fh.read(12))
                if et in fixed:
                    fh.seek(fixed[et] * count, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF metadata type {vtype}")

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", fh.read(4))
            if key == "split.tensors.count":
                if vtype not in (4, 5):
                    raise ValueError(f"{shard2_path}: split.tensors.count has type {vtype}, expected u32/i32")
                pos = fh.tell()
                fmt = "<I" if vtype == 4 else "<i"
                (old_val,) = struct.unpack(fmt, fh.read(4))
                if old_val != expected_total:
                    fh.seek(pos)
                    fh.write(struct.pack(fmt, expected_total))
                    fh.flush()
                return old_val, expected_total
            skip_val(vtype)
    raise ValueError(f"{shard2_path}: split.tensors.count key not found in GGUF header")


def inspect_shard1_and_validate(
    shard1: Path,
    dflash2_base: Path,
    engram_base: Path | None,
) -> dict:
    """Validate Fix 1 (20 BF16 attn_k/v), Fix 2 (vocab padding), Fix 3 (41->40 MTP), Fix 4 (dflash2/data)."""
    g1 = GGUFFile(shard1)
    qwen = A.for_architecture("qwen4exp")

    # Fix 1 check: strictly detect the 20 full-attention BF16 attn_k/attn_v projections (excluding blk.40.*)
    block_count = int(g1.metadata.get("qwen4exp.block_count", 0))
    nextn = int(g1.metadata.get("qwen4exp.nextn_predict_layers", 0) or 0)
    main_layers = block_count - nextn
    drop_layers = set(range(main_layers, block_count))

    bf16_kv_targets: list[tuple[str, list[int], int]] = []
    other_q8_proj: list[str] = []
    for t in g1.tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        if m and int(m.group(1)) in drop_layers:
            continue
        if qwen.needs_q8_proj(t.name, t.type_name, t.shape):
            if t.type_name == "BF16" and (t.name.endswith(".attn_k.weight") or t.name.endswith(".attn_v.weight")):
                bf16_kv_targets.append((t.name, [int(d) for d in t.shape], int(t.expected_bytes() or 0)))
            else:
                other_q8_proj.append(t.name)

    if other_q8_proj:
        raise RuntimeError(f"Unexpected non-attn_k/v float projections matching needs_q8_proj: {other_q8_proj}")
    if len(bf16_kv_targets) != 20:
        raise RuntimeError(
            f"Expected exactly 20 BF16 full-attention attn_k/attn_v tensors, found {len(bf16_kv_targets)}"
        )
    for name, shape, nbytes in bf16_kv_targets:
        if shape != [2048, 512] or nbytes != 2 * 1024 * 1024:
            raise RuntimeError(f"Unexpected geometry for {name}: shape={shape}, bytes={nbytes}")

    # Fix 2 check: vocabulary padding compatibility ([PADn] vs <|reserved_token_n|>, basalt#1539)
    df_model = ModelFile(str(dflash2_base))
    df_meta = json.loads(df_model.read("meta"))
    base_toks = df_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens")
    shard_toks = g1.metadata.get("tokenizer.ggml.tokens")
    if not C.same_tokens(base_toks, shard_toks):
        raise RuntimeError(
            f"Vocabulary mismatch between {shard1.name} and {dflash2_base.name} "
            "(even after [PADn] <-> <|reserved_token_n|> compatibility)"
        )
    pad_diffs = sum(1 for a, b in zip(base_toks, shard_toks) if a != b)

    # Fix 3 check: shard1 tensor count and blk.40.* MTP layer
    shard1_tensors = len(g1.tensors)
    expected_total_tensors = shard1_tensors + 1
    blk40_tensors = [t.name for t in g1.tensors if t.name.startswith(f"blk.{main_layers}.")]

    # Fix 4 check: dflash2/data presence, exact size, and SHA-256
    if "dflash2/data" not in df_model.sections or not df_meta.get("dflash2"):
        raise RuntimeError(f"{dflash2_base} does not contain dflash2/data and meta['dflash2']")
    df_off, df_size, df_sha_bytes = df_model.sections["dflash2/data"]
    df_sha = df_sha_bytes.hex()
    if df_size != EXPECTED_DFLASH2_BYTES:
        raise RuntimeError(f"{dflash2_base} dflash2/data is {df_size:,} B, expected {EXPECTED_DFLASH2_BYTES:,} B")
    if not (df_sha.startswith(EXPECTED_DFLASH2_SHA_PREFIX) and df_sha.endswith(EXPECTED_DFLASH2_SHA_SUFFIX)):
        raise RuntimeError(f"{dflash2_base} dflash2/data SHA-256 {df_sha} does not match expected e914eb40...742468")

    # Engram reuse metadata (if --engram-from is set)
    engram_info = None
    if engram_base is not None:
        em = ModelFile(str(engram_base))
        em_meta = json.loads(em.read("meta"))
        em_toks = em_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens")
        if not C.same_tokens(em_toks, shard_toks):
            raise RuntimeError(f"Vocabulary mismatch between {shard1.name} and engram base {engram_base.name}")
        ple = em_meta["tensors"].get(PLE_TENSOR_NAME)
        if not ple or ple.get("type") != "Q8_0" or ple.get("type_id") != 8:
            raise RuntimeError(f"{engram_base} does not have a Q8_0 {PLE_TENSOR_NAME} tensor")
        gguf_off, gguf_size = em.section("gguf")
        if int(ple["offset"]) + int(ple["bytes"]) > gguf_size:
            raise RuntimeError(f"{engram_base}: {PLE_TENSOR_NAME} lies outside gguf section")
        engram_info = {
            "base_path": engram_base.resolve(),
            "abs_offset": gguf_off + int(ple["offset"]),
            "bytes": int(ple["bytes"]),
            "ple_meta": ple,
        }

    return {
        "shard1_tensors": shard1_tensors,
        "expected_total_tensors": expected_total_tensors,
        "block_count": block_count,
        "main_layers": main_layers,
        "nextn_layers": nextn,
        "blk40_count": len(blk40_tensors),
        "bf16_kv_count": len(bf16_kv_targets),
        "bf16_kv_names": [x[0] for x in bf16_kv_targets],
        "vocab_size": len(shard_toks),
        "vocab_pad_diffs": pad_diffs,
        "dflash2_base_path": dflash2_base.resolve(),
        "dflash2_off": df_off,
        "dflash2_size": df_size,
        "dflash2_sha": df_sha,
        "dflash2_meta": df_meta["dflash2"],
        "engram_info": engram_info,
    }


@contextlib.contextmanager
def patched_engram_source_model(stub_shard2_path: Path | None, engram_info: dict | None):
    """Redirect virtual Shard 2's per_layer_token_embd.weight to the baseline .basalt pack without copying 20.27 GiB."""
    if stub_shard2_path is None or engram_info is None:
        yield
        return

    orig_cls = S.SourceModel
    stub_resolved = stub_shard2_path.resolve()
    base_path = engram_info["base_path"]
    abs_offset = engram_info["abs_offset"]

    class _EngramReuseSourceModel(orig_cls):
        def __init__(self, paths, described=frozenset(), size_of=None):
            resolved_paths = [Path(p).resolve() for p in paths]
            if stub_resolved not in resolved_paths:
                super().__init__(paths, described=described, size_of=size_of)
                return
            # Allow the header-only stub shard to pass SourceModel's size check via `described`
            ext_described = frozenset(described) | {PLE_TENSOR_NAME}
            super().__init__(paths, described=ext_described, size_of=size_of)
            if PLE_TENSOR_NAME not in self.where:
                raise S.ConvertError(f"virtual shard2 did not register {PLE_TENSOR_NAME}")
            g, t, p = self.where[PLE_TENSOR_NAME]
            idx = self.paths.index(p)
            # Point Shard 2 directly at baseline.basalt's exact byte range for per_layer_token_embd.weight
            g.data_start = abs_offset
            t.offset = 0
            self.paths[idx] = base_path
            self.sizes[idx] = base_path.stat().st_size
            self.where[PLE_TENSOR_NAME] = (g, t, base_path)
            self.short.discard(PLE_TENSOR_NAME)

    S.SourceModel = _EngramReuseSourceModel
    try:
        yield
    finally:
        S.SourceModel = orig_cls


@contextlib.contextmanager
def patched_dflash2_writer(info: dict):
    """Inject byte-identical dflash2/data and meta['dflash2'] in the single ModelWriter pass."""
    orig_stage_pack = S.stage_pack

    class _DFlash2ModelWriter(ModelWriter):
        def add_bytes(self, name: str, data: bytes) -> None:
            if name != "meta":
                return super().add_bytes(name, data)
            # Write dflash2/data right before meta (matches baseline.basalt section order)
            self.add_file(
                "dflash2/data",
                str(info["dflash2_base_path"]),
                info["dflash2_off"],
                info["dflash2_size"],
            )
            written_name, _, written_size, written_sha_bytes = self.entries[-1]
            written_sha = written_sha_bytes.hex()
            if written_name != "dflash2/data" or written_size != info["dflash2_size"] or written_sha != info["dflash2_sha"]:
                raise S.ConvertError(
                    f"dflash2/data integrity mismatch: size={written_size} (exp {info['dflash2_size']}), "
                    f"sha256={written_sha} (exp {info['dflash2_sha']})"
                )
            print(
                f"  {'dflash2/data':<44} {written_size / (1 << 30):9.3f} GiB   sha256={written_sha[:12]}..{written_sha[-6:]} OK",
                flush=True,
            )
            meta = json.loads(data.decode("utf-8"))
            meta["dflash2"] = info["dflash2_meta"]
            meta["gsq_rco_conversion"] = {
                "tool": "scripts/convert_gsq_rco_to_basalt.py",
                "bf16_attn_kv_to_q8_0_count": info["bf16_kv_count"],
                "bf16_attn_kv_to_q8_0_tensors": info["bf16_kv_names"],
                "vocab_pad_diffs": info["vocab_pad_diffs"],
                "dropped_mtp_layers": info["nextn_layers"],
                "engram_reused_from": info["engram_info"]["base_path"].name if info["engram_info"] else None,
                "dflash2_carried_from": info["dflash2_base_path"].name,
                "dflash2_sha256": written_sha,
            }
            new_data = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return super().add_bytes("meta", new_data)

    def _wrapped_stage_pack(out: Path):
        partial, w = orig_stage_pack(out)
        w.__class__ = _DFlash2ModelWriter
        return partial, w

    S.stage_pack = _wrapped_stage_pack
    try:
        yield
    finally:
        S.stage_pack = orig_stage_pack


def run_convert(args: argparse.Namespace) -> int:
    shard1 = Path(args.shard1).resolve()
    out = Path(args.out).resolve()
    dflash2_base = Path(args.dflash2_from).resolve()
    engram_base = Path(args.engram_from).resolve() if args.engram_from else None
    shard2 = Path(args.shard2).resolve() if args.shard2 else None

    if bool(shard2) == bool(engram_base):
        raise SystemExit("Specify exactly one of --shard2 or --engram-from")

    info = inspect_shard1_and_validate(shard1, dflash2_base, engram_base)

    print("=== GSQ-RCO -> Basalt-Ada Pre-Flight Summary ===", flush=True)
    print(f"  Shard 1                 : {shard1} ({shard1.stat().st_size / (1 << 30):.3f} GiB, {info['shard1_tensors']} tensors)", flush=True)
    print(f"  Fix 1 (BF16->Q8_0 k/v)  : {info['bf16_kv_count']} full-attention attn_k/attn_v tensors detected (2 MiB each)", flush=True)
    print(f"  Fix 2 (Vocab compat)    : {info['vocab_size']} tokens verified (same_tokens=True, pad name diffs={info['vocab_pad_diffs']})", flush=True)
    print(f"  Fix 3 (41->40 MTP drop) : blk.{info['main_layers']}.* ({info['blk40_count']} tensors) will be dropped; split.tensors.count={info['expected_total_tensors']}", flush=True)
    print(f"  Fix 4 (dflash2/data)    : {info['dflash2_size']:,} B from {dflash2_base.name} (sha256={info['dflash2_sha'][:12]}..{info['dflash2_sha'][-6:]})", flush=True)

    with tempfile.TemporaryDirectory(prefix="gsqrco_shard2_") as tmp:
        stub_path: Path | None = None
        if shard2 is not None:
            old_cnt, new_cnt = patch_shard2_split_tensor_count(shard2, info["expected_total_tensors"])
            print(f"  Shard 2 (standalone)    : {shard2} (split.tensors.count: {old_cnt} -> {new_cnt})", flush=True)
            gguf_inputs = [str(shard1), str(shard2)]
        else:
            stub_path = Path(tmp) / "virtual-engram-00002-of-00002.gguf"
            _write_virtual_shard2_header(stub_path, info["engram_info"]["ple_meta"], info["expected_total_tensors"])
            print(
                f"  Engram Q8_0 (reused)    : streaming {info['engram_info']['bytes']:,} B directly from {engram_base.name} "
                f"(offset={info['engram_info']['abs_offset']:,}, zero temp copy)",
                flush=True,
            )
            gguf_inputs = [str(shard1), str(stub_path)]

        ns = types.SimpleNamespace(
            gguf=gguf_inputs,
            out=str(out),
            name=args.name,
            compat_bf16=True,
            no_vision=True,
            force=args.force,
            dry_run=args.dry_run,
            sections_from=None,
            mmproj=None,
            hf_dir=None,
            dspark=None,
            mtp_source=None,
            mtp_dense=None,
            draft_vocab=None,
            workers=args.workers,
        )

        with patched_engram_source_model(stub_path, info["engram_info"]), patched_dflash2_writer(info):
            C.convert(ns)

    if not args.dry_run:
        m = ModelFile(str(out))
        meta = json.loads(m.read("meta"))
        q8_convs = [r for r in (meta.get("conversions") or {}).get("tensors", []) if r.get("dst_type") == "Q8_0"]
        print(
            f"\n=== Post-Pack Check ===\n"
            f"  Output         : {out} ({out.stat().st_size:,} B / {out.stat().st_size / (1 << 30):.3f} GiB)\n"
            f"  Sections       : {len(m.names())} ({', '.join(m.names())})\n"
            f"  Q8_0 converted : {len(q8_convs)} tensors (expected 20)\n"
            f"  dflash2/data   : {m.sections['dflash2/data'][1]:,} B, sha256={m.sections['dflash2/data'][2].hex()}",
            flush=True,
        )
        if len(q8_convs) != 20:
            raise RuntimeError(f"Expected 20 Q8_0 conversions recorded in meta.conversions, got {len(q8_convs)}")
    return 0


def run_verify(args: argparse.Namespace) -> int:
    pack = Path(args.verify).resolve()
    shard1 = Path(args.shard1).resolve()
    dflash2_base = Path(args.dflash2_from).resolve()
    engram_base = Path(args.engram_from).resolve() if args.engram_from else None
    shard2 = Path(args.shard2).resolve() if args.shard2 else None

    if bool(shard2) == bool(engram_base):
        raise SystemExit("Specify exactly one of --shard2 or --engram-from for --verify")

    info = inspect_shard1_and_validate(shard1, dflash2_base, engram_base)

    with tempfile.TemporaryDirectory(prefix="gsqrco_verify_") as tmp:
        stub_path: Path | None = None
        if shard2 is not None:
            gguf_inputs = [str(shard1), str(shard2)]
        else:
            stub_path = Path(tmp) / "virtual-engram-00002-of-00002.gguf"
            _write_virtual_shard2_header(stub_path, info["engram_info"]["ple_meta"], info["expected_total_tensors"])
            gguf_inputs = [str(shard1), str(stub_path)]

        with patched_engram_source_model(stub_path, info["engram_info"]):
            ok = V.verify(str(pack), gguf_inputs, args.workers)

    # Additional explicit checks for GSQ-RCO invariants
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    extras_ok = True

    # 1. Verify exact 20 BF16 -> Q8_0 attn_k/attn_v conversions
    q8_convs = sorted(r["name"] for r in (meta.get("conversions") or {}).get("tensors", []) if r.get("dst_type") == "Q8_0")
    if q8_convs != sorted(info["bf16_kv_names"]):
        print(f"  FAIL Q8_0 conversion set mismatch: got {len(q8_convs)}, expected {len(info['bf16_kv_names'])}", flush=True)
        extras_ok = False
    else:
        print(f"  OK   20/20 BF16 -> Q8_0 attn_k/attn_v conversions verified via ggml reference rounding", flush=True)

    # 2. Verify 40-layer clean body (no blk.40.* anywhere)
    layout_lines = [l for l in m.read("experts.layout").decode("utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if len(layout_lines) != 40 or any(n.startswith("blk.40.") for n in meta.get("tensors", {})):
        print(f"  FAIL expected 40 expert layers and zero blk.40.* tensors, got {len(layout_lines)} layers", flush=True)
        extras_ok = False
    else:
        print(f"  OK   40 expert layers, zero blk.40.* MTP tensors, zero orphan bytes in experts", flush=True)

    # 3. Verify byte-identical dflash2/data against baseline
    if "dflash2/data" not in m.sections:
        print("  FAIL dflash2/data section missing", flush=True)
        extras_ok = False
    else:
        _, df_sz, df_sha_b = m.sections["dflash2/data"]
        df_sha = df_sha_b.hex()
        if df_sz != info["dflash2_size"] or df_sha != info["dflash2_sha"] or meta.get("dflash2") != info["dflash2_meta"]:
            print(f"  FAIL dflash2/data mismatch: size={df_sz}, sha256={df_sha}", flush=True)
            extras_ok = False
        else:
            print(f"  OK   dflash2/data byte-identical ({df_sz:,} B, sha256={df_sha})", flush=True)

    return 0 if (ok and extras_ok) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible GSQ-RCO GGUF -> Basalt-Ada v2 converter & verifier")
    ap.add_argument("--shard1", required=True, help="Path to GSQ-RCO Shard 1 GGUF")
    ap.add_argument("--shard2", default="", help="Path to standalone Q8_0 Engram Shard 2 GGUF")
    ap.add_argument(
        "--engram-from",
        default="",
        help="Path to existing .basalt pack to stream Q8_0 per_layer_token_embd.weight directly from",
    )
    ap.add_argument(
        "--dflash2-from",
        default=str(ROOT / "models" / "Qwen4-35B-A3B-baseline.basalt"),
        help="Reference .basalt pack providing meta['dflash2'] and dflash2/data",
    )
    ap.add_argument("--out", default="", help="Output .basalt path")
    ap.add_argument("--verify", default="", help="Verify an existing .basalt pack instead of converting")
    ap.add_argument("--name", default="Swift-Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 Engram", help="Display model name")
    ap.add_argument("--workers", type=int, default=8, help="Worker threads for verification")
    ap.add_argument("--force", action="store_true", help="Overwrite --out if it exists")
    ap.add_argument("--dry-run", action="store_true", help="Plan sections without writing --out")
    args = ap.parse_args()

    if args.verify:
        return run_verify(args)
    if not args.out:
        ap.error("--out is required unless --verify is passed")
    return run_convert(args)


if __name__ == "__main__":
    sys.exit(main())
