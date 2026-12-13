#!/usr/bin/env python3
"""
scripts/bench_64k_suite.py — Watchdog-guarded 16K/32K/64K benchmark, sweep,
3-depth 64K NIAH recall, and 20-prompt IFEval parity runner for Qwen4 AD107 Forge.

Starts and probes basalt.exe serve within the same process (Windows sandbox safe),
attaches scripts/telemetry_watchdog.py hard ceilings, parses server telemetry, and
persists full raw JSON + log artifacts under eval_results/ada6_64k/.

Python 3.10+ standard library only (invokes .venv-eval for stock lm-eval IFEval scoring).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from telemetry_watchdog import TelemetryWatchdog, kill_process_tree, read_free_ram_gib, read_gpu_sample  # noqa: E402

VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
EVAL_PYTHON = ROOT / ".venv-eval" / "Scripts" / "python.exe"
DEFAULT_MODEL = ROOT / "models" / "Qwen4-35B-A3B-baseline.basalt"
DEFAULT_PROF = ROOT / "models" / "Qwen4-35B-A3B-baseline.prof"
DEFAULT_BIN = ROOT / "Basalt-Ada" / "build-ada6-64k" / "basalt.exe"


def cuda_env() -> dict[str, str]:
    env = os.environ.copy()
    cuda_paths: list[str] = []
    for base in sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*"), reverse=True):
        for sub in ("bin\\x64", "bin"):
            p = os.path.join(base, sub)
            if os.path.isdir(p):
                cuda_paths.append(p)
    if cuda_paths:
        env["PATH"] = ";".join(cuda_paths) + ";" + env.get("PATH", "")
    return env


def build_real_corpus_sections() -> list[tuple[str, str]]:
    """Collect unique, non-repetitive real C++/CUDA source and docs from Basalt-Ada."""
    base = ROOT / "Basalt-Ada"
    exts = {".cpp", ".hpp", ".cu", ".cuh", ".md", ".py"}
    files: list[Path] = []
    for sub in ("docs", "include", "src"):
        d = base / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in exts and "build" not in p.parts:
                try:
                    sz = p.stat().st_size
                    if 800 <= sz <= 65000:
                        files.append(p)
                except OSError:
                    pass
    sections: list[tuple[str, str]] = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
            if len(text) >= 500:
                rel = p.relative_to(base).as_posix()
                sections.append((rel, f"\n--- FILE: {rel} ---\n{text}\n"))
        except OSError:
            pass
    return sections


def assemble_real_context(target_chars: int, offset_idx: int = 0) -> tuple[str, list[str]]:
    """Assemble unique real files totaling ~target_chars without repeating any file."""
    sections = build_real_corpus_sections()
    if not sections:
        raise RuntimeError("No corpus files found under Basalt-Ada/")
    chunks: list[str] = []
    names: list[str] = []
    total = 0
    for i in range(offset_idx, len(sections)):
        rel, body = sections[i]
        if total + len(body) > target_chars:
            rem = target_chars - total
            if rem > 400:
                chunks.append(body[:rem])
                names.append(rel)
                total += rem
            break
        chunks.append(body)
        names.append(rel)
        total += len(body)
    return "".join(chunks), names


def http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 600.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"error": raw}


def parse_server_telemetry(log_text: str) -> dict:
    """Extract startup placement and per-request [server] telemetry lines."""
    info: dict = {}
    # Expert slots & RAM/SSD placement
    m = re.search(r"resident RAM mode:\s*([\d.]+)\s*GiB of experts in RAM\s*\(([^)]+)\),\s*(\d+)\s*in the GPU cache", log_text)
    if m:
        info["ram_experts_gib"] = float(m.group(1))
        info["ram_pin_mode"] = m.group(2)
        info["vram_expert_slots"] = int(m.group(3))
    m2 = re.search(r"([\d.]+)\s*GiB experts on SSD", log_text)
    if m2:
        info["ssd_experts_gib"] = float(m2.group(1))
    m3 = re.search(r"expert cache:\s*(\d+)\s*/\s*(\d+)\s*slots", log_text)
    if m3 and "vram_expert_slots" not in info:
        info["vram_expert_slots"] = int(m3.group(1))
    # Parse all done lines
    done_lines = []
    for line in log_text.splitlines():
        if "[server]" in line and "done" in line and "tg=" in line:
            rec: dict = {"raw": line.strip()}
            for key, pat in (
                ("pp_tokens", r"pp=(\d+)"),
                ("pp_s", r"pp=\d+(?:/\d+c)?\s+([\d.]+)s"),
                ("pp_tps", r"pp=\d+(?:/\d+c)?\s+[\d.]+s\s+([\d.]+)t/s"),
                ("tg_tokens", r"tg=(\d+)"),
                ("tg_tps", r"tg=\d+\s+([\d.]+)t/s"),
                ("acc_pct", r"acc=([\d.]+)%"),
                ("dl", r"dl=([\d.]+)"),
                ("hit_pct", r"hit=([\d.]+)%"),
                ("ram_pct", r"ram=([\d.]+)%"),
                ("pcie_pct", r"pcie=([\d.]+)%"),
                ("ssd_pct", r"ssd=([\d.]+)%"),
            ):
                mm = re.search(pat, line)
                if mm:
                    rec[key] = float(mm.group(1)) if ("." in mm.group(1) or key.endswith(("tps", "pct", "dl"))) else int(mm.group(1))
            done_lines.append(rec)
    info["requests"] = done_lines
    return info


def check_text_sanity(text: str) -> dict:
    """Detect NaN, token-0 '!!!!', or degenerate repetition collapse."""
    issues = []
    if not text or not text.strip():
        issues.append("empty_output")
    if "!!!!!!!!" in text:
        issues.append("token0_bang_collapse")
    if re.search(r"\bNaN\b", text):
        issues.append("nan_string")
    # Check 30-char exact substring repeating >= 5 times consecutively
    if re.search(r"(.{25,80})\1{4,}", text, flags=re.DOTALL):
        issues.append("repetition_loop")
    return {"sane": len(issues) == 0, "issues": issues}


class ManagedBasaltServer:
    def __init__(
        self,
        exe: Path,
        model: Path,
        engine_flags: list[str],
        port: int,
        log_path: Path,
        wd_csv: Path | None = None,
    ) -> None:
        self.exe = exe
        self.model = model
        self.engine_flags = engine_flags
        self.port = port
        self.log_path = log_path
        self.wd_csv = wd_csv
        self.proc: subprocess.Popen | None = None
        self.wd: TelemetryWatchdog | None = None
        self.log_lines: list[str] = []
        self._reader: threading.Thread | None = None
        self.base_url = f"http://127.0.0.1:{port}"
        self.model_id: str = ""

    def start(self, timeout_s: float = 150.0) -> dict:
        py_exe = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        cmd = [
            str(self.exe),
            "serve",
            str(self.model),
            "--python",
            py_exe,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ] + self.engine_flags
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            env=cuda_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def pump() -> None:
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                self.log_lines.append(line)
                self._log_file.write(line)
                self._log_file.flush()

        self._reader = threading.Thread(target=pump, daemon=True)
        self._reader.start()
        self.wd = TelemetryWatchdog(proc=self.proc, interval_s=2.0, csv_path=self.wd_csv).start()

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"basalt exited early (rc={self.proc.returncode}):\n" + "".join(self.log_lines[-40:]))
            if self.wd.summary.tripped:
                raise RuntimeError(f"Watchdog tripped during load: {self.wd.summary.trip_reason}")
            try:
                code, health = http_json(f"{self.base_url}/health", timeout=2.0)
                if code == 200 and health.get("loaded") is True:
                    _, models = http_json(f"{self.base_url}/v1/models", timeout=5.0)
                    self.model_id = models["data"][0]["id"]
                    return {"load_s": round(time.monotonic() - t0, 2), "health": health, "model_id": self.model_id}
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("Timed out waiting for basalt server health")

    def trim(self) -> tuple[int, dict]:
        return http_json(f"{self.base_url}/v1/trim", method="POST", payload={}, timeout=30.0)

    def chat(self, user_prompt: str, max_tokens: int = 320, temperature: float = 0.0) -> dict:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "seed": 42,
            "max_tokens": max_tokens,
            "enable_thinking": False,
            "stream": False,
        }
        t0 = time.monotonic()
        code, body = http_json(f"{self.base_url}/v1/chat/completions", method="POST", payload=payload, timeout=900.0)
        wall_s = round(time.monotonic() - t0, 2)
        if code != 200:
            return {"ok": False, "http_status": code, "wall_s": wall_s, "error": body}
        choice = body["choices"][0]
        content = choice["message"].get("content", "")
        usage = body.get("usage", {})
        return {
            "ok": True,
            "http_status": code,
            "wall_s": wall_s,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "content": content,
            "sanity": check_text_sanity(content),
        }

    def stop(self) -> dict:
        summary = self.wd.stop().to_dict() if self.wd else {}
        if self.proc is not None and self.proc.poll() is None:
            kill_process_tree(self.proc.pid)
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
        if self._reader is not None:
            self._reader.join(timeout=3.0)
        if hasattr(self, "_log_file") and self._log_file:
            self._log_file.close()
        return summary

    def log_text(self) -> str:
        return "".join(self.log_lines)


def load_flags(args: argparse.Namespace) -> list[str]:
    if getattr(args, "flags_file", None):
        return json.loads(Path(args.flags_file).read_text(encoding="utf-8"))
    return json.loads(args.flags_json)


def run_ctx_sweep(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = load_flags(args)
    srv = ManagedBasaltServer(
        exe=Path(args.exe),
        model=Path(args.model),
        engine_flags=flags,
        port=args.port,
        log_path=out_dir / f"{args.name}_server.log",
        wd_csv=out_dir / f"{args.name}_telemetry.csv",
    )
    report: dict = {
        "name": args.name,
        "exe": str(args.exe),
        "flags": flags,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "runs": [],
    }
    try:
        startup = srv.start(timeout_s=180.0)
        report["startup"] = startup
        print(f"[{args.name}] Loaded in {startup['load_s']}s | max_context={startup['health'].get('max_context')}", flush=True)

        # Target token lengths -> char estimates (~3.45 chars/token for C++/CUDA + markdown)
        char_map = {16384: 48000, 32768: 98000, 65536: 196000, 81920: 252000}
        ctx_targets = [int(x) for x in args.contexts.split(",") if x.strip()]

        for idx, ctx in enumerate(ctx_targets):
            tchars = char_map.get(ctx, int(ctx * 3.0))
            corpus, files = assemble_real_context(tchars, offset_idx=idx * 7)

            # 1) Conversational / architectural prose analysis (256-320 tokens)
            conv_prompt = (
                f"You are reviewing {len(files)} source files from an inference engine.\n"
                f"Context excerpts:\n{corpus}\n\n"
                "Task: Without repeating code verbatim, provide a concise technical summary covering:\n"
                "1) Five distinct subsystems represented in the files above and what each file owns.\n"
                "2) Key memory, synchronization, or CUDA execution invariants visible across these excerpts.\n"
                "3) Concrete engineering risks when scaling context to 65,536 tokens on a 6 GB GPU.\n"
                "Write about 250-300 words in clear prose."
            )
            prev_n = len(parse_server_telemetry(srv.log_text())["requests"])
            r_conv = srv.chat(conv_prompt, max_tokens=320, temperature=0.0)
            time.sleep(0.5)
            tel_all = parse_server_telemetry(srv.log_text())["requests"]
            r_conv["server_tel"] = tel_all[prev_n] if len(tel_all) > prev_n else {}
            trim_code, trim_body = srv.trim()
            r_conv["post_trim"] = {"status": trim_code, "body": trim_body}
            print(
                f"  [{args.name}] ctx={ctx} CONV | pp={r_conv.get('prompt_tokens')} tg={r_conv.get('completion_tokens')} "
                f"wall={r_conv['wall_s']}s | tel={r_conv['server_tel'].get('tg_tps')} t/s "
                f"(pp={r_conv['server_tel'].get('pp_tps')} t/s, dl={r_conv['server_tel'].get('dl')}, "
                f"hit={r_conv['server_tel'].get('hit_pct')}%, ssd={r_conv['server_tel'].get('ssd_pct')}%) | "
                f"trim={trim_code} | sane={r_conv.get('sanity', {}).get('sane')}",
                flush=True,
            )

            # 2) Structured coding task (320-384 tokens) using a fresh slice
            corpus2, files2 = assemble_real_context(tchars, offset_idx=idx * 7 + 3)
            struct_prompt = (
                f"Reference files ({len(files2)} files):\n{corpus2}\n\n"
                "Task: Write a standalone, clean, modern C++20 header-only class `RingWindowTracker` "
                "inspired by the patterns in the files above that tracks a sliding window of decode step "
                "latencies, VRAM hit ratios, and free-RAM samples, with `record(...)`, `mean_hit_ratio()`, "
                "`p95_ms()`, and `should_throttle(double min_ram_gib)` methods. Output only well-commented C++20 code."
            )
            prev_n = len(parse_server_telemetry(srv.log_text())["requests"])
            r_struct = srv.chat(struct_prompt, max_tokens=384, temperature=0.0)
            time.sleep(0.5)
            tel_all = parse_server_telemetry(srv.log_text())["requests"]
            r_struct["server_tel"] = tel_all[prev_n] if len(tel_all) > prev_n else {}
            trim_code2, trim_body2 = srv.trim()
            r_struct["post_trim"] = {"status": trim_code2, "body": trim_body2}
            print(
                f"  [{args.name}] ctx={ctx} STRUCT | pp={r_struct.get('prompt_tokens')} tg={r_struct.get('completion_tokens')} "
                f"wall={r_struct['wall_s']}s | tel={r_struct['server_tel'].get('tg_tps')} t/s "
                f"(pp={r_struct['server_tel'].get('pp_tps')} t/s, dl={r_struct['server_tel'].get('dl')}, "
                f"hit={r_struct['server_tel'].get('hit_pct')}%, ssd={r_struct['server_tel'].get('ssd_pct')}%) | "
                f"trim={trim_code2} | sane={r_struct.get('sanity', {}).get('sane')}",
                flush=True,
            )

            report["runs"].append({
                "target_ctx": ctx,
                "conv": {k: v for k, v in r_conv.items() if k != "content"} | {"preview": (r_conv.get("content") or "")[:300]},
                "struct": {k: v for k, v in r_struct.items() if k != "content"} | {"preview": (r_struct.get("content") or "")[:300]},
            })
            if srv.wd and srv.wd.summary.tripped:
                break
    except Exception as exc:
        report["error"] = str(exc)
        print(f"[{args.name}] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        wd_summary = srv.stop()
        report["watchdog"] = wd_summary
        report["server_parsed"] = parse_server_telemetry(srv.log_text())
        out_json = out_dir / f"{args.name}_result.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[{args.name}] Watchdog: {json.dumps(wd_summary)}", flush=True)
        print(f"[{args.name}] Saved: {out_json}", flush=True)
    return 0 if not report.get("error") and not report["watchdog"].get("tripped") else 1


def run_niah(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = load_flags(args)
    srv = ManagedBasaltServer(
        exe=Path(args.exe),
        model=Path(args.model),
        engine_flags=flags,
        port=args.port,
        log_path=out_dir / f"{args.name}_niah_server.log",
        wd_csv=out_dir / f"{args.name}_niah_telemetry.csv",
    )
    needles = [
        (0.10, "KESTREL-9472-OMEGA", "The emergency telemetry relay passcode for Sector Alpha is KESTREL-9472-OMEGA and its backup port is 48192.", "What is the exact emergency telemetry relay passcode for Sector Alpha and its backup port? Reply in one sentence citing both verbatim."),
        (0.50, "VALKYRIE-3185-DELTA", "The cryo-valve calibration token for Bay Seven is VALKYRIE-3185-DELTA with nominal pressure 614.7 kPa.", "What is the exact cryo-valve calibration token for Bay Seven and its nominal pressure? Reply in one sentence citing both verbatim."),
        (0.90, "QUASAR-7604-SIGMA", "The archive decryption key identifier for Vault Nine is QUASAR-7604-SIGMA stored on rack B-19.", "What is the exact archive decryption key identifier for Vault Nine and its rack location? Reply in one sentence citing both verbatim."),
    ]
    report: dict = {"name": args.name, "flags": flags, "depths": []}
    try:
        startup = srv.start(timeout_s=180.0)
        report["startup"] = startup
        base_corpus, _ = assemble_real_context(args.target_chars, offset_idx=5)

        for depth, code_str, fact_line, question in needles:
            split_at = int(len(base_corpus) * depth)
            # Align to nearest newline so we don't slice mid-token
            nl = base_corpus.find("\n", split_at)
            if nl != -1:
                split_at = nl + 1
            haystack = (
                base_corpus[:split_at]
                + f"\n// [CRITICAL AUDIT NOTE]: {fact_line}\n"
                + base_corpus[split_at:]
            )
            prompt = (
                "Below is a long technical document containing source code excerpts and one audit note.\n"
                f"{haystack}\n\n"
                f"Question: {question}"
            )
            prev_n = len(parse_server_telemetry(srv.log_text())["requests"])
            r = srv.chat(prompt, max_tokens=200, temperature=0.0)
            time.sleep(0.5)
            tel_all = parse_server_telemetry(srv.log_text())["requests"]
            r["server_tel"] = tel_all[prev_n] if len(tel_all) > prev_n else {}
            srv.trim()
            content = r.get("content", "")
            matched = code_str in content
            entry = {
                "depth_pct": int(depth * 100),
                "needle": code_str,
                "matched": matched,
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "wall_s": r.get("wall_s"),
                "sanity": r.get("sanity"),
                "server_tel": r["server_tel"],
                "raw_output": content,
            }
            report["depths"].append(entry)
            print(
                f"  [NIAH {int(depth*100)}%] matched={matched} | pp={r.get('prompt_tokens')} "
                f"wall={r.get('wall_s')}s | pp_tps={r['server_tel'].get('pp_tps')} | "
                f"tg_tps={r['server_tel'].get('tg_tps')} | out={content.strip()[:140]!r}",
                flush=True,
            )
    except Exception as exc:
        report["error"] = str(exc)
        print(f"[NIAH] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        report["watchdog"] = srv.stop()
        report["server_parsed"] = parse_server_telemetry(srv.log_text())
        report["passed_count"] = sum(1 for d in report["depths"] if d["matched"] and d["sanity"]["sane"])
        out_json = out_dir / f"{args.name}_niah.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[NIAH] Score: {report['passed_count']}/3 | Watchdog: {json.dumps(report['watchdog'])}", flush=True)
    return 0 if report["passed_count"] == 3 and not report["watchdog"].get("tripped") else 1


def run_ifeval_20(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = load_flags(args)
    srv = ManagedBasaltServer(
        exe=Path(args.exe),
        model=Path(args.model),
        engine_flags=flags,
        port=args.port,
        log_path=out_dir / f"{args.name}_ifeval20_server.log",
        wd_csv=out_dir / f"{args.name}_ifeval20_telemetry.csv",
    )
    report: dict = {"name": args.name, "flags": flags, "limit": args.limit}
    try:
        startup = srv.start(timeout_s=180.0)
        report["startup"] = startup
        scores_dir = out_dir / f"{args.name}_ifeval20_scores"
        scores_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "model": "local-chat-completions",
            "model_args": {
                "model": srv.model_id,
                "base_url": f"{srv.base_url}/v1/chat/completions",
                "num_concurrent": 1,
                "seed": 42,
                "max_length": int(startup["health"].get("max_context", 65536)),
                "max_retries": 1,
                "timeout": 300,
            },
            "tasks": ["ifeval"],
            "apply_chat_template": True,
            "num_fewshot": 0,
            "batch_size": 1,
            "limit": args.limit,
            "seed": [42, 42, 42, 42],
            "gen_kwargs": {"temperature": 0.0, "max_tokens": 2048, "enable_thinking": False},
            "log_samples": True,
            "output_path": str(scores_dir),
        }
        cfg_path = out_dir / f"{args.name}_ifeval20_cfg.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        # Run stock lm-eval worker via .venv-eval using offline HF cache (sandbox safe)
        helper_code = f"""
import json, sys
from pathlib import Path
from unittest.mock import patch
import datasets
from lm_eval.__main__ import cli_evaluate
from lm_eval import tasks

class IFEvalOnly(tasks.TaskManager):
    def __init__(self, *, metadata=None, include_path=None):
        super().__init__(include_defaults=False, include_path=Path(tasks.__file__).parent / "ifeval", metadata=metadata)

orig_load = datasets.load_dataset
def pinned_load(path, *a, **kw):
    return orig_load(path, *a, **{{**kw, "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84"}})

sys.argv = ["lm-eval", "run", "--config", {str(cfg_path)!r}]
with patch.object(tasks, "TaskManager", IFEvalOnly), patch.object(datasets, "load_dataset", pinned_load):
    cli_evaluate()
"""
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        t0 = time.monotonic()
        res = subprocess.run(
            [str(EVAL_PYTHON), "-u", "-X", "utf8", "-c", helper_code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        report["wall_s"] = round(time.monotonic() - t0, 2)
        report["lm_eval_rc"] = res.returncode
        (out_dir / f"{args.name}_ifeval20_harness.log").write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8")
        if res.returncode != 0:
            raise RuntimeError(f"lm-eval failed (rc={res.returncode}): {res.stderr[-800:]}")

        res_files = list(scores_dir.rglob("*results*.json"))
        samp_files = list(scores_dir.rglob("*samples_ifeval*.jsonl"))
        scores = json.loads(res_files[0].read_text(encoding="utf-8"))["results"]["ifeval"]
        report["metrics"] = {
            k: round(float(scores[f"{k},none"]), 4)
            for k in ("prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc")
        }
        # Compare against the exact same 20 prompts in the verified 541-prompt baseline
        base_samples_glob = list((ROOT / "eval_results" / "ifeval" / "20261210T045753.892080Z" / "scores").rglob("*samples_ifeval*.jsonl"))
        if base_samples_glob and samp_files:
            new_samps = [json.loads(l) for l in samp_files[0].read_text(encoding="utf-8").splitlines() if l.strip()]
            new_keys = {s["doc"]["key"] for s in new_samps}
            base_samps = [
                json.loads(l)
                for l in base_samples_glob[0].read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            matched_base = [s for s in base_samps if s["doc"]["key"] in new_keys]
            if matched_base:
                bp_strict = sum(1 for s in matched_base if s["prompt_level_strict_acc"]) / len(matched_base)
                bi_strict_all = [x for s in matched_base for x in s["inst_level_strict_acc"]]
                bi_strict = sum(1 for x in bi_strict_all if x) / len(bi_strict_all)
                report["baseline_same_20"] = {
                    "count": len(matched_base),
                    "prompt_level_strict_acc": round(bp_strict, 4),
                    "inst_level_strict_acc": round(bi_strict, 4),
                }
        print(f"[IFEVAL-{args.limit}] Metrics: {json.dumps(report['metrics'])}", flush=True)
        if "baseline_same_20" in report:
            print(f"[IFEVAL-{args.limit}] Baseline same {args.limit}: {json.dumps(report['baseline_same_20'])}", flush=True)
    except Exception as exc:
        report["error"] = str(exc)
        print(f"[IFEVAL] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        report["watchdog"] = srv.stop()
        report["server_parsed"] = parse_server_telemetry(srv.log_text())
        out_json = out_dir / f"{args.name}_ifeval20.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[IFEVAL] Watchdog: {json.dumps(report['watchdog'])}", flush=True)
    return 0 if not report.get("error") and not report["watchdog"].get("tripped") else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="64K Safe-Max Benchmark & Verification Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("sweep-ctx", "niah", "ifeval-20"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True)
        p.add_argument("--exe", default=str(DEFAULT_BIN))
        p.add_argument("--model", default=str(DEFAULT_MODEL))
        p.add_argument("--flags-json", default="")
        p.add_argument("--flags-file", default="")
        p.add_argument("--port", type=int, default=8089)
        p.add_argument("--out-dir", default=str(ROOT / "eval_results" / "ada6_64k"))
        if name == "sweep-ctx":
            p.add_argument("--contexts", default="16384,32768,65536")
        elif name == "niah":
            p.add_argument("--target-chars", type=int, default=198000)
        elif name == "ifeval-20":
            p.add_argument("--limit", type=int, default=20)

    args = ap.parse_args()
    if args.cmd == "sweep-ctx":
        return run_ctx_sweep(args)
    if args.cmd == "niah":
        return run_niah(args)
    if args.cmd == "ifeval-20":
        return run_ifeval_20(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
