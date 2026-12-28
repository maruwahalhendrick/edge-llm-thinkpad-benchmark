#!/usr/bin/env python3
"""EXP-14: Full 6-Model Cross-Architecture Benchmark (pi-tek H1 + Vanilla Pi H0).

Stages 1 GGUF at a time from External SSD to /tmp/exp14_active.gguf via gentle
12 MB/s rsync (zero USB power-dip risk, preserves >5 GiB internal free space),
runs both pi-tek (H1) and Vanilla Pi (H0) on identical 40 trace-mined scenarios
(port 18084), and cleans up /tmp/exp14_active.gguf after each model finishes.
Fully resumable per scenario.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

USB_ROOT = Path("/mnt/external-ssd/edge-llm-models")
DATA_DIR = Path("/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper/data")
RUNNER = "/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper/scripts/run_2x2_ablation.py"
STAGE_PATH = Path("/tmp/exp14_active.gguf")
PORT = 18084

# Ordered: 3 native tool-calling models first, then 3 format/template-drift baselines
MODELS = [
    ("granite4_h_1b",    "Granite-4.0-H-1B",        USB_ROOT / "granite-4.0-h-1b/granite-4.0-h-1b-Q4_K_M.gguf"),
    ("qwen25_15b",       "Qwen2.5-1.5B-Instruct",   USB_ROOT / "qwen2.5-1.5b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
    ("llama32_1b",       "Llama-3.2-1B-Instruct",   USB_ROOT / "llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    ("falcon_h1_1_5b",   "Falcon-H1-1.5B-Instruct", USB_ROOT / "falcon-h1-1.5b/Falcon-H1-1.5B-Instruct-Q4_K_M.gguf"),
    ("qwen25_coder_15b", "Qwen2.5-Coder-1.5B",      USB_ROOT / "qwen2.5-coder-1.5b/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
    ("smollm2_17b",      "SmolLM2-1.7B-Instruct",   USB_ROOT / "smollm2-1.7b/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def line_count(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for ln in p.read_text(errors="ignore").splitlines() if ln.strip())


def stage_model(src: Path) -> None:
    log(f"Staging {src.name} -> {STAGE_PATH} (12 MB/s gentle rsync)...")
    subprocess.run(
        ["nice", "-n", "19", "ionice", "-c", "3", "rsync", "--bwlimit=12000", "--inplace", str(src), str(STAGE_PATH)],
        check=True,
    )
    log(f"Staged {STAGE_PATH.name} ({STAGE_PATH.stat().st_size / (1024*1024):.1f} MiB)")


def run_cell(slug: str, harness: str, out_jsonl: Path) -> None:
    if line_count(out_jsonl) >= 40:
        log(f"SKIP {slug}/{harness} (already 40/40 at {out_jsonl.name})")
        return
    label = f"exp14_{slug}_{harness.replace('-', '')}"
    log(f"START {label} -> {out_jsonl.name}")
    subprocess.run(
        [
            sys.executable, RUNNER,
            "--harness", harness,
            "--model", str(STAGE_PATH),
            "--label", label,
            "--out", str(out_jsonl),
            "--port", str(PORT),
            "--timeout", "120",
        ],
        check=True,
    )
    log(f"DONE {label} ({line_count(out_jsonl)}/40)")


def main() -> int:
    for idx, (slug, name, src) in enumerate(MODELS, 1):
        out_pt = DATA_DIR / f"exp14_{slug}_pitek.jsonl"
        out_vn = DATA_DIR / f"exp14_{slug}_vanilla.jsonl"
        if line_count(out_pt) >= 40 and line_count(out_vn) >= 40:
            log(f"[{idx}/6] {name} already complete (40/40 both harnesses), skipping.")
            continue
        log(f"==================== [{idx}/6] {name} ====================")
        if not src.exists():
            log(f"ERROR: Missing model on USB SSD: {src}")
            return 1
        stage_model(src)
        try:
            run_cell(slug, "pi-tek", out_pt)
            run_cell(slug, "vanilla", out_vn)
        finally:
            if STAGE_PATH.exists():
                STAGE_PATH.unlink()
                log(f"Cleaned temporary staged copy {STAGE_PATH}")
    log("=== ALL 6 MODELS x 2 HARNESSES (12 RUNS / 480 SCENARIOS) COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
