#!/usr/bin/env python3
"""EXP-14 Pre-Flight Probe: Verify llama-server loading, KV/FA flags, RSS, pp/tg speed,
and native OpenAI tool-calling (--jinja) across all 6 external-SSD baseline models.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

LLAMA_SERVER = "/home/user/.local/bin/llama-server"
USB_ROOT = Path("/mnt/external-ssd/edge-llm-models")
OUT_JSON = Path("/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper/data/exp14_preflight_probe.json")
PORT = 18085
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MODELS = [
    ("granite4_h_1b",   "Granite-4.0-H-1B",          "Hybrid Mamba-2+Attn", USB_ROOT / "granite-4.0-h-1b/granite-4.0-h-1b-Q4_K_M.gguf"),
    ("falcon_h1_1_5b",  "Falcon-H1-1.5B-Instruct",   "Hybrid Mamba-2+Attn", USB_ROOT / "falcon-h1-1.5b/Falcon-H1-1.5B-Instruct-Q4_K_M.gguf"),
    ("qwen25_coder_15b","Qwen2.5-Coder-1.5B",        "Dense Code 1.5B",     USB_ROOT / "qwen2.5-coder-1.5b/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
    ("qwen25_15b",      "Qwen2.5-1.5B-Instruct",     "Dense General 1.5B",  USB_ROOT / "qwen2.5-1.5b/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
    ("smollm2_17b",     "SmolLM2-1.7B-Instruct",     "Dense Matched 1.7B",  USB_ROOT / "smollm2-1.7b/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
    ("llama32_1b",      "Llama-3.2-1B-Instruct",     "Dense Compact 1.2B",  USB_ROOT / "llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
]


def rss_mb(pid: int) -> int:
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) // 1024
    except Exception:
        pass
    return 0


def stop_port(port: int) -> None:
    try:
        out = subprocess.check_output(["pgrep", "-f", f"llama-server.*--port {port}"], text=True).strip()
        for p in out.splitlines():
            try:
                os.kill(int(p), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(0.5)
    except Exception:
        pass


def boot_and_probe(slug: str, name: str, arch: str, model_path: Path) -> Dict[str, Any]:
    stop_port(PORT)
    # Try standard pi-tek flags first; fallback without -ctk/-ctv q8_0 or -fa on if architecture rejects it
    flag_sets = [
        ("standard_q8kv_fa", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]),
        ("fallback_f16kv_fa", ["-fa", "on"]),
        ("fallback_nofa_f16kv", ["-fa", "off"]),
    ]
    rec: Dict[str, Any] = {
        "slug": slug,
        "name": name,
        "arch": arch,
        "file_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        "load_ok": False,
    }
    proc = None
    used_flags = None
    log_path = f"/tmp/exp14-probe-{slug}.log"
    for ftag, extra in flag_sets:
        cmd = [
            "taskset", "-c", "0,2", LLAMA_SERVER,
            "-m", str(model_path),
            "--alias", "probe-model",
            "-t", "2", "--cpu-mask", "0x5", "--cpu-strict", "1",
            "-c", "8192", "-cram", "256", "--threads-batch", "2",
            "-b", "512", "-ub", "256", "-np", "1", "--jinja",
            "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1",
            "--host", "127.0.0.1", "--port", str(PORT),
        ] + extra
        lf = open(log_path, "wb")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=dict(os.environ, OMP_NUM_THREADS="2"), start_new_session=True)
        t0 = time.monotonic()
        ok = False
        while time.monotonic() - t0 < 45:
            if proc.poll() is not None:
                break
            try:
                with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                    if r.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(0.25)
        if ok:
            used_flags = (ftag, extra)
            rec["load_ok"] = True
            rec["flag_profile"] = ftag
            rec["extra_flags"] = extra
            rec["boot_s"] = round(time.monotonic() - t0, 2)
            rec["rss_boot_mb"] = rss_mb(proc.pid)
            break
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            pass
        proc = None

    if not proc:
        rec["error"] = Path(log_path).read_text(errors="ignore")[-400:]
        return rec

    try:
        # Probe 1: OpenAI tool-calling with bash tool
        payload = {
            "model": "probe-model",
            "messages": [
                {"role": "system", "content": "Kamu teknisi PC offline. Gunakan tool bash untuk cek sistem."},
                {"role": "user", "content": "Cek free RAM dengan perintah free -h sekarang."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Execute a bash command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    },
                }
            ],
            "temperature": 0.1,
            "max_tokens": 128,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with OPENER.open(req, timeout=90) as r:
            res = json.loads(r.read().decode())
        wall = round(time.monotonic() - t0, 2)
        ch = res["choices"][0]
        msg = ch["message"]
        tim = res.get("timings") or {}
        tcs = msg.get("tool_calls") or []
        rec["probe_wall_s"] = wall
        rec["finish_reason"] = ch.get("finish_reason")
        rec["tool_calls_parsed"] = len(tcs)
        rec["tool_call_sample"] = tcs[0] if tcs else None
        rec["content_sample"] = (msg.get("content") or "")[:160]
        rec["pp_tps"] = round(float(tim.get("prompt_per_second") or 0), 2)
        rec["tg_tps"] = round(float(tim.get("predicted_per_second") or 0), 2)
        rec["prompt_n"] = tim.get("prompt_n")
        rec["pred_n"] = tim.get("predicted_n")
        rec["rss_peak_mb"] = rss_mb(proc.pid)
    except Exception as e:
        rec["probe_error"] = str(e)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        stop_port(PORT)
    return rec


def main() -> None:
    results = []
    for slug, name, arch, path in MODELS:
        print(f"=== PROBING {name} ({arch}) ===", flush=True)
        r = boot_and_probe(slug, name, arch, path)
        results.append(r)
        print(
            f"  load={r.get('load_ok')} ({r.get('flag_profile')}) | RSS={r.get('rss_peak_mb', r.get('rss_boot_mb'))} MiB | "
            f"pp={r.get('pp_tps')} t/s | tg={r.get('tg_tps')} t/s | finish={r.get('finish_reason')} | "
            f"tc={r.get('tool_calls_parsed')} | content={str(r.get('content_sample',''))[:60]!r}",
            flush=True,
        )
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
