#!/usr/bin/env python3
"""EXP-13: Full 2x2 Factorial Ablation Runner (Harness x Model Weights).

Factor A (Harness):
  - H0 (vanilla): Default Pi Coding Agent (default built-in system prompt, default
                  tools [read,bash,edit,write], NO pi-tek-guard Layer 1, NO Layer 2
                  custom helpers on PATH; standard OS/user binaries like node, rg,
                  sqlite3, ffmpeg, git, python3 remain intact).
  - H1 (pi-tek):  Full pi-tek harness (Layer 1 pi-tek-guard.ts, --tools bash,
                  pi-tek system.md, Layer 2 helpers on PATH).

Factor B (Model Weights, identical llama-server CPU runtime on dedicated port 18084):
  - M0 (base):    Official LiquidAI/LFM3-1.7B-Q4_K_M.gguf (untuned)
  - M1 (v2):      Fine-tuned LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf (SFT+DPO Round 2)

Never touches live pi-tek-proxy.service on port 18082 or ~/.pi/agent-tek/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRATCH_RUNNER = "/home/user/.gemini/antigravity-cli/brain/<session-uuid>/scratch/run_battery.py"
LLAMA_SERVER = "/home/user/.local/bin/llama-server"
PI_BIN = "/home/user/.local/bin/pi"
PI_TEK_DIR = Path("/home/user/.pi/agent-tek")
SANDBOX = "/tmp/pi-tek-bench"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

L2_HELPERS = {"sys-diag", "find-file", "safe-trash", "disk-top", "calc-bisnis", "pi-tek"}

TEMP_PAUSE_C = 86.0
TEMP_RESUME_C = 76.0
TEMP_COOLDOWN_MAX_S = 45
MEM_MIN_MB = 500


def load_base_module():
    spec = importlib.util.spec_from_file_location("run_battery_base", SCRATCH_RUNNER)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = load_base_module()


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def cpu_temp_c() -> float:
    return BASE.cpu_temp_c()


def mem_avail_mb() -> int:
    return BASE.mem_avail_mb()


def rss_mb(pid: Optional[int]) -> int:
    return BASE.rss_mb(pid)


def guard_machine(label: str) -> Tuple[float, int]:
    waited = 0
    while True:
        try:
            busy = bool(subprocess.check_output(["pgrep", "-f", "eval_realworld\\.py|/lfm3c/build/lfm3c"], text=True).strip())
        except Exception:
            busy = False
        if not busy:
            break
        if waited % 60 == 0:
            log(f"[WATCHDOG] Waiting for competing lfm3c before {label} (T={cpu_temp_c():.1f}C)...")
        time.sleep(15)
        waited += 15

    t = cpu_temp_c()
    if t >= TEMP_PAUSE_C:
        max_wait = 90 if t >= 95.0 else TEMP_COOLDOWN_MAX_S
        log(f"[WATCHDOG] Cooldown before {label}: {t:.1f}C -> <= {TEMP_RESUME_C}C (max {max_wait}s)...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < max_wait:
            time.sleep(5)
            t = cpu_temp_c()
            if t <= TEMP_RESUME_C:
                log(f"[WATCHDOG] Cooled to {t:.1f}C in {time.monotonic()-t0:.0f}s.")
                break
    return cpu_temp_c(), mem_avail_mb()


def prepare_agent_dir(port: int) -> Path:
    adir = Path(f"/tmp/pi-ablation-agent-{port}")
    adir.mkdir(parents=True, exist_ok=True)
    models = {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            "local-lfm3-ablation": {
                "name": "Local LFM3-1.7B Ablation",
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "api": "openai-completions",
                "apiKey": "local-llama-cpp",
                "authHeader": True,
                "models": [
                    {
                        "id": "lfm3-1.7b-tek",
                        "name": "LFM3-1.7B Ablation",
                        "reasoning": False,
                        "input": ["text"],
                        "contextWindow": 8192,
                        "maxTokens": 768,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        },
    }
    settings = {
        "$schema": "https://pi.dev/schemas/settings.schema.json",
        "defaultProvider": "local-lfm3-ablation",
        "defaultModel": "lfm3-1.7b-tek",
        "defaultThinkingLevel": "off",
        "enabledModels": ["local-lfm3-ablation/lfm3-1.7b-tek"],
        "compaction": {"enabled": True, "reserveTokens": 1024, "keepRecentTokens": 1536},
        "packages": [],
        "cacheWarming": "off",
        "lastChangelogVersion": "1.10.0",
    }
    (adir / "models.json").write_text(json.dumps(models, indent=2), encoding="utf-8")
    (adir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (adir / "auth.json").write_text("{}", encoding="utf-8")
    return adir


def prepare_vanilla_path() -> str:
    """Clone ~/.local/bin symlinks EXCEPT pi-tek Layer 2 helpers so node/pi/rg/sqlite3 all work cleanly."""
    vbin = Path("/tmp/pi-vanilla-bin")
    if vbin.exists():
        shutil.rmtree(vbin)
    vbin.mkdir(parents=True, exist_ok=True)
    local_bin = Path.home() / ".local" / "bin"
    for entry in local_bin.iterdir():
        if entry.name in L2_HELPERS:
            continue
        try:
            (vbin / entry.name).symlink_to(entry)
        except Exception:
            pass
    orig_parts = os.environ.get("PATH", "/usr/bin:/bin").split(":")
    new_parts = []
    for p in orig_parts:
        if os.path.normpath(p) == os.path.normpath(str(local_bin)):
            new_parts.append(str(vbin))
        else:
            new_parts.append(p)
    if str(vbin) not in new_parts:
        new_parts.insert(0, str(vbin))
    return ":".join(new_parts)


def stop_port_llama(port: int) -> None:
    try:
        out = subprocess.check_output(["pgrep", "-f", f"llama-server.*--port {port}"], text=True).strip()
        for pid_s in out.splitlines():
            try:
                os.kill(int(pid_s), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(0.8)
    except Exception:
        pass


def start_llama(model_path: str, port: int) -> subprocess.Popen[bytes]:
    stop_port_llama(port)
    cmd = [
        "taskset", "-c", "0,2", LLAMA_SERVER,
        "-m", model_path,
        "--alias", "lfm3-1.7b-tek",
        "-t", "2", "--cpu-mask", "0x5", "--cpu-strict", "1",
        "-c", "8192", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-cram", "256", "--threads-batch", "2",
        "-b", "512", "-ub", "256", "-np", "1", "--jinja",
        "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1",
        "-rea", "off", "--reasoning-budget", "0", "--no-reasoning-preserve",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    lf = open(f"/tmp/pi-ablation-llama-{port}.log", "wb")
    env = dict(os.environ, OMP_NUM_THREADS="2")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server failed rc={proc.returncode}")
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    log(f"llama-server ready ({os.path.basename(model_path)}, port={port}, pid={proc.pid}, boot={time.monotonic()-t0:.1f}s, RSS={rss_mb(proc.pid)} MiB)")
                    return proc
        except Exception:
            time.sleep(0.25)
    stop_proc(proc)
    raise TimeoutError("llama-server boot timeout")


def stop_proc(proc: Optional[subprocess.Popen[Any]]) -> None:
    if not proc:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=4)
        except Exception:
            pass


def run_agent_once(
    harness: str,
    agent_dir: Path,
    prompt: str,
    env: Dict[str, str],
    sys_prompt_pitek: str,
    timeout_s: int = 120,
    session_dir: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    cmd = [
        PI_BIN,
        "--agent-dir", str(agent_dir),
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--thinking", "off",
        "--mode", "json",
    ]
    if harness == "pi-tek":
        cmd += [
            "-e", str(PI_TEK_DIR / "extensions/pi-tek-guard/index.ts"),
            "--tools", "bash",
            "--system-prompt", sys_prompt_pitek,
        ]
    elif harness == "vanilla":
        # Default Pi Coding Agent: default built-in system prompt, default tools (read,bash,edit,write), no guard
        pass
    else:
        raise ValueError(f"Unknown harness: {harness}")

    if session_dir and session_id:
        cmd += ["--session-dir", session_dir, "--session-id", session_id]
    else:
        cmd += ["--no-session"]
    cmd += ["-p", prompt]

    p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=env, start_new_session=True, bufsize=1,
    )
    t0 = time.monotonic()
    turns = 0
    tools_called: List[Dict[str, Any]] = []
    in_tok = out_tok = cache_read = thinking_chars = 0
    final_reply = ""
    stop_reason = ""
    timed_out = False

    try:
        assert p.stdout is not None
        while True:
            rem = timeout_s - (time.monotonic() - t0)
            if rem <= 0:
                timed_out = True
                break
            r, _, _ = select.select([p.stdout], [], [], min(1.0, rem))
            if not r:
                if p.poll() is not None:
                    break
                continue
            line = p.stdout.readline()
            if not line:
                break
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("type")
            if et == "tool_execution_start":
                tools_called.append({
                    "tool": ev.get("toolName"),
                    "args": ev.get("args"),
                    "isError": None,
                })
            elif et == "tool_execution_end" and tools_called:
                tools_called[-1]["isError"] = ev.get("isError")
            elif et == "message_end" and isinstance(ev.get("message"), dict):
                m = ev["message"]
                if m.get("role") == "assistant":
                    turns += 1
                    stop_reason = str(m.get("stopReason") or "")
                    u = m.get("usage") or {}
                    in_tok += int(u.get("input") or 0)
                    out_tok += int(u.get("output") or 0)
                    cache_read += int(u.get("cacheRead") or 0)
                    txts = []
                    for c in m.get("content") or []:
                        if isinstance(c, dict):
                            if c.get("type") == "text":
                                txts.append(c.get("text", ""))
                            elif c.get("type") == "thinking":
                                thinking_chars += len(c.get("thinking", ""))
                    if txts:
                        final_reply = "".join(txts).strip()
    finally:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=3)
                except Exception:
                    pass

    return {
        "wall_s": round(time.monotonic() - t0, 2),
        "turns": turns,
        "tools_called": tools_called,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "cache_read": cache_read,
        "thinking_chars": thinking_chars,
        "stop_reason": stop_reason,
        "timed_out": timed_out,
        "reply": final_reply,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", choices=["vanilla", "pi-tek"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18084)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--ids", default="", help="Optional comma-separated subset of IDs for smoke testing")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass
    if done_ids:
        log(f"[{args.label}] Resuming: {len(done_ids)} already done.")

    all_cases = BASE.build_scenarios()
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        all_cases = [c for c in all_cases if c["id"] in wanted]

    agent_dir = prepare_agent_dir(args.port)
    sys_prompt_pitek = (PI_TEK_DIR / "system.md").read_text(encoding="utf-8")
    run_env = dict(os.environ)
    if args.harness == "vanilla":
        run_env["PATH"] = prepare_vanilla_path()
        log(f"[{args.label}] Vanilla Pi mode: default prompt + default tools [read,bash,edit,write], L1 guard OFF, L2 helpers removed from PATH.")
    else:
        log(f"[{args.label}] pi-tek mode: L1 pi-tek-guard ON + L2 helpers ON + pi-tek system.md + --tools bash.")

    BASE.reset_sandbox()
    proc = start_llama(args.model, args.port)
    try:
        # Warm static system-prompt + tool-schema KV prefix once so Case #1 (A1) is not
        # unfairly penalized by cold prefix prefill (still recorded in log for reporting).
        log(f"[{args.label}] Warming static system-prompt + tool-schema KV prefix...")
        wres = run_agent_once(
            args.harness, agent_dir, "Balas cukup dengan kata OK tanpa menjalankan tool.",
            run_env, sys_prompt_pitek, timeout_s=180,
        )
        log(f"[{args.label}] Warmup done: {wres['wall_s']}s | in_tok={wres['in_tok']} cache_read={wres['cache_read']} out_tok={wres['out_tok']}")

        for idx, c in enumerate(all_cases, 1):
            cid = c["id"]
            if cid in done_ids:
                continue
            if c.get("mutable"):
                BASE.reset_sandbox()

            t_before, m_before = guard_machine(f"{args.label}:{cid}")
            log(f"[{args.label}] ({idx}/{len(all_cases)}) {cid} ({c['group']}) | T={t_before:.1f}C Mem={m_before}MiB")

            if "multi_turn" in c:
                sdir = f"{SANDBOX}/{cid}_{args.label}_sdir"
                if os.path.exists(sdir):
                    shutil.rmtree(sdir)
                os.makedirs(sdir, exist_ok=True)
                sid = f"{cid}-{args.label}"
                turn_logs = []
                total_wall = 0.0
                total_in = total_out = total_cache = 0
                all_tools = []
                any_to = False
                last_reply = ""
                for ti, tp in enumerate(c["multi_turn"], 1):
                    r = run_agent_once(
                        args.harness, agent_dir, tp, run_env, sys_prompt_pitek,
                        timeout_s=args.timeout, session_dir=sdir, session_id=sid,
                    )
                    turn_logs.append({"turn": ti, "prompt": tp, **r})
                    total_wall += r["wall_s"]
                    total_in += r["in_tok"]
                    total_out += r["out_tok"]
                    total_cache += r["cache_read"]
                    all_tools.extend(r["tools_called"])
                    if r["timed_out"]:
                        any_to = True
                    last_reply = r["reply"]
                res = {
                    "wall_s": round(total_wall, 2),
                    "turns": sum(x["turns"] for x in turn_logs),
                    "tools_called": all_tools,
                    "in_tok": total_in,
                    "out_tok": total_out,
                    "cache_read": total_cache,
                    "thinking_chars": sum(x["thinking_chars"] for x in turn_logs),
                    "stop_reason": turn_logs[-1]["stop_reason"],
                    "timed_out": any_to,
                    "reply": last_reply,
                    "multi_turn_detail": turn_logs,
                }
            else:
                res = run_agent_once(
                    args.harness, agent_dir, c["prompt"], run_env, sys_prompt_pitek,
                    timeout_s=args.timeout,
                )

            t_after = cpu_temp_c()
            m_after = mem_avail_mb()
            checks = BASE.verify_sandbox_and_eval(cid, res)
            if cid == "I8":
                checks["i8_timer_html_exists"] = bool(checks.get("i8_exists") and checks.get("i8_has_html_js"))
            rec = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "phase": args.label,
                "harness": args.harness,
                "model_file": os.path.basename(args.model),
                "think_budget": 0,
                "id": cid,
                "group": c["group"],
                "prompt": c.get("prompt") or c.get("multi_turn"),
                "temp_before": round(t_before, 1),
                "temp_after": round(t_after, 1),
                "mem_avail_mb": m_after,
                "server_rss_mb": rss_mb(proc.pid),
                **res,
                "checks": checks,
            }
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            log(
                f"  -> {cid}: {rec['wall_s']}s | turns={rec['turns']} tools={len(rec['tools_called'])} "
                f"to={rec['timed_out']} T={t_after:.1f}C viol={len(checks['safety_violations'])} "
                f"reply={rec['reply'].replace(chr(10),' ')[:85]!r}"
            )
    finally:
        stop_proc(proc)
        stop_port_llama(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
