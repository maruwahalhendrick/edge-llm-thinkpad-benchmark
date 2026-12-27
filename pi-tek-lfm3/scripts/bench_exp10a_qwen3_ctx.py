#!/usr/bin/env python3
"""EXP-10A: Cross-Model Context & RSS Scaling + 3-Turn Engine Micro-Benchmark.
Compares Tri-Hybrid LFM3-1.7B-pi-tek-v2-Q4_K_M vs Dense Transformer Qwen3-1.7B-Q4_K_M
under 100% identical thermally-normalized (<=68C) llama-server AVX1 settings.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

LLAMA_SERVER = "/home/user/.local/bin/llama-server"
PORT = 18082
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_PATH = Path("/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper/data/exp10a_cross_model_scaling.json")

MODELS = [
    ("LFM3-1.7B-v2 (Tri-Hybrid)", "/home/user/models/lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf"),
    ("Qwen3-1.7B (Dense Transformer)", "/home/user/models/bench-tmp/Qwen3-1.7B-Q4_K_M.gguf"),
]

SYSTEM_3TURN = (
    "Kamu adalah pi-tek, teknisi PC lokal offline di ThinkPad E430 (Linux Mint). "
    "Jawab singkat, akurat, Bahasa Indonesia santai."
)
FILLER_PARA = (
    "Catatan operasional ThinkPad E430 Linux Mint: sistem memakai prosesor dual-core Sandy Bridge AVX1, "
    "memori DDR3 5.63 GiB, indeks berkas plocate tanpa daemon embedding, serta pemantauan suhu paket CPU "
    "pada thermal_zone1 agar performa tetap stabil tanpa throttling berlebih. "
)


def cpu_temp_c() -> float:
    try:
        return int(open("/sys/class/thermal/thermal_zone1/temp").read().strip()) / 1000.0
    except Exception:
        return 0.0


def rss_mb(pid: int) -> float:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def cooldown(label: str, target_c: float = 68.0) -> float:
    t = cpu_temp_c()
    if t <= target_c:
        return t
    print(f"[THERMAL] {label}: {t:.1f}C > {target_c:.1f}C, cooling...", flush=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240:
        time.sleep(6)
        t = cpu_temp_c()
        if t <= target_c:
            print(f"[THERMAL] Cooled to {t:.1f}C in {time.monotonic()-t0:.0f}s", flush=True)
            break
    return t


def stop_stray():
    try:
        out = subprocess.check_output(["pgrep", "-f", f"llama-server.*--port {PORT}"], text=True).strip()
        for pid in out.splitlines():
            try:
                os.kill(int(pid), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(1.0)
    except Exception:
        pass


def start_server(model_path: str):
    stop_stray()
    cmd = [
        "taskset", "-c", "0,2", LLAMA_SERVER,
        "-m", model_path,
        "-t", "2", "--cpu-mask", "0x5", "--cpu-strict", "1",
        "-c", "8192", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-cram", "256", "--threads-batch", "2",
        "-b", "512", "-ub", "256", "-np", "1", "--jinja",
        "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1",
        "-rea", "off", "--reasoning-budget", "0", "--no-reasoning-preserve",
        "--host", "127.0.0.1", "--port", str(PORT),
    ]
    lf = open("/tmp/exp10a-llama.log", "wb")
    env = dict(os.environ, OMP_NUM_THREADS="2")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, env=env, start_new_session=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 45:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}")
        try:
            with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                if r.status == 200:
                    return proc, round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.2)
    raise TimeoutError("llama-server boot timeout")


def stop_server(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def chat(messages, max_tokens=64, timeout_s=360):
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "top_k": 50,
        "repeat_penalty": 1.1,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 2)
    tim = data.get("timings") or {}
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    txt = (msg.get("content") or "").strip()
    reas = (msg.get("reasoning_content") or "").strip()
    return {
        "wall_s": wall_s,
        "prompt_n": int(tim.get("prompt_n") or 0),
        "cache_n": int(tim.get("cache_n") or 0),
        "predicted_n": int(tim.get("predicted_n") or 0),
        "prompt_tps": round(float(tim.get("prompt_per_second") or 0.0), 2),
        "pred_tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
        "content": txt[:200],
        "reasoning_len": len(reas),
    }


def main():
    results = {"ts": datetime.now().isoformat(timespec="seconds"), "models": []}
    # Context lengths matching EXP-03 (~480, ~887, ~2868 tok via paragraph repeats)
    ctx_configs = [
        ("ctx_480", 6, "KODE-480-DELTA"),
        ("ctx_900", 12, "KODE-900-ALFA"),
        ("ctx_2800", 42, "KODE-2800-BRAVO"),
    ]
    for label, path in MODELS:
        print(f"\n=== EXP-10A: {label} ===", flush=True)
        cooldown(f"boot {label}", 68.0)
        proc, boot_s = start_server(path)
        rss_boot = rss_mb(proc.pid)
        m_res = {
            "label": label,
            "model_path": path,
            "size_mib": round(os.path.getsize(path) / (1024 * 1024), 2),
            "boot_s": boot_s,
            "rss_boot_mib": rss_boot,
            "ctx_curve": [],
            "workflow_3turn": {},
        }
        try:
            # 1) Matched 3-turn cached workflow
            cooldown(f"3turn {label}", 68.0)
            t1 = chat([
                {"role": "system", "content": SYSTEM_3TURN},
                {"role": "user", "content": "Ringkas 3 fungsi utama perintah df -h, free -h, dan top di Linux dalam 3 bullet singkat."},
            ], max_tokens=96)
            t2 = chat([
                {"role": "system", "content": SYSTEM_3TURN},
                {"role": "user", "content": "Ringkas 3 fungsi utama perintah df -h, free -h, dan top di Linux dalam 3 bullet singkat."},
                {"role": "assistant", "content": t1["content"]},
                {"role": "user", "content": "Mana dari ketiga perintah itu yang dipakai khusus untuk cek sisa ruang SSD? Jawab 1 kalimat."},
            ], max_tokens=48)
            t3 = chat([
                {"role": "system", "content": SYSTEM_3TURN},
                {"role": "user", "content": "Apa perintah Linux paling cepat untuk cari file berdasarkan nama di indeks lokal? Jawab 1 kalimat."},
            ], max_tokens=48)
            rss_after_3t = rss_mb(proc.pid)
            m_res["workflow_3turn"] = {
                "t1": t1, "t2": t2, "t3": t3,
                "total_wall_s": round(t1["wall_s"] + t2["wall_s"] + t3["wall_s"], 2),
                "rss_mib": rss_after_3t,
            }
            print(f"  3-turn total={m_res['workflow_3turn']['total_wall_s']}s | T1 pp={t1['prompt_tps']} tg={t1['pred_tps']} | RSS={rss_after_3t} MiB | T2 cache={t2['cache_n']}", flush=True)

            # 2) Context Scaling Curve (needle in haystack)
            for cname, reps, secret in ctx_configs:
                tb = cooldown(f"{label} {cname}", 68.0)
                half = reps // 2
                doc = (FILLER_PARA * half) + f"\n[FAKTA RAHASIA: kode verifikasi adalah {secret}.]\n" + (FILLER_PARA * (reps - half))
                r = chat([
                    {"role": "system", "content": "Baca teks berikut lalu jawab hanya kode verifikasi yang diminta."},
                    {"role": "user", "content": doc + "\nSebutkan persis kode verifikasi dari teks di atas."},
                ], max_tokens=32, timeout_s=420)
                ta = cpu_temp_c()
                rss_now = rss_mb(proc.pid)
                entry = {
                    "name": cname,
                    "actual_prompt_tok": r["prompt_n"] + r["cache_n"],
                    "predicted_n": r["predicted_n"],
                    "pp_tps": r["prompt_tps"],
                    "tg_tps": r["pred_tps"],
                    "wall_s": r["wall_s"],
                    "rss_mib": rss_now,
                    "temp_before": tb,
                    "temp_after": ta,
                    "secret": secret,
                    "recalled": secret in r["content"],
                    "reasoning_len": r["reasoning_len"],
                    "reply": r["content"][:120],
                }
                m_res["ctx_curve"].append(entry)
                print(f"  {cname}: tok={entry['actual_prompt_tok']} wall={entry['wall_s']}s pp={entry['pp_tps']} tg={entry['tg_tps']} RSS={rss_now}MiB recalled={entry['recalled']} reas={entry['reasoning_len']}", flush=True)
        finally:
            stop_server(proc)
        results["models"].append(m_res)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
