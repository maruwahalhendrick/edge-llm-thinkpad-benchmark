# Edge LLM ThinkPad E430 Benchmark (`LFM3-1.7B` vs `Qwen3-1.7B` vs `Qwen3.5-2B` vs `Gemma 4 E2B`)

**Can a 12-year-old laptop (`Intel Core i5-2520M`, `5.6 GiB RAM`, no GPU) run modern open-weight AI models offline?**

This repository publishes the complete chronological findings, raw kernel memory/speed telemetry, 20 real-world task evaluations, and an **interactive visual HTML presentation deck** comparing the 4 core open-weight models under ThinkPad E430 CPU-only simulation in Google Colab (`taskset -c 0,1 -t 2 -ngl 0`, `llama.cpp b12606`).

- **Live Interactive Slide Deck (Phase 1 — 4-Model Benchmark):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/
- **Phase 2 — Plain-Language Visual Guide (`LFM3-1.7B × pi-tek`, `EXP-01`–`EXP-12`):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/eli5.html
- **Phase 2 — Full Technical Research Dossier (SPA v3.0):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/
- **Phase 2 — Sinta 4–5 & Scopus Q2–Q3 Research Package:** [`pi-tek-lfm3/`](./pi-tek-lfm3/) (PDFs, IEEE LaTeX, 44 BibTeX citations, Figures 1–8, sanitized logs)
- **Phase 3 — Offline Office Accounting Sandbox & Modular Single-LoRA (`EXP-15` & `EXP-16`, `60` Scenarios):** [`ledger-agent/`](./ledger-agent/) (`58.33% → 86.67%` strict / `91.67%` manual, McNemar `p = 0.000221`, `100%` on `rare_special` & `adv_safety`, `31.43 MiB` LoRA GGUF, raw `.jsonl` traces, Colab T4 notebook, & honest engineering discovery log)
- **Full Chronological Report Phase 1 (Bahasa Indonesia):** [`REPORT.md`](./REPORT.md)
- **Raw Datasets (Phase 1):** [`data/`](./data/)

## Headline Findings (2-Core CPU-Only Simulation)

| Model | GGUF Size | Peak RAM (`-c 4096`) | Peak RAM Optimal (`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`) | Avg Gen Speed (`tg`) | Avg Prompt Speed (`pp`) | Text Score (`/190`) | Vision `T20` (`/10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma 4 E2B (Q4_0)`** | `2,710 MB` | `4,126.5 MB` | — *(`-c 1024`: `3,850.5 MB`)* | `4.44 t/s` | **`35.32 t/s`** | **`170.0` (`8.95/10`)** | `6.5/10` (`454.6s`, `4,490 MB`) |
| **`Qwen3.5-2B (Q4_K_M)`** | `1,222 MB` | `3,229.8 MB`* *(DeltaNet prompt-cache)* | **`1,952.1 MB`** (`Anon 722 MB` + wajib `--cache-ram 0`) | `4.87` → `5.82 t/s` | `14.94 t/s` | **`146.5` (`7.71/10`)** | **`9.0/10` (`87.3s`, `2,684 MB`)** |
| **`Qwen3-1.7B (Q4_K_M)`** | `1,056 MB` | `2,816.9 MB` | **`1,890.3 MB`** (`Anon 828 MB`) | `6.24` → **`7.61 t/s`** | `17.81 t/s` | `127.0` (`6.68/10`) | — |
| **`LFM3-1.7B (QAD-Q4_0)`** | **`1,001 MB`** | **`2,184.4 MB`** | — | **`6.78 t/s`** | `16.67 t/s` | `109.0` (`5.74/10`) | — |

*\*Note on `Qwen3.5-2B`: Initial idle RSS at `-c 4096` is only `1,942.9 MB` (`RssAnon 712.9 MB`), but `llama-server` default `--cache-ram 8192` accumulates ~61 MB/prompt of Gated DeltaNet recurrent checkpoints in RAM up to `3,229.8 MB`. Adding **`--cache-ram 0`** together with **`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`** locks Peak RAM cleanly around **`~1,952 MB`**, comfortably inside a `5.6 GiB` laptop with active browser tabs.*

- **Physical ThinkPad E430 calibration (`LFM3-1.7B`, `-t 2`):** `7.02 t/s` generation vs `6.78 t/s` Colab 2-vCPU simulation (~3.4% delta).
- **Multimodal Receipt Vision (`T20`):** **`Qwen3.5-2B + mmproj-F16`** (`9.0/10`) finished **5.2x faster** (`87.26s` vs `454.63s`), saved **`~1.8 GB` Peak RAM** (`2,684.4 MB` @ `-c 2048 KV-Q8` / `2,710.2 MB` @ `-c 4096` vs `4,489.9 MB`), and extracted 100% accurate coffee receipt totals & line items compared to `Gemma 4 E2B + mmproj-Q8_0` (`llama-mtmd-cli` trapped in 600 thought tokens).

Created by **[@maruwahalhendrick](https://github.com/maruwahalhendrick)**.
