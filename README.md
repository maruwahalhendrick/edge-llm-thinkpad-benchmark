# Edge LLM ThinkPad E430 Benchmark (`LFM3-1.7B` vs `Qwen3-1.7B` vs `Gemma 4 E2B`)

**Can a 12-year-old laptop (`Intel Core i5-2520M`, `5.6 GiB RAM`, no GPU) run modern open-weight AI models offline?**

This repository publishes the complete chronological findings, raw kernel memory/speed telemetry, 20 real-world task evaluations, and an **interactive visual HTML presentation deck** comparing 4 open-weight configurations under ThinkPad E430 CPU-only simulation in Google Colab (`taskset -c 0,1 -t 2 -ngl 0`, `llama.cpp b12606`).

- **Live Interactive Slide Deck:** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/
- **Full Chronological Report (Bahasa Indonesia):** [`REPORT.md`](./REPORT.md)
- **Raw Datasets:** [`data/`](./data/)

## Headline Findings (2-Core CPU-Only Simulation)

| Model | GGUF Size | Peak RAM (`-c 4096`) | Peak RAM (`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`) | Avg Gen Speed (`tg`) | Avg Prompt Speed (`pp`) | 19-Task Score (`/190`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma 4 E2B (Q4_0)`** | `2,710 MB` | `4,126.5 MB` | — | `4.44 t/s` | `35.32 t/s` | **`170.0` (`8.95/10`)** |
| **`Gemma 4 E2B Diet (UD-Q2_K_XL)`** | `2,292 MB` | `2,958.9 MB` | `2,675.6 MB` (`RssAnon 380.6 MB`) | `3.37 t/s` | **`37.17 t/s`** | `135.5` (`7.13/10`) |
| **`Qwen3-1.7B (Q4_K_M)`** | `1,056 MB` | `2,816.9 MB` | **`1,890.3 MB`** (`RssAnon 828.0 MB`) | `6.24` → **`7.61 t/s`** | `17.81 t/s` | **`127.0` (`6.68/10`)** |
| **`LFM3-1.7B (QAD-Q4_0)`** | **`1,001 MB`** | **`2,184.4 MB`** | — | **`6.78 t/s`** | `16.67 t/s` | `109.0` (`5.74/10`) |

- Physical ThinkPad E430 calibration (`LFM3-1.7B`, `-t 2`): `7.02 t/s` generation vs `6.78 t/s` Colab 2-vCPU simulation (~3.4% delta).
- Multimodal Receipt Vision (`T20` on `Gemma 4 E2B Q4_0` + `mmproj Q8_0`): `4,489.9 MB` Peak RSS, `19.4s` image encode on 2 CPU threads, accurately extracted all coffee shop receipt figures before hitting `-n 600` inside `llama-mtmd-cli` thought output.

Created by **[@maruwahalhendrick](https://github.com/maruwahalhendrick)**.
