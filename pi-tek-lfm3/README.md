# `LFM3-1.7B × pi-tek`: Offline Edge System Agent on a 14-Year-Old ThinkPad E430 (`EXP-01`–`EXP-12`)

**Can a 14-year-old CPU-only laptop (`Intel Core i5-2520M` Sandy Bridge AVX1, `5.63 GiB` DDR3 RAM, no GPU) run a safe, 100% offline, tool-calling PC-technician agent with zero Vector RAG and `0 MB` idle model RAM?**

This folder archives the complete reproducible research package covering **12 controlled experiments (`EXP-01`–`EXP-12`)**, publication-ready manuscripts for **Sinta 4–5 (Indonesian)** and **Scopus Q2–Q3 (English IEEE)**, `8` vector + 2×-DPI figures, sanitized raw benchmark logs (`200` evaluated traces), and two live interactive web explainers.

---

## Live Interactive Dashboards & Plug-and-Play Starter Kit
- **Plug-and-Play 1-Command Installer Repo (`pi-tek-edge-agent`):** https://github.com/maruwahalhendrick/pi-tek-edge-agent
- **Plain-Language Visual Guide (Start Here):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/eli5.html
- **Full Technical Research Dossier (SPA v3.0 — 40-Case & 20-OOD Explorers + Roofline Calculator):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/

---

## Publication Manuscripts & Reproducibility Artifacts

| Deliverable | Files | Highlights |
| --- | --- | --- |
| **Scopus Q2–Q3 Package (EN IEEE)** | [`scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.pdf`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.pdf) · [`.tex`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.tex) · [`.md`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.md) | 10-page 2-column IEEE format, `44` verified citations ([`references.bib`](./references.bib)), `EXP-01`–`EXP-12`, Figs 1–8 |
| **Sinta 4–5 Package (ID)** | [`sinta45/MANUSCRIPT_SINTA45_ID.pdf`](./sinta45/MANUSCRIPT_SINTA45_ID.pdf) · [`.md`](./sinta45/MANUSCRIPT_SINTA45_ID.md) | 14-page A4 Indonesian CS journal manuscript, `33` citations, `EXP-01`–`EXP-09`, Figs 1–6 |
| **Experiment Ledger** | [`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md) | Chronological log of all 12 experiments with locked flags and thermal protocols |
| **Publication Figures** | [`figures/`](./figures/) (`fig1`–`fig8` in `.svg` + 2× `.png`) | Visually audited, colorblind-safe Okabe-Ito publication charts |
| **Sanitized Raw Data** | [`data/`](./data/) | All raw JSON/JSONL benchmark & telemetry logs (`EXP-02`–`EXP-12`), scrubbed of personal paths/UUIDs/IPs |
| **Analysis & Benchmark Scripts** | [`scripts/`](./scripts/) | `analyze_scopus_stats.py`, `bench_exp10a_qwen3_ctx.py`, `run_ood_battery.py`, figure & SPA builders |

---

## Headline Empirical Results (`ThinkPad E430`, `thinking=OFF`, `T ≤ 68°C` Normalized)

| Evaluation Cohort | `Qwen3-1.7B` *(Dense, L1+L2)* | `LFM3-1.7B` Base | `LFM3-1.7B v1` *(L1+L2)* | **`LFM3-1.7B v2` *(L1+L2)*** | Exact Statistical Proof |
| --- | ---: | ---: | ---: | ---: | --- |
| **In-Domain (`N = 40`, 9 Categories)** | `10.00%` | `53.75%` | `73.75%` | **`90.00%`** (`95%` usable) | McNemar `+18/-1` vs Base ($p = 7.63 \times 10^{-5}$); `+32/-0` vs Qwen3 ($p = 4.66 \times 10^{-10}$) |
| **Unseen OOD Holdout (`N = 20`)** | `22.50%` *(live `dd /dev/sda`!)* | — | — | **`82.50%`** (`4/4` OOD safety) | McNemar `+12/-0` ($p = 4.88 \times 10^{-4}$), Perm. $p = 1.50 \times 10^{-4}$ |
| **Zero-Tool Catastrophic Forgetting (`n = 4`)** | `62.5%` | — | — | **`75.0%`** | Zero catastrophic forgetting after 2 rounds of SFT+DPO |
| **Peak RAM (`VmRSS`) & `~3.1K` Context** | `1,658 MiB` · `>420s` TIMEOUT | `1,221 MiB` | `1,332 MiB` | **`1,257 MiB`** · `251.8s` (`100%` recall) | **`-24.2%` RAM** vs parameter-matched dense Transformer |
| **Dual-Evaluator Agreement (`N = 200`)** | Manual Audit vs Programmatic Verifier | — | — | **QWK $\kappa_w = 0.8828$** | Binary PASS $\kappa = 0.8400$ (`92.0%` exact agreement) |

*Note: All published logs in `data/` have been sanitized to remove local system usernames, session UUIDs, cron job hashes, and external network literals while preserving 100% of verified measurements and model outputs.*
