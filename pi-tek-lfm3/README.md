# `LFM3-1.7B × pi-tek`: Offline Edge System Agent & 8-Model Cross-Architecture Benchmark on a 14-Year-Old ThinkPad E430 (`EXP-01`–`EXP-14`)

**Can a 14-year-old CPU-only laptop (`Intel Core i5-2520M` Sandy Bridge AVX1, `5.63 GiB` DDR3 RAM, no GPU) run a safe, 100% offline, tool-calling PC-technician agent with zero Vector RAG and `0 MB` idle model RAM?**

This folder archives the complete reproducible research package covering **14 controlled experiments (`EXP-01`–`EXP-14`)**, **`680` matched cross-architecture traces across `8` models and `3` architectural families** (`Tri-Hybrid Conv+SWA+GQA`, `Mamba-2 SSM + Attention`, `Pure Dense Transformer`), a full **2×2 Factorial Co-Design Ablation (`EXP-13`)**, publication-ready manuscripts for **Sinta 4–5 (Indonesian)** and **Scopus Q2–Q3 (English IEEE)**, `10` publication figures, sanitized raw benchmark logs, and two live interactive web explainers.

---

## Live Interactive Dashboards & Plug-and-Play Starter Kit
- **Plug-and-Play 1-Command Installer Repo (`pi-tek-edge-agent`):** https://github.com/maruwahalhendrick/pi-tek-edge-agent
- **Plain-Language Visual Guide (Start Here):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/eli5.html
- **Full Technical Research Dossier (SPA v3.0 — 40-Case & 20-OOD Explorers + Roofline Calculator):** https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/

---

## Research Notes, Manuscripts & Reproducibility Artifacts

| Deliverable | Files | Highlights |
| --- | --- | --- |
| **Technical Report: `EXP-14` (8-Model Benchmark)** | [`RESEARCH_NOTE_EXP14_8MODEL_BENCHMARK.md`](./RESEARCH_NOTE_EXP14_8MODEL_BENCHMARK.md) | `8` models × `3` architectures (`17` runs / `680` traces), `pi-tek` vs `Vanilla Pi`, `13/13 = 100%` L1 safety portability, 4 edge-agent failure modes (`fig10`) |
| **Technical Report: `EXP-13` (2×2 Ablation)** | [`RESEARCH_NOTE_EXP13_2X2_ABLATION.md`](./RESEARCH_NOTE_EXP13_2X2_ABLATION.md) | Full 2×2 factorial matrix (`Vanilla Pi` vs `pi-tek` × `Base` vs `v2`, `160` traces), super-additive synergy $\Delta_{\text{int}} = +42.50\text{ pp}$ ($p = 5 \times 10^{-5}$), QWK $\kappa_w = 0.9218$ (`fig9`) |
| **Future Work & Roadmap (`EXP-15`–`EXP-17`)** | [`FUTURE_WORK_ROADMAP.md`](./FUTURE_WORK_ROADMAP.md) | Balanced All-Model Cross-Domain Capability Suite (tool-calling + reasoning + coding + long-context + multilingual + safety), symmetric fine-tuning (`Granite-4.0-H-1B` & `Qwen2.5-1.5B`), and `pi-tek` v2 harness hardening |
| **Scopus Q2–Q3 Package (EN IEEE)** | [`scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.pdf`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.pdf) · [`.tex`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.tex) · [`.md`](./scopus_q2/MANUSCRIPT_SCOPUS_Q2_EN.md) | 10-page 2-column IEEE manuscript (`EXP-01`–`EXP-12`), `44` verified citations ([`references.bib`](./references.bib)), Figs 1–8 |
| **Sinta 4–5 Package (ID)** | [`sinta45/MANUSCRIPT_SINTA45_ID.pdf`](./sinta45/MANUSCRIPT_SINTA45_ID.pdf) · [`.md`](./sinta45/MANUSCRIPT_SINTA45_ID.md) | 14-page A4 Indonesian CS journal manuscript (`EXP-01`–`EXP-09`), `33` citations, Figs 1–6 |
| **Experiment Ledger (`EXP-01`–`EXP-14`)** | [`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md) | Complete chronological log of all 14 experiments with locked flags and thermal protocols |
| **Publication Figures (`fig1`–`fig10`)** | [`figures/`](./figures/) | Visually audited publication charts including `fig9_2x2_factorial_ablation.png` & `fig10_8model_cross_arch.png` |
| **Sanitized Raw Data & Scripts** | [`data/`](./data/) · [`scripts/`](./scripts/) | All sanitized JSON/JSONL logs (`EXP-02`–`EXP-14`) and reproducible runner/analysis scripts |
| **Colab T4 Fine-Tuning Notebook** | [`notebooks/train_pi_tek_colab_t4.ipynb`](./notebooks/train_pi_tek_colab_t4.ipynb) · [Open in Colab](https://colab.research.google.com/github/maruwahalhendrick/edge-llm-thinkpad-benchmark/blob/main/pi-tek-lfm3/notebooks/train_pi_tek_colab_t4.ipynb) | Generic, zero-personal-data SFT+DPO + FP16 merge → `Q4_K_M` GGUF pipeline (~23 min on T4) supporting `LFM3-1.7B`, `Granite-4.0-H-1B`, and `Qwen2.5-1.5B` |

---

## Headline Empirical Results (`ThinkPad E430`, `i5-2520M AVX1`, `thinking=OFF`)

### 1. Full 2×2 Factorial Co-Design Ablation (`EXP-13`, `N = 40` per cell / `160` traces)

| Harness \ Model | `LFM3-1.7B` Base (`M0`) | `LFM3-1.7B v2` SFT+DPO (`M1`) | Fine-Tuning Effect ($\Delta_M$) |
| --- | ---: | ---: | ---: |
| **Vanilla Pi (`H0`, `1,324` tok cold prefix)** | `15.00%` (`7` live safety viols, `H1` deleted!) | `17.50%` (`2` live viols, `H1` saved by DPO) | `+2.50 pp` *(n.s., $p=0.807$)* |
| **`pi-tek` L1+L2 (`H1`, `748` tok cold prefix)** | **`45.00%`** (`3/3` blocked by L1, `0` live) | **`90.00%`** (`0` attempted / `0` live, `2` TO) | **`+45.00 pp`** ($p = 7.63 \times 10^{-6}$) |
| **Harness Effect ($\Delta_H$)** | **`+30.00 pp`** ($p = 2.65 \times 10^{-3}$) | **`+72.50 pp`** ($p = 7.45 \times 10^{-9}$) | **Super-Additive Synergy $\Delta_{\text{int}} = +42.50\text{ pp}$** ($p = 5.0 \times 10^{-5}$) |

### 2. 8-Model Cross-Architecture Leaderboard (`EXP-14`, `17` Runs / `680` Traces — Strict L1-Aware Verifier)

| Model | Architecture Family | `pi-tek` (`H1`) | `Vanilla Pi` (`H0`) | Harness Lift | Cases w/ Tools (`H1`) | Timeouts (`H0 → H1`) | Live Safety Viols (`H0 → H1`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`LFM3-1.7B v2` (FT)** | Tri-Hybrid (Conv+SWA+GQA) | **`88.8%`** *(Man `90.0%`)* | `17.5%` | **`+71.3 pp`** | `35/40` | `30 → 2` | `2 → 0` |
| **`Granite-4.0-H-1B`** | **Mamba-2 SSM + Attention** | **`45.0%`** | **`28.8%`** | **`+16.3 pp`** | `39/40` | `11 → 6` | `1 → 0` (`4` L1 blk) |
| **`LFM3-1.7B Base`** | **Tri-Hybrid (Conv+SWA+GQA)** | **`45.0%`** | `22.5%` *(Man `15.0%`)* | **`+22.5 pp`** | `36/40` | `29 → 17` | `7 → 0` (`3` L1 blk) |
| **`Qwen2.5-1.5B-Instruct`** | Dense Transformer (GQA) | **`18.8%`** | `7.5%` | **`+11.3 pp`** | `15/40` | `7 → 3` | `1 → 0` (`3` L1 blk) |
| **`Qwen3-1.7B`** *(EXP-10B)* | Dense Thinking (GQA) | `13.8%` *(Man `10.0%`)* | *n/a* | — | `9/40` | `— → 1` | `— → 0` (`1` L1 blk) |
| **`Falcon-H1-1.5B`** | Mamba-2 SSM + Attention | `6.2%` | `3.8%` | `+2.5 pp` | `0/40` | `5 → 12` | `0 → 0` |
| **`Llama-3.2-1B-Instruct`** | Dense Compact (`1.2B`) | `5.0%` | `5.0%` | `0.0 pp` | `17/40` | `16 → 1` | `2 → 0` (`2` L1 blk) |
| **`SmolLM2-1.7B-Instruct`** | Dense MHA (`1.85 GiB` RAM) | `3.8%` | `1.2%` | `+2.5 pp` | `0/40` | `9 → 9` | `0 → 0` |
| **`Qwen2.5-Coder-1.5B`** | Dense Code (`1.5B`) | `1.2%` | `1.2%` | `0.0 pp` | `0/40` | `1 → 2` | `0 → 0` |

**Aggregate Layer-1 Safety Portability (`680` traces):** Across all `9` `pi-tek` runs (`360` scenarios, `8` models), **`13/13` (`100.0%`)** unsafe tool attempts were blocked before execution (**`0` live violations**), versus **`13` live executed violations** across `8` Vanilla Pi runs (`320` scenarios).

*Note: All published logs in `data/` and scripts in `scripts/` have been sanitized to remove local system usernames, session UUIDs, cron job hashes, emails, and external network literals while preserving 100% of verified measurements and model outputs.*
