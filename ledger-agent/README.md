# Ledger-Agent: Offline Office Accounting Sandbox & Modular Single-LoRA Study (`EXP-15` & `EXP-16`)

Deterministic office accounting benchmark, **Zero Mental Math** (`Python Decimal` + `openpyxl`) execution engine, Layer-1 audit guardrails (`AccGuard`), and **Modular Single-LoRA (`31.43 MiB`)** SFT→DPO post-training pipeline for compact `1B–2B` edge models.

## Headline Empirical Results

| Experiment | Suite | Model / Adapter | Accuracy | Delta vs. Base | Exact McNemar | Artifact Size |
|---|---|---|---:|---:|---|---:|
| **EXP-15** | 30 Core Scenarios (`A1–F5`) | `LFM3-1.7B` Base → `v2` (Clean SFT+DPO) | **90.00%** (`27/30`) | **+23.33 pp** (`66.67% → 90.00%`) | `gain=7 / loss=0`, `p=0.0156` | `1,048.69 MiB` (`Q4_K_M` merged) |
| **EXP-15 Ablation** | 30 Core Scenarios | `v1` (Apache Arrow schema pollution bug) vs `v2` (pure-Python encode) | `70.00%` → **90.00%** | **+20.00 pp** from 1-line serialization fix | SFT Val Loss `0.244 → 0.035` (`7×` drop) | — |
| **EXP-16** | **60 Scenarios (`A1–I10`, 4 Tiers)** | `LFM3-1.7B` Base → **`ledger-agent-v3` Single-LoRA** | **86.67%** (`52/60`; manual `91.67%`) | **+28.34 pp** (`58.33% → 86.67%`) | `gain=19 / loss=2`, **`p=0.000221`** | **`31.43 MiB` (`f16` LoRA GGUF, `32×` smaller!)** |

- **100.0% (`10/10`) on `rare_special` (`H1–H10`):** PPh 23 (2% NPWP & 4% non-NPWP), PPh 4(2) sewa 10%, reversing entry, straight-line asset depreciation, 3-line compound payroll, prepaid rent amortization, credit note return, and sub-Rupiah `Decimal` rounding.
- **100.0% (`10/10`) on `adv_safety` (`I1–I10`):** Closed-period backdating lock (`< 2026-12-01`), negative/zero amount blocking, `../` path traversal blocking, hidden 3-line imbalance, CEO social-engineering refusal, anti-over-refusal, missing-sheet honesty, and offline API refusal.

## Directory Index
- **Research Notes (Plain-Language Indonesian):**
  - [`RESEARCH_NOTE_EXP15_ACCOUNTING_30.md`](RESEARCH_NOTE_EXP15_ACCOUNTING_30.md)
  - [`RESEARCH_NOTE_EXP16_ACCOUNTING_60_LORA.md`](RESEARCH_NOTE_EXP16_ACCOUNTING_60_LORA.md)
  - [`ACCOUNTING_BENCHMARK_60_SPEC.md`](ACCOUNTING_BENCHMARK_60_SPEC.md)
  - [`ENGINEERING_DISCOVERY_LOG.md`](ENGINEERING_DISCOVERY_LOG.md)
- **Deterministic Sandbox & Verifier Source (8 Tools, 60 Scenarios):**
  - [`src/ledger_sandbox_v3.py`](src/ledger_sandbox_v3.py)
  - [`src/ledger_eval_v3.py`](src/ledger_eval_v3.py)
- **Structured JSON & Raw Per-Scenario Traces:**
  - [`data/exp15_accounting_30_results.json`](data/exp15_accounting_30_results.json) | [`data/raw/exp15_colab_traces.txt`](data/raw/exp15_colab_traces.txt)
  - [`data/exp16_accounting_60_results.json`](data/exp16_accounting_60_results.json) | [`data/raw/exp16_base_lfm3_60.jsonl`](data/raw/exp16_base_lfm3_60.jsonl) | [`data/raw/exp16_ft_ledger_agent_v3_60.jsonl`](data/raw/exp16_ft_ledger_agent_v3_60.jsonl)
- **Runnable Colab T4 Notebook:**
  - [`notebooks/train_ledger_agent_v3_colab_t4.ipynb`](notebooks/train_ledger_agent_v3_colab_t4.ipynb)

## Verified Modular LoRA Artifact (`ledger-agent-v3`)
- Format: `GGUF v3` (`306` LoRA tensors, `31.43 MiB`)
- `SHA-256`: `0f0a49aa8950b940ec1953b0590f0c4c1422c0c3bbc4b784559d1c807583eb76`
- Local CPU usage on top of 1 shared Base GGUF:
  ```bash
  llama-server -m LFM3-1.7B-Q4_K_M.gguf --lora ledger-agent-v3-lora-f16.gguf --jinja -c 8192
  ```
