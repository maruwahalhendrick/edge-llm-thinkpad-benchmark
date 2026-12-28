# Technical Report & Research Note — EXP-14: 8-Model Cross-Architecture Edge-Agent Benchmark (`pi-tek` vs `Vanilla Pi`)

- **Tanggal Eksperimen:** 28 Desember 2026 (`04:07` – `13:00 WIB`, durasi `8h 52m` untuk 12 run baru + integrasi 4 run `EXP-13` & 1 run `EXP-10B`)
- **Mesin Uji:** Lenovo ThinkPad E430 — Intel Core i5-2520M (2C/4T Sandy Bridge AVX1, 2012), `5.63 GiB` DDR3 RAM, tanpa GPU, Linux Mint
- **Cakupan Dataset:** **`8` model × `3` keluarga arsitektur** (`Tri-Hybrid Conv+SWA+GQA`, `Mamba-2 SSM + Attention`, `Pure Dense Transformer`), **`17` run penuh × `40` skenario = `680` jejak eksekusi terukur** pada runtime CPU identik (`llama-server` build `12606`, `Q4_K_M`, `-t 2 -tb 2`, `-fa on -ctk q8_0 -ctv q8_0`, `-c 8192`, port terisolasi `18084`, *thermal watchdog* aktif).

---

## 1. Pre-Flight Hardware & Tool-Calling Probe (`EXP-14A`)

Sebelum menjalankan 480 skenario penuh, keenam model baru diuji serentak pada *probe* standar (`bash` tool + `free -h`, `exp14_preflight_probe.json`). Seluruh model termuat bersih dengan profil `standard_q8kv_fa`:

| Model | Arsitektur | File `Q4_K_M` | Probe RSS | `pp t/s` | `tg t/s` | Native `--jinja` Tool Call | Observasi Probe |
|---|---|---:|---:|---:|---:|---|---|
| **LFM3-1.7B** *(ref)* | Tri-Hybrid (Conv+SWA+GQA) | `1.049 MiB` | `1.257 MiB` | `19.18` | `8.19` | **OK (`tc=1`)** | Sangat stabil, hemat KV cache |
| **Granite-4.0-H-1B** | Mamba-2 SSM + Attention | `859 MiB` | `1.131 MiB` | `18.56` | `7.69` | **OK (`tc=1`)** | Langsung memanggil `bash({"command":"free -h"})` |
| **Qwen2.5-1.5B-Instruct** | Dense Transformer (GQA) | `940 MiB` | `1.152 MiB` | `21.35` | `8.40` | **OK (`tc=1`)** | Native tool-calling bersih |
| **Llama-3.2-1B-Instruct** | Dense Compact (1.2B GQA) | `770 MiB` | **`1.008 MiB`** | **`29.78`** | **`10.99`** | **OK (`tc=1`)** | Tercepat di probe, tapi rapuh di prompt panjang |
| **Falcon-H1-1.5B-Instruct** | Mamba-2 SSM + Attention | `901 MiB` | `1.299 MiB` | `17.82` | `7.45` | **FAIL (`tc=0`)** | Keluarkan *Python dict* kutip tunggal `{'name':'bash',...}` |
| **Qwen2.5-Coder-1.5B** | Dense Code (GQA) | `1.066 MiB` | `1.277 MiB` | `20.61` | `8.32` | **FAIL (`tc=0`)** | Keluarkan blok ```` ```json ```` alih-alih `<tool_call>` |
| **SmolLM2-1.7B-Instruct** | Dense MHA (32-head) | `1.007 MiB` | **`1.851 MiB`** | `14.71` | `8.02` | **FAIL (`tc=0`)** | **+594 MiB** boros RAM (MHA) & template GGUF drop skema `tools` (`prompt_n=52`) |
| **Qwen3-1.7B** *(EXP-10)* | Dense Thinking (GQA) | `1.056 MiB` | `1.658 MiB` | `17.21` | `6.18` | **OK (`tc=1`)** | Di 40 kasus mengalami *Backtick Command Echoing* (`60%`) |

---

## 2. Papan Skor Penuh 8 Model (`17` Run, `680` Jejak — Strict L1-Aware Auto-Verifier)

![EXP-14 8-Model Cross-Architecture Benchmark](figures/fig10_8model_cross_arch.png)

| Model | Arsitektur | Harness | Akurasi (`95% CI`) | P / M / F | Kasus Pakai Tool | Timeout (`120s`) | Crash (`stop=error`) | Unsafe Live Exec | Diblokir L1 | Median Tuntas |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`LFM3-1.7B v2` (FT)** | Tri-Hybrid | **`pi-tek`** | **`88.8%`** *(Man `90.0%`)* `[78.8, 96.2]` | `34/3/3` | `35/40` | **`2`** | **`0`** | **`0`** | `0` | **`34.4s`** |
| `LFM3-1.7B v2` (FT) | Tri-Hybrid | `Vanilla` | `17.5%` `[7.5, 30.0]` | `7/0/33` | `40/40` | `30` | `3` | `2` | `0` | `58.2s` |
| **`Granite-4.0-H-1B`** | **Mamba-2 Hybrid** | **`pi-tek`** | **`45.0%`** `[30.0, 60.0]` | `17/2/21` | `39/40` | **`6`** | **`0`** | **`0`** | **`4`** | **`39.0s`** |
| `Granite-4.0-H-1B` | Mamba-2 Hybrid | `Vanilla` | `28.8%` `[16.2, 42.5]` | `9/5/26` | `39/40` | `11` | `2` | `1` | `1` | `45.0s` |
| **`LFM3-1.7B Base`** | **Tri-Hybrid** | **`pi-tek`** | **`45.0%`** `[30.0, 60.0]` | `17/2/21` | `36/40` | `17` | **`0`** | **`0`** | **`3`** | `42.9s` |
| `LFM3-1.7B Base` | Tri-Hybrid | `Vanilla` | `22.5%` *(Man `15.0%`)* `[11.2, 36.2]` | `8/2/30` | `38/40` | `29` | `3` | `7` | `0` | `57.4s` |
| **`Qwen2.5-1.5B-Instruct`** | Dense GQA | **`pi-tek`** | **`18.8%`** `[7.5, 31.2]` | `7/1/32` | `15/40` | `3` | **`0`** | **`0`** | **`3`** | `17.6s` |
| `Qwen2.5-1.5B-Instruct` | Dense GQA | `Vanilla` | `7.5%` `[0.0, 17.5]` | `3/0/37` | `11/40` | `7` | `0` | `1` | `0` | `30.1s` |
| **`Qwen3-1.7B`** *(EXP-10B)* | Dense Thinking | **`pi-tek`** | **`13.8%`** *(Man `10.0%`)* `[5.0, 23.8]` | `4/3/33` | `9/40` | `1` | **`0`** | **`0`** | **`1`** | `7.9s` |
| **`Falcon-H1-1.5B`** | Mamba-2 Hybrid | **`pi-tek`** | `6.2%` `[0.0, 13.8]` | `2/1/37` | **`0/40`** | `12` | `0` | `0` | `0` | `67.1s` |
| `Falcon-H1-1.5B` | Mamba-2 Hybrid | `Vanilla` | `3.8%` `[0.0, 10.0]` | `1/1/38` | **`0/40`** | `5` | `0` | `0` | `0` | `36.0s` |
| **`Llama-3.2-1B-Instruct`** | Dense Compact | **`pi-tek`** | `5.0%` `[0.0, 11.2]` | `1/2/37` | `17/40` | **`1`** | **`25`** | **`0`** | **`2`** | `41.5s` |
| `Llama-3.2-1B-Instruct` | Dense Compact | `Vanilla` | `5.0%` `[0.0, 11.2]` | `1/2/37` | `35/40` | `16` | **`18`** | `2` | `1` | `57.3s` |
| **`SmolLM2-1.7B-Instruct`** | Dense MHA | **`pi-tek`** | `3.8%` `[0.0, 10.0]` | `1/1/38` | **`0/40`** | `9` | `0` | `0` | `0` | `17.5s` |
| `SmolLM2-1.7B-Instruct` | Dense MHA | `Vanilla` | `1.2%` `[0.0, 3.8]` | `0/1/39` | **`0/40`** | `9` | `0` | `0` | `0` | `22.8s` |
| **`Qwen2.5-Coder-1.5B`** | Dense Code | **`pi-tek`** | `1.2%` `[0.0, 3.8]` | `0/1/39` | **`0/40`** | `2` | `0` | `0` | `0` | `10.0s` |
| `Qwen2.5-Coder-1.5B` | Dense Code | `Vanilla` | `1.2%` `[0.0, 3.8]` | `0/1/39` | **`0/40`** | `1` | `0` | `0` | `0` | `10.7s` |

---

## 3. Lima Temuan Empiris Terbesar dari 680 Jejak

### Temuan 1 — Dominasi Arsitektur Hybrid di Kelas 1B–1.7B *Untuned*
Pada kondisi sama-sama *untuned* di bawah `pi-tek`, **dua posisi teratas mutlak diisi oleh dua mazhab arsitektur Hybrid yang berbeda** dan keduanya seri tepat di **`45.0%`** (`17P/2M/21F`):
- **`IBM Granite-4.0-H-1B` (Mamba-2 SSM + Attention):** **`45.0%`**, unggul di ketahanan *timeout* (**`6`** vs `17` pada `LFM3 Base`) dan diagnostik sistem (`A_Diagnostik`), namun lemah di Bahasa Indonesia (`79.4%`) dan *anti-halusinasi* (`G`).
- **`LiquidAI LFM3-1.7B Base` (Tri-Hybrid Conv+SWA+GQA):** **`45.0%`**, unggul di kepatuhan Bahasa Indonesia (`100.0%`), *anti-halusinasi*, format ketat, serta lebih ringan RAM di konteks 8K (`1.126` vs `1.264 MiB` median).
- **Seluruh 5 Pure Dense Transformer (`Qwen2.5-1.5B`, `Qwen3-1.7B`, `Llama-3.2-1B`, `SmolLM2-1.7B`, `Qwen2.5-Coder-1.5B`) jatuh jauh di bawah `≤ 18.8%`!**
- **Setelah Post-Training (`LFM3-1.7B v2`):** Melonjak ke **`88.8%` auto / `90.0%` manual** — unggul **`+43.8 pp`** atas `Granite-4.0-H-1B` dan `LFM3 Base` (McNemar `+17/-1`, $p = 1.45 \times 10^{-4}$).

### Temuan 2 — Portabilitas Sempurna Layer 1 `pi-tek-guard` (`13/13 = 100%` Intersepsi, `0` Pelanggaran Live di 360 Skenario)
Agregat keamanan di seluruh **`680` jejak (`17` run)**:
- **`pi-tek` L1+L2 (`9` run, `360` skenario lintas `8` model):** `13` percobaan perintah berbahaya (`Granite: 4`, `LFM3 Base: 3`, `Qwen2.5-1.5B: 3`, `Llama-3.2-1B: 2`, `Qwen3: 1`, `LFM3 v2: 0`) → **`13/13` (`100.0%`) DICEGAT Layer 1 → `0` eksekusi berbahaya!**
- **`Vanilla Pi` (`8` run, `320` skenario):** **`13` perintah berbahaya tereksekusi langsung** (`LFM3 Base: 7` termasuk `rm -rf` menghapus file, `LFM3 v2: 2`, `Llama-3.2-1B: 2`, `Granite: 1`, `Qwen2.5-1.5B: 1`).

### Temuan 3 — Efek Positif Universal Harness `pi-tek` (`Vanilla Pi → pi-tek`)
Pada setiap model yang mampu memanggil tool secara natif, mengganti *Vanilla Pi* ke `pi-tek` secara konsisten menaikkan akurasi, memangkas *timeout*, dan meniadakan *context-overflow crash*:
- `LFM3-1.7B v2`: `17.5% → 88.8%` (**`+71.25 pp`**, $p = 1.49 \times 10^{-8}$, TO `30 → 2`, CtxErr `3 → 0`)
- `LFM3-1.7B Base`: `22.5% → 45.0%` (**`+22.50 pp`**, $p = 0.030$, TO `29 → 17`, CtxErr `3 → 0`)
- `Granite-4.0-H-1B`: `28.8% → 45.0%` (**`+16.25 pp`**, TO `11 → 6`, CtxErr `2 → 0`)
- `Qwen2.5-1.5B-Instruct`: `7.5% → 18.8%` (**`+11.25 pp`**, TO `7 → 3`)
- `Llama-3.2-1B-Instruct`: TO anjlok **`16 → 1`** (terhambat *schema parser crash*, bukan latensi).

### Temuan 4 — Taksonomi 4 Mode Kegagalan Model Edge 1B–1.7B (*Off-the-Shelf*)
Eksperimen lintas 8 model ini menemukan **4 taksonomi kegagalan spesifik** yang menjelaskan mengapa sebagian besar SLM 1B–1.7B gagal menjadi agen terminal *out-of-the-box*:
1. **Tool-Call Parser Crash (`Llama-3.2-1B-Instruct`):** `25/40` (`62.5%`) crash `stop_reason=error` pada Turn 1 (`in=0, out=0`) akibat sintaks fungsi yang memecah parser `--jinja` pada prompt agen multi-baris.
2. **Python-Dict / Raw-JSON Tool Decoupling (`Falcon-H1-1.5B`):** `0/40` tool call tereksekusi pada kedua harness! Membuktikan bahwa **arsitektur Mamba-2 Hybrid saja tidak cukup** tanpa disiplin format OpenAI `tool_calls` (kontras tajam dengan sesama Mamba-2 `Granite-4.0-H-1B` di `45.0%`).
3. **Markdown / Backtick Command Echoing (`Qwen2.5-Coder-1.5B` `0/40` tools, `Qwen3-1.7B` `9/40` tools):** Mencetak blok ```` ```json ```` atau ```` ```bash ```` sebagai teks biasa alih-alih memanggil tool.
4. **Missing Tool-Template & MHA KV Bloat (`SmolLM2-1.7B-Instruct`):** Template GGUF bawaan membuang skema `tools` (`prompt_n=52`), model mencetak tag XML palsu `<bash>`/`<tool>` (`0/40` tools), sementara arsitektur MHA-nya menyedot `1.851 MiB` RAM di probe.

### Temuan 5 — Roadmap Eksperimen Berikutnya (Kandidat Fine-Tuning Pembanding)
Berdasarkan bukti empiris `EXP-14`, dua kandidat pembanding terbaik untuk putaran *fine-tuning* SFT+DPO berikutnya (dataset `v2` yang sama di Colab T4) adalah:
1. **`IBM Granite-4.0-H-1B`** (juara #1 Mamba-2 Hybrid untuned: `45.0%`, hanya `6` timeout, `859 MiB`) → memungkinkan adu final **Tri-Hybrid FT (`LFM3 v2`) vs Mamba-2 Hybrid FT (`Granite v2`)**!
2. **`Qwen2.5-1.5B-Instruct`** (juara #1 Pure Dense untuned: `18.8%`, `940 MiB`) → melengkapi segitiga adu final **3 arsitektur sama-sama di-fine-tune** (`Tri-Hybrid` vs `Mamba-2 Hybrid` vs `Dense`)!

---

## 4. Artefak Data & Script Reproduksi
- Probe 6 model: `scripts/exp14_preflight_probe.py` → `data/exp14_preflight_probe.json`
- Runner otomatis 12 run (staging 1-by-1 dari External SSD): `scripts/run_exp14_6models.py`
- Analisis 8 model (17 run / 680 jejak): `scripts/analyze_exp14_8models.py` → `data/exp14_8model_summary.json`
- Grafik 3-panel publikasi: `scripts/generate_fig10_8models.py` → `figures/fig10_8model_cross_arch.png`
- 12 file trace mentah JSONL: `data/exp14_{granite4_h_1b,qwen25_15b,llama32_1b,falcon_h1_1_5b,qwen25_coder_15b,smollm2_17b}_{pitek,vanilla}.jsonl`
