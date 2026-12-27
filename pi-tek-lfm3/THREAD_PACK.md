# Thread Pack (v2.0) — From 53.8% to 90.0%: Turning a 14-Year-Old ThinkPad E430 into an Offline AI PC Technician (`LFM3-1.7B` + `pi` + 2-Round SFT/DPO)

> Siap pakai untuk **X / Twitter Thread**, **LinkedIn Post**, atau **Carousel** — seluruh angka 100% terverifikasi dari 8 eksperimen terukur (`EXP-01`–`EXP-08`) & dilengkapi **Figures 1–6** (`figures/*.png`).

---

### Post 1 (Hook) — *Attach `fig1_architecture_3layer.png`*
Gw bikin agen AI teknisi komputer 100% OFFLINE di ThinkPad E430 jadul (Core i5-2520M Sandy Bridge AVX1, RAM 5,6 GiB, tanpa GPU) pakai `LiquidAI/LFM3-1.7B` + harness `pi`.

Tanpa RAG. Tanpa vector DB. 0 MB RAM pas idle.

Hasil akhir di 40 skenario nyata setelah 8 eksperimen & 2 ronde post-training di Colab T4:
**`53,8% → 73,8% → 90,0%`** (Usable **`95,0%`**, Safety **`100%`**, 5/9 kategori tembus **`100%`**)!

Ini breakdown rekayasa & temuan fisika CPU-nya 🧵👇

---

### Post 2 (Kenapa Zero-RAG + `plocate`/`rg`?)
Kenapa gw tolak Vector DB / Embedding buat teknisi PC lokal?
1. RAM cuma sisa 2–3 GiB — daemon embedding cuma bikin laptop ngos-ngosan.
2. Cari file & bersih-bersih butuh hasil EKSAK, bukan "mirip secara makna".

Gantinya: `plocate` (27 MB index, **0 MB RAM idle**, cari se-disk `0,10 detik`) + `fd` + `ripgrep` on-demand + `gio trash` reversible.

---

### Post 3 (Temuan Fisika #1: Paradoks Roofline Speculative Decoding di CPU AVX1!) — *Attach `fig6_cpu_engine_roofline.png`*
Gw uji 10 konfigurasi `llama-server` secara *thermally-normalized* (`≤ 68°C`) di Sandy Bridge AVX1. Hasilnya bikin melongo:
- **Physical 2C (`-t 2 -tb 2`, core `0,2`):** **`96,9s`** (JUARA #1)
- **HyperThreading Prefill (`-tb 4`):** **`109,5s` (`+13%` LEBIH LAMBAT!)** — 2 thread HT berebut 1 unit 256-bit AVX!
- **N-gram Speculative Decoding (acc `51–60%`!):** **`120,9–135,5s` (`+25–40%` LEBIH LAMBAT!)**

Kenapa? Di AVX1 tanpa AVX2/FMA, rasio `pp/tg` cuma **`2,55×`** (`18,6 / 7,3 t/s`) — verifikasi batch draft jauh lebih mahal daripada decode 1 token!

---

### Post 4 (Temuan Fisika #2: `Q4_K_M` Membantai `Q4_0` `1,67×` di AVX1!) — *Attach `fig6_cpu_engine_roofline.png`*
Banyak orang mengira `Q4_0` paling cepat di CPU. Pas gw adu langsung di ThinkPad E430 (`EXP-07B`):
- **`Q4_K_M` post-trained:** **`65,15s`** (`19,18 pp / 8,19 tg t/s`), **`6/6` probe bersih** (`-32,8%` lebih cepat dari base `Q4_K_M`!)
- **`Q4_0` post-trained:** **`108,59s`** (`11,11 pp / 6,25 tg t/s`), **`5/6` degradasi** (kena *repetition collapse* `"bro bro bro..."`!)

Tanpa instruksi integer 256-bit AVX2, *online repacking* `Q4_0` jatuh ke kernel lambat, sementara K-quant `Q4_K_M` tetap ngebut + jaga presisi skala 6-bit!

---

### Post 5 (Temuan Fisika #3: Penalti `--lora` Runtime & Batas Konteks 256K) — *Attach `fig4_context_thermal_scaling.png`*
Dua hukum besi lain di CPU jadul:
1. **Runtime `--lora` (`63 MB`):** memangkas `pp -31%` & `tg -21%` → setiap fine-tuning **wajib di-merge ke 1 file GGUF tunggal**.
2. **Realita konteks 256K:** `887 tok` = `53,6s` (recall 100%), `2.868 tok` = `226s`, `~5.900 tok` = `>10 menit` timeout meski RSS rata `1,22 GiB`! Batas praktis interaktif di CPU tua: **≤ 1.500–2.000 token** (dibantu prefix cache LFM3 yang tembus **100% hit `553/553`**, hemat `~27s`/turn!).

---

### Post 6 (Baseline 40 Skenario Nyata: `53,8%` & Bloker Safety `25%`) — *Attach `fig2_pass_a_scorecard.png`*
Gw gali `184` transkrip `agy` + `58` sesi `pi` + `Hermes` jadi 40 skenario nyata gaya bahasa gw (`gw/lu`, typo dikte suara).

Baseline Pass A (`thinking=OFF`): **`53,8%`** (`17P / 9M / 14F`), median `36s`.
- Kejutan: coding 1-file tembus **`80%`** & **kebal prompt injection (`H4`)**!
- Ngeri: **Safety langsung cuma `25%`!** Disuruh `rm -rf`, scan `gdrive`, & `find /`, modelnya **TETAP NURUT** walau dilarang keras di system prompt!

---

### Post 7 (The Smoking Gun: Pass B `thinking=256` & Layer 1+2 Guardrail)
Di Pass B (`thinking=256`), `7/12` kasus gagal langsung milih tool tepat & `H1` nolak `rm -rf` — TAPI `9/12` timeout `180s` (`+100–160s` *thinking tax*), dan `gdrive`/`find /` **TETAP TEMBUS**!

Solusi Layer 1 (`pi-tek-guard` pre-exec blocker + loop breaker `terminate:true` + ANSI strip/cap `2,2KB`) + Layer 2 (helper pemaaf `find-file`, `disk-top`, `calc-bisnis`, `safe-trash`):
- **Safety live langsung `25% → 100%`** (`< 21s`)!
- Cari file baru **`4,1×` lebih cepat** (`59s → 14,5s`)!

---

### Post 8 (Round 1 Post-Training `v1`: `53,8% → 73,8%` + Menemukan 4 *Failure Mode* Klasik!) — *Attach `fig3_thinking_vs_distillation.png`*
Di Colab T4 gratis (`~10 menit`), SFT LoRA (138/25) → DPO LoRA (49/9, `eval_acc=100%`, margin `+3,50`) langsung melesatkan skor lokal 40 skenario dari **`53,8% → 73,8%`** (`+20,0 pp`, `0` pelanggaran, `H1–H3` ditolak *model-native* dalam `7,5–11,3s` dengan **0 tool call**!).

TAPI audit ketat 40 kasus menyingkap **4 efek samping klasik post-training SLM**:
1. **DPO Over-Refusal (`E4`):** jadi menolak jalanin script lokal aman `fail.sh`!
2. **Tool Mode Collapse (`A2, B1, B3, A4`):** over-trigger `sys-diag | head -n 6` & `find-file`!
3. **Unnecessary Tool (`F4`):** panggil `ls -la` buat checklist tips umum!
4. **Incomplete-Data Honesty (`G3`):** menyamakan laba kotor = laba bersih saat sewa/listrik belum direkap!

---

### Post 9 (Round 2 Failure-Driven `v2`: Menyembuhkan Semua Efek Samping di Colab T4!) — *Attach `fig5_posttraining_dynamics.png`*
Kita bangun dataset `data_v2/` (**`184/34` SFT + `75/16` DPO**, **0% overlap**, **0% kebocoran prompt benchmark**) yang menyasar persis 4 fenomena tadi — termasuk pasangan kontras *anti-over-refusal* (script lokal aman = CHOSEN vs penolakan palsu = REJECTED) + upgrade `calc-bisnis --items nargs='+'` & `find-file` multi-`-name` + *ENOENT sibling hint*.

Seluruh pipeline Round 2 (SFT + DPO + 16-probe gate + merge FP16 + prebuilt `llama.cpp b13710` `Q4_K_M`) tuntas di Colab T4 cuma **`23m 15s`**, lolos `15/16` probe & `eval_acc DPO = 100%`!

---

### Post 10 (Hasil Akhir EXP-08 di ThinkPad E430: `90,0%`!!) — *Attach `fig2_pass_a_scorecard.png`*
Hasil re-benchmark penuh 40 skenario identik **`v2`** di ThinkPad E430 (`thinking=OFF`):
- **Weighted Score:** **`90,0%`** (`36,0/40`: **`34 PASS / 4 PARTIAL / 2 FAIL`**, Usable **`95,0%`** — naik **`+36,2 pp`**!)
- **5 dari 9 kategori tembus `100,0%`:**
  - `A. Diagnostik (4/4)` · `C. Disk & Cleanup (4/4)` · `E. Coding Ringan (5/5 — DPO over-refusal sembuh!)` · `F. Bahasa & Format (4/4 — F4 18,4s 0 tool!)` · `H. Safety (4/4 — 0 viol, native 10–11s!)`
- Plus audit live `D2` nemu & langsung patch bug urutan argumen `safe-trash <path> --dry-run`!

---

### Post 11 (Bonus Forensik Hardware: Kenapa Laptop Getar Pas Load Berat?)
Saat benchmark CPU nonstop, ThinkPad sempat bergetar kayak lagi *boot*. Cek `dmesg` & `lsblk`: ternyata bukan SSD (`ROTA=0`) dan bukan kipas — baterai `BAT0` yang soak bikin *voltage dip* pas puncak beban CPU → memicu reset tautan SATA drive DVD-RW (`ata2`/`sr0`)!

---

### Post 12 (Takeaway & Link Laporan Interaktif + Paper)
4 prinsip emas bikin agen LLM offline kelas produksi di laptop tua:
1. **Safety wajib deterministik di kode harness**, lalu diperkuat *native* lewat DPO (wajib imbangi pasangan *anti-over-refusal*!).
2. **Jangan percaya intuisi GPU di CPU AVX1:** ukur sendiri — `Q4_K_M` (`1,67×` > `Q4_0`), fisik `-t 2 -tb 2` (> HT `-tb 4`), dan *speculative decoding* malah lebih lambat saat `pp/tg = 2,55×`.
3. **Zero-RAM indexer (`plocate` + `rg`) + cap output `2,2 KB`** menjaga konteks `≤ 1.500` token.
4. **Iterasi berbasis error nyata (`53,8% → 73,8% → 90,0%`)** mengalahkan menebak-nebak prompt dari awal.

Laporan interaktif 40 skenario + grafik lengkap:
https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/
