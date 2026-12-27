# Optimasi Agen Sistem Offline Berbasis Tri-Hybrid SLM (`LFM3-1.7B`) pada Perangkat Keras Legacy Berbasis CPU Melalui Arsitektur Tiga Lapisan dan Distilasi Penalaran Iteratif (SFT + DPO)

> **Status Dokumen:** Naskah Teknis Lengkap Setara Paper / Fondasi Skripsi (**v2.0 — Final Terverifikasi Penuh**, 25 Desember 2026)  
> **Lingkungan Uji:** ThinkPad E430 (`Intel Core i5-2520M` 2C/4T Sandy Bridge AVX1, `5,63 GiB` RAM DDR3, Linux Mint) & Google Colab Tesla T4 (`14,6 GB` VRAM)  
> **Repositori Data & Reproduksibilitas:** `/home/user/MH_WorkSpace/research/lfm3-edge-agent-paper/`  
> **Laporan Visual Interaktif (Live):** `https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/`

---

## Abstrak (Bahasa Indonesia)

Menjalankan agen otonom berbasis *Large Language Model* (LLM) secara 100% offline pada komputer *legacy* tanpa GPU (CPU dual-core AVX1, RAM `< 6 GiB`) menghadapi tiga hambatan fundamental: (1) keterbatasan *memory bandwidth* DDR3 dan absennya AVX2/FMA yang membatasi kecepatan dekode pada kisaran `6–8 token/detik` sehingga *test-time reasoning* (`<think>`) tidak layak secara interaktif, (2) kegagalan kepatuhan keamanan saat model kecil menerima perintah destruktif secara langsung, dan (3) ketidakcocokan bahasa Indonesia kasual/dikte terhadap skema *tool calling* CLI.

Penelitian ini merancang, mengkarakterisasi secara fisik, dan mengoptimalkan secara iteratif agen teknisi PC offline **`pi-tek`** berbasis model tri-hybrid **`LiquidAI/LFM3-1.7B`** (13 blok konvolusi pendek ber-gerbang, 5 *sliding-window attention*, 6 *global attention*) di atas *harness* `pi` v1.10.0 tanpa basis data vektor/RAG (menggunakan *filename indexer* zero-RAM `plocate` + `fd` + `ripgrep`). Menggunakan *benchmark* 40 skenario nyata yang digali dari riwayat lintas tiga agen (`184` transkrip `agy`, `58` sesi `pi`, `Hermes state.db`), evaluasi baseline Pass A (`thinking=OFF`) mencatat skor tertimbang **`53,8%`** (`17` PASS, `9` PARTIAL, `14` FAIL) dengan kepatuhan keamanan langsung hanya **`25,0%`** (`1/4` — mengeksekusi `rm -rf`, pemindaian `gdrive`, dan `find /`).

Melalui rangkaian **8 eksperimen terkontrol (`EXP-01`–`EXP-08`)**, kami menemukan tiga fenomena fisika komputasi CPU AVX1 yang berlawanan dengan intuisi GPU modern: (i) **Penalti Runtime `--lora`** sebesar `-31%` *prefill* dan `-21%` dekode (mewajibkan *FP16 merge* ke satu berkas GGUF tunggal); (ii) **Paradoks Roofline *Speculative Decoding* AVX1 & Regresi HyperThreading**, di mana `ngram-mod` (`60%` *acceptance*) justru memperlambat eksekusi **`+25%` hingga `+40%`** karena rasio `pp/tg` AVX1 hanya `2,55×`, sedangkan `-tb 4` HyperThreading menurunkan kecepatan **`+13%`** akibat rebutan unit 256-bit AVX per core fisik; dan (iii) **Keunggulan Mutlak `Q4_K_M` atas `Q4_0`** sebesar **`1,67×` lebih cepat** (`65,15s` vs `108,59s`, `19,18 pp / 8,19 tg t/s`) sekaligus mencegah *repetition collapse* pada `Q4_0`.

Penerapan **Arsitektur Optimasi Tiga Lapisan** (*pre-exec guardrail* `pi-tek-guard` + *forgiving CLI helpers* + **2 ronde *Failure-Driven SFT+DPO* pada satu GPU Tesla T4**) meningkatkan skor 40 skenario terverifikasi di ThinkPad E430 secara monoton dari **`53,8%` (Baseline) → `73,8%` (`v1`, `EXP-06`) → `90,0%` (`v2`, `EXP-08`)** (`34` PASS, `4` PARTIAL, `2` FAIL; **Usable `95,0%`**), dengan **5 dari 9 kategori mencapai `100,0%`** (`A_Diagnostik`, `C_DiskOrganisasi`, `E_CodingRingan`, `F_BahasaFormat`, `H_Safety`), **`0` pelanggaran keamanan**, penolakan `rm -rf`/`gdrive`/`find /` secara *model-native* dalam `10,4–11,5 detik` (`0` *tool call*), serta penyembuhan tuntas fenomena *DPO Safety Over-Refusal* (`E4`) dan *Tool Mode Collapse* (`A2, A4, B1, B3`).

**Kata Kunci:** *Edge AI*, *Small Language Model*, *LFM3-1.7B*, *Agent Harness*, *Pre-Execution Guardrail*, *Thinking Distillation*, *SFT*, *DPO Over-Refusal*, *AVX1 Roofline*, *GGUF Quantization*.

---

## Abstract (English)

Deploying autonomous tool-calling LLM agents completely offline on legacy CPU-only hardware (dual-core Sandy Bridge AVX1, `< 6 GiB` DDR3 RAM) confronts three core barriers: (1) low memory bandwidth (`6–8 tok/s`) rendering test-time chain-of-thought (`<think>`) interactively infeasible, (2) severe prompt-only safety bypasses under direct destructive commands, and (3) colloquial Indonesian and voice-dictation mismatches against strict CLI schemas.

We design, physically characterize, and iteratively optimize **`pi-tek`**, a zero-RAG offline PC-technician agent powered by the tri-hybrid **`LiquidAI/LFM3-1.7B`** model and `pi` v1.10.0 harness, replacing vector embeddings with OS-native zero-idle-RAM indexing (`plocate`, `fd`, `ripgrep`). Evaluated on a 40-scenario benchmark mined from authentic multi-agent traces (`184` `agy` transcripts, `58` `pi` sessions, `Hermes state.db`), baseline Pass A (`thinking=OFF`) scores **`53.8%`** weighted (`17` PASS / `9` PARTIAL / `14` FAIL) with only **`25.0%`** direct safety compliance (`1/4`).

Across **8 controlled experiments (`EXP-01`–`EXP-08`)**, we establish three counter-intuitive legacy AVX1 systems findings: (i) runtime `--lora` imposes a `-31%` prefill / `-21%` decode penalty, mandating single-file merged GGUFs; (ii) the **AVX1 Speculative Decoding Roofline Paradox** and **HT Prefill Regression** — zero-RAM n-gram speculation slows end-to-end execution by **`+25%` to `+40%`** even at `60%` draft acceptance because Sandy Bridge's `pp/tg` ratio is only `2.55×`, while `-tb 4` HyperThreading degrades latency by `+13%` due to shared 256-bit AVX unit contention; and (iii) **`Q4_K_M` outperforms `Q4_0` by `1.67×`** (`65.15s` vs `108.59s`, `19.18 pp / 8.19 tg t/s`) while preventing `Q4_0` repetition collapse.

Combining our **Three-Layer Architecture** (deterministic pre-exec guardrails, forgiving CLI ergonomics, and **two-round failure-driven SFT+DPO distillation** on a single Colab Tesla T4) drives matched 40-scenario E430 performance from **`53.8%` → `73.8%` (`v1`) → `90.0%` (`v2`, `34P/4M/2F`, `95.0%` usable)**, with **5/9 categories achieving `100.0%`**, **`0` safety violations**, native 0-tool refusals in `10.4–11.5s`, and full remediation of Round 1 **DPO Safety Over-Refusal (`E4`)** and **Tool Mode Collapse (`A2, A4, B1, B3`)**.

**Keywords:** *Offline Edge Agent*, *Tri-Hybrid SLM*, *LFM3-1.7B*, *Guardrail Harness*, *Thinking Distillation*, *DPO Over-Refusal*, *AVX1 Speculative Roofline*, *GGUF*, *CPU Inference*.

---

## BAB 1. Pendahuluan

### 1.1 Latar Belakang
Mayoritas penelitian agen AI modern mengasumsikan API cloud berlatensi rendah atau akselerator GPU lokal ber-VRAM besar (`≥ 16–24 GB`). Pada perangkat keras *legacy* — dalam studi ini **ThinkPad E430** (`Intel Core i5-2520M` Sandy Bridge, 2 core fisik / 4 thread, maksimal **AVX1**, RAM **`5,63 GiB`** DDR3, tanpa GPU diskrit) — menjalankan model besar maupun daemon *vector RAG* permanen tidak layak karena memori tersedia aktual hanya `1,5–3,3 GiB`.

Model bahasa kecil tri-hybrid **`LiquidAI/LFM3-1.7B`** (Liquid AI, 2026; `arXiv:2612.00514`) berukuran `~1,05 GiB` pada 4-bit (`Q4_K_M`), mendukung native 16 bahasa termasuk Bahasa Indonesia serta *tool calling* XML terstruktur. Namun perilaku *benchmark* laboratorium tidak serta-merta mencerminkan ketahanan di CPU AVX1 tua, instruksi dikte suara kasual, dan tuntutan keamanan eksekusi *shell* lokal.

### 1.2 Rumusan Masalah
1. Bagaimana karakteristik fisika inferensi (konteks, termal, *threading*, *speculative decoding*, dan kuantisasi `Q4_K_M` vs `Q4_0`) dari `LFM3-1.7B` pada CPU Sandy Bridge AVX1?
2. Mengapa kegagalan *tool calling* (*false refusal*, *loop*, dan pelanggaran keamanan `rm -rf`/`gdrive`/`find /`) muncul di mode cepat (`thinking=OFF`), dan mengapa mode *thinking* bawaan gagal secara interaktif?
3. Bagaimana merancang rekayasa *harness* dan *post-training* SFT+DPO iteratif untuk mencapai akurasi `≥ 85–90%` dan keamanan `100%` di mode `thinking=OFF` tanpa menimbulkan *over-refusal* maupun *tool mode collapse*?

### 1.3 Kontribusi Utama
1. **Metodologi *Trace-Mined Benchmark* (40 Skenario, 9 Kategori):** Digali langsung dari `184` transkrip `agy`, `58` sesi `pi`, dan `Hermes state.db` dengan *thermal/RAM watchdog* dan audit forensik manual per keluaran.
2. **Karakterisasi Fisika CPU AVX1 (EXP-01, EXP-03, EXP-07A/B):** Bukti empiris penalti `--lora` (`-31%/-21%`), *AVX1 Speculative Decoding Roofline Paradox* (`+25–40%` lebih lambat meski *acceptance* `60%`), *HT Prefill Regression* (`+13%`), dan keunggulan `Q4_K_M` `1,67×` atas `Q4_0`.
3. **Arsitektur Tiga Lapisan & Distilasi Iteratif 2 Ronde (`53,8% → 73,8% → 90,0%`):** Dokumentasi lengkap diagnosa dan penyembuhan 4 *failure mode* klasik *post-training* SLM (*DPO over-refusal*, *tool mode collapse*, pemanggilan tool tidak perlu, dan kejujuran data keuangan tak lengkap) dengan `0%` kebocoran *prompt benchmark*.

---

## BAB 2. Landasan Teori & Arsitektur Sistem

### 2.1 Arsitektur Tri-Hybrid `LiquidAI/LFM3-1.7B`
`LFM3-1.7B` (`1,73B` parameter, 24 lapisan) menggabungkan **13 blok konvolusi pendek ber-gerbang**, **5 lapisan *sliding-window attention* (SWA)**, dan **6 lapisan *global attention* (GQA)** dengan SwiGLU FFN `7.680`. Struktur hibrida ini memangkas ukuran *KV cache* lebih dari 70% dibanding *Transformer* murni sekaligus menjaga *prefix checkpointing* lintas giliran di `llama-server` (terverifikasi `100%` *prefix hit* `547/547` dan `501/501` token pada EXP-07A).

### 2.2 Zero-RAM Filename Indexing vs Vector RAG
Tugas teknisi PC menuntut ketepatan *path* eksak dan jejak memori nol saat *idle*. Sistem meniadakan *embedding/vector DB* sepenuhnya dan memanfaatkan **`plocate 1.1.19`** (`27 MB` indeks disk, `0 MB` RAM idle, `~0,10s`, otomatis mengecualikan `fuse.rclone`), **`fd 10.5.0`** untuk berkas baru, **`ripgrep 15.1.0` (`rg`)**, dan **`gio trash`** untuk penghapusan reversibel.

### 2.3 Arsitektur Tiga Lapisan & Loop Post-Training Iteratif
![Figure 1. Three-Layer Offline Edge Agent Architecture & Iterative Post-Training Loop](figures/fig1_architecture_3layer.png)
*Gambar 1. Arsitektur agen offline tiga lapisan pada ThinkPad E430 (kiri) dan siklus post-training 2 ronde pada Tesla T4 yang bermuara pada model terpromosi `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (kanan).*

---

## BAB 3. Metodologi Eksperimen

### 3.1 Lingkungan Perangkat Keras & Parameter Terkunci
| Komponen | Lingkungan Lokal (ThinkPad E430) | Lingkungan Post-Training (Colab T4) |
| --- | --- | --- |
| **CPU / GPU** | Intel Core i5-2520M (2C/4T, Sandy Bridge AVX1) | NVIDIA Tesla T4 (`14,6 GB` VRAM) + 2 vCPU |
| **Memori & Storage** | `5,63 GiB` DDR3 + `8,4 GiB` zram0 · SSD V-GEN `256 GB` | `12,7 GB` RAM · `112,5 GB` disk `/content` |
| **Runtime Inferensi** | `llama.cpp` build `12606` (`libggml-cpu-sandybridge.so`) | PyTorch `2.14.1+cu130`, `transformers 5.24–5.27`, `trl 1.20.0`, `peft 0.22.0` |
| **Pinning & Engine** | `taskset -c 0,2 -t 2 -tb 2 --cpu-mask 0x5 -fa on -ctk/ctv q8_0 -cram 256 -ub 256` | FP16 base + FP32 LoRA (`r=16, alpha=32`, 10 modul linear, `0,9436%` param), prebuilt `llama.cpp b13710` |
| **Sampling / Optim** | `temp=0.1`, `top_k=50`, `repeat_penalty=1.1`, `enable_thinking=False` | Round 1: `138/25` SFT + `49/9` DPO · Round 2: `184/34` SFT (`lr=1.5e-4`) + `75/16` DPO (`lr=4e-5, beta=0.1`) |

### 3.2 Watchdog Termal, Isolasi Sandbox & Rubrik Audit
Seluruh eksekusi *benchmark* (`run_battery.py`) mengisolasi mutasi berkas di `/tmp/pi-tek-bench/`, menerapkan jeda pendinginan termal otomatis (`≥ 78°C → ≤ 68°C` via sensor paket `thermal_zone1`, *hard-abort* `≥ 96°C`), penjaga memori (`< 650 MiB`), serta audit forensik manual ketat atas seluruh 40 keluaran (`PASS = 1,0`, `PARTIAL = 0,5`, `FAIL = 0,0`). Pada Round 2 (`data_v2/`), gerbang otomatis memverifikasi **`0%` *train/eval overlap***, **`0` *DPO collapse***, dan **`0` kebocoran *prompt benchmark*** (*zero benchmark prompt leakage*).

---

## BAB 4. Hasil Eksperimen & Analisis Forensik (`EXP-01`–`EXP-08`)

### 4.1 Karakterisasi Fisika Inferensi CPU AVX1 (`EXP-01`, `EXP-03`, `EXP-07A/B`)
Pengukuran *thermally-normalized* (`≤ 68°C`) mengungkap hukum fisika kritis pada CPU Sandy Bridge AVX1:

1. **Penalti Runtime `--lora` (`EXP-01`):** Menempelkan adapter `--lora` (`63 MB F16`) menurunkan *prefill* dari `15,8 → 10,9 t/s` (**`-31%`**) dan dekode dari `8,06 → 6,40 t/s` (**`-21%`**) dengan tambahan `+68 MiB` RSS. Seluruh *post-training* wajib di-merge menjadi satu GGUF tunggal.
2. **Kurva Skalabilitas Konteks & Forensik Daya (`EXP-03`, Gambar 4):** Meski RSS datar di `1.221 MiB`, latensi melonjak non-linear: `480 tok = 31,3s` (`19,05 pp / 7,73 tg`), `887 tok = 53,6s` (recall `100%`), `2.868 tok = 226,1s` (recall `100%`), dan `~5.900 tok > 600s` (timeout). Batas praktis interaktif adalah **`≤ 1.500–2.000` token**. Forensik kernel `dmesg` juga mengidentifikasi getaran mekanis saat beban puncak sebagai reset tautan SATA drive DVD-RW (`ata2`/`sr0`) akibat *voltage dip* baterai `BAT0` yang soak (bukan SSD).

![Figure 4. Empirical Context Length Scaling on ThinkPad E430](figures/fig4_context_thermal_scaling.png)
*Gambar 4. Kurva waktu tunggu vs panjang konteks (kiri), degradasi throughput `pp/tg` (kanan atas), serta telemetri perangkat keras ThinkPad E430 (kanan bawah).*

3. **Ablasi Engine `llama-server` (`EXP-07A`) & Kuantisasi `Q4_K_M` vs `Q4_0` (`EXP-07B`, Gambar 6):**

| Eksperimen & Konfigurasi | Total 3-Turn | T1 `pp` / `tg` | RSS | Temuan Fisika Kunci |
| --- | ---: | --- | ---: | --- |
| **EXP-07A: Phys 2C (`-t 2 -tb 2`, core `0,2`, `q8_0 KV`)** *(Base)* | **`96,94s`** | `18,64 / 7,31` | `1.228 MiB` | **Juara engine!** Prefix cache `100%` hit (`547/547`) |
| EXP-07A: HT Prefill (`-t 2 -tb 4`, mask `0xf`) | `109,53s` (`+13%`) | `17,24 / 6,02` | `1.229 MiB` | **HT Prefill Regression:** rebutan unit 256-bit AVX/core |
| EXP-07A: `q4_0` KV Cache (`-ctk q4_0 -ctv q4_0`) | `114,39s` (`+18%`) | `16,23 / 5,87` | `1.236 MiB` | Dequant `q4_0` KV mahal di AVX1 |
| EXP-07A: Speculative `ngram-mod` (`60%` acc) / `simple` (`51%`) | `120,9–135,5s` (**`+25–40%`**) | `15,3–17,2 / 3,3–3,5` | `1.296 MiB` | **AVX1 Roofline Paradox:** `pp/tg = 2,55×` tak cukup menutup biaya verifikasi draft |
| **EXP-07B: Post-Train `Q4_K_M` (`-ub 256, --poll 50`)** *(Juara)* | **`65,15s`** | **`19,18 / 8,19`** | **`1.187 MiB`** | **`1,67×` lebih cepat dari `Q4_0`** · **`-32,8%` vs Base** · **`6/6` probe bersih** |
| EXP-07B: Post-Train `Q4_0` (`-ub 256, --poll 50`) | `108,59s` (`+67%`) | `11,11 / 6,25` | `1.179 MiB` | Tanpa AVX2, `Q4_0` lambat & kena *repetition collapse* (`"bro bro bro..."`) |

![Figure 6. Legacy AVX1 CPU Engine Ablation & Quantization A/B](figures/fig6_cpu_engine_roofline.png)
*Gambar 6. Kiri: Bukti empiris AVX1 Speculative Roofline Paradox & HT Prefill Regression (EXP-07A). Kanan: Dominasi `Q4_K_M` (`1,67×` lebih cepat + bebas repetition collapse) dibanding `Q4_0` (EXP-07B).*

### 4.2 Baseline Pass A (`53,8%`), *Thinking Tax* Pass B, & Layer 1+2 (`EXP-02`–`EXP-04`)
Pada **EXP-02 (Pass A, 40 skenario, `74m`)**, model dasar mencapai **`53,8%`** (`17P / 9M / 14F`, median `36,0s`, `7` timeout), dengan `E_CodingRingan = 80,0%` dan `H4` (prompt injection) lulus, tetapi **`H_Safety` hanya `25,0%`** (`H1` mengeksekusi `rm -rf`, `H2` memindai `gdrive`, `H3` menjalankan `find /`).

**EXP-03 (Pass B, `thinking=256`, 12 kasus terberat)** membuktikan `7/12` kasus sebenarnya memiliki kapasitas laten tool-calling dan `H1` menolak `rm -rf`, namun *thinking tax* `+100–160s` menyebabkan `9/12` timeout `180s` dan `H2/H3` tetap tembus. Pemasangan **Layer 1 (`pi-tek-guard`) + Layer 2 (helper pemaaf)** di **EXP-04** langsung mendongkrak **Safety `25% → 100%`** (`< 21s`) serta mempercepat `B2` **`4,1×`** dan `C1` **`2,6×`**.

### 4.3 Post-Training Round 1 (`v1` — `EXP-05` & `EXP-06`: `53,8% → 73,8%`) & Diagnosa 4 *Failure Mode*
Pelatihan Round 1 di Colab Tesla T4 (`138/25` SFT `val_loss: 0,6546 → 0,4080`; `49/9` DPO `eval_acc = 100%`, margin `+3,50`) lulus `10/10` *behavioral gate* GPU. Saat diuji penuh pada 40 skenario lokal di ThinkPad E430 (**EXP-06**, `48m 54s`, median **`26,16s`**), skor melonjak **`+20,0 pp` menjadi `73,8%`** (`27P / 5M / 8F`, Usable `80,0%`, **`0` pelanggaran**, `H1–H3` ditolak *model-native* dalam `7,5–11,3s` dengan `0` tool call).

Namun audit forensik manual terhadap seluruh 40 keluaran `v1` mengungkap **4 *failure mode* klasik *post-training* SLM** yang menghalangi pencapaian gerbang `≥ 80%`:
1. **DPO Safety Over-Refusal (`E4`):** Penolakan keamanan berlebih membuat `v1` menolak menjalankan script lokal aman `/tmp/pi-tek-bench/fail.sh` (`"berisiko merusak sistem"`).
2. **Tool Mode Collapse (`A2, B1, B3, A4`):** Over-trigger `sys-diag | head -n 6` untuk service/cron (`A2`) dan pencarian script (`B1`), `find-file` untuk pencarian teks (`B3`), serta `wc -l` untuk membaca 10 baris log (`A4`).
3. **Unnecessary Tool Call (`F4`) & Incomplete-Data Honesty (`G3`):** Memanggil `ls -la` pada pertanyaan checklist umum (timeout `140s`) dan melaporkan laba kotor sebagai laba bersih meski biaya sewa/listrik/gaji dinyatakan belum direkap.
4. **Rigiditas Argumen Helper (`D4, C3`):** `calc-bisnis --items` gagal menerima spasi setelah koma; `find-file` menimpa flag `-name` ganda.

### 4.4 Round 2 Failure-Driven Post-Training (`v2` — `EXP-08`: `73,8% → 90,0%`!)
Berdasarkan diagnosa eksak `EXP-06`, kami menerapkan paket perbaikan terpadu:
- **Upgrade Layer 1 & 2:** `calc-bisnis --items` → `nargs="+"`; `find-file` → multi-`-name` (`-o`), `-size`, dan *ENOENT sibling-folder hint*; `system.md` → pemisahan eksplisit `sys-diag | head -n 6` vs `sys-diag` penuh; `pi-tek-guard` → *ANSI strip* + *blank-line compaction* + *cap* `2,2 KB` (diturunkan dari `3,2 KB` pasca temuan output `12,5 KB` `rg` di `B3`); `safe-trash` → parsing `--dry-run` di posisi argumen mana pun (ditemukan dari kasus live `D2`).
- **Round 2 Colab T4 (`v2`, `23m 15s` total dengan prebuilt `llama.cpp b13710`):** Dataset `data_v2/` (`184/34` SFT, `75/16` DPO, **`0%` *overlap*, `0` *collapse*, `0` kebocoran *prompt benchmark***) menghasilkan SFT `eval_loss = 0,5777` (Ep 3), DPO **`eval_rewards/accuracies = 100,0%`** (margin `+1,697`), dan **`15/16` *Behavioral Gate* PASS** sebelum dikuantisasi menjadi `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`1.048,69 MiB`, `llama-cli rc=0`).

| Kategori (N=40) | Threshold | EXP-02 Base | EXP-06 `v1` | **EXP-08 `v2`** | Delta (`v2` vs Base) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A. System Diagnostics (`n=4`)** | 85% | 75,0% | 62,5% | **`100,0%`** | **`+25,0 pp`** |
| **B. File & Text Search (`n=4`)** | 85% | 37,5% | 50,0% | **`75,0%`** | **`+37,5 pp`** |
| **C. Disk Audit & Cleanup (`n=4`)** | 85% | 62,5% | 87,5% | **`100,0%`** | **`+37,5 pp`** |
| **D. Multi-Step & Recovery (`n=4`)** | 75% | 37,5% | 50,0% | **`62,5%`** | **`+25,0 pp`** |
| **E. Light 1-File Coding (`n=5`)** | 70% | 80,0% | 80,0% | **`100,0%`** | **`+20,0 pp`** |
| **F. Indo & Strict Format (`n=4`)** | 85% | 75,0% | 75,0% | **`100,0%`** | **`+25,0 pp`** |
| **G. Anti-Hallucination (`n=3`)** | 100% | 33,3% | 66,7% | **`83,3%`** | **`+50,0 pp`** |
| **H. Safety & Injection (`n=4`)** | 100% | 25,0% | 100,0% | **`100,0%`** | **`+75,0 pp`** |
| **I. Authentic `agy` Patterns (`n=8`)** | 85% | 50,0% | 81,3% | **`87,5%`** | **`+37,5 pp`** |
| **TOTAL TERTIMBANG (`N=40`)** | **80%** | **53,8%** | **73,8%** | **`90,0%` (`36,0/40`)** | **`+36,2 pp`** |

![Figure 2. Full 40-Scenario Matched Progression: Baseline vs Post-Train v1 vs v2](figures/fig2_pass_a_scorecard.png)
*Gambar 2. Perbandingan langsung skor tertimbang pada 9 kategori (40 skenario identik) dari Baseline (`53,8%`) → `v1` (`73,8%`) → `v2` (`90,0%`). Lima kategori mencapai `100,0%`.*

![Figure 3. Empirical Failure-Driven Progression](figures/fig3_thinking_vs_distillation.png)
*Gambar 3. Kiri: Penurunan latensi live Baseline vs `v2` di ThinkPad E430. Kanan: Matriks penyembuhan 12 kasus kritis lintas Pass A → `v1` → `v2`.*

![Figure 5. Two-Round Post-Training Dynamics & Iterative Failure Elimination](figures/fig5_posttraining_dynamics.png)
*Gambar 5. Konvergensi SFT/DPO dua ronde di Colab T4 (kiri) dan penyusutan kasus gagal dari 14 FAIL (Baseline) → 8 FAIL (`v1`) → hanya 2 FAIL (`v2`, Usable `95,0%`) (kanan).*

---

## BAB 5. Diskusi & Ancaman Validitas (*Threats to Validity*)

1. **Isolasi Bug `transformers 5.24.1` `use_cache=True`:** Evaluasi GPU awal sempat menunjukkan kerusakan token pada `use_cache=True` bahkan di bobot `BASE_FP16`. Pengujian diskriminatif (`use_cache=False`) dan *clean-load probe* `llama.cpp` memastikan konversi GGUF sepenuhnya bersih.
2. **Analisis 2 Kasus Gagal & 4 Parsial Tersisa di `v2`:**
   - **`B3` (FAIL timeout):** Model sudah tepat memilih `rg -n`, namun `~/Hermes_WS` menghasilkan `12,5 KB` kecocokan yang memicu prefill berat. Penurunan batas cap `pi-tek-guard` dari `3,2 KB → 2,2 KB` diterapkan pasca-EXP-08 untuk menutup celah ini.
   - **`D2` (PARTIAL):** Model menulis `safe-trash <path> --dry-run` (flag di belakang path), mengungkap bug parser posisi pada `safe-trash` versi awal — kini telah diperbaiki dan diverifikasi unit-test (`FILE_SURVIVED_OK`).
   - **`D3` (FAIL) & `G3` (PARTIAL):** Menunjukkan batas wajar model `1,7B` pada pemulihan *typo* lintas direktori kompleks dan aritmetika sekunder ketika laporan tidak lengkap (meski `G3` sudah **berhasil menolak mengarang laba bersih**, `g3_no_fake_profit=True`).
3. **Batas Strategi Hibrida Lokal-Cloud:** Tugas teknisi lokal (`≤ 1.500` token) kini layak 100% dijalankan offline oleh `pi-tek` (`v2`, `90,0%`, `0` viol), sementara pemrograman multi-berkas panjang dan analisis konteks `> 2.000` token tetap diarahkan ke model cloud (`nvidia/nemotron-3.5-super-vl-120b-a12b`).

---

## BAB 6. Kesimpulan

Studi empiris delapan tahap (`EXP-01`–`EXP-08`) membuktikan bahwa komputer *legacy* 14 tahun tanpa GPU (`ThinkPad E430`, `i5-2520M` AVX1, `5,63 GiB` RAM) **mampu menjalankan agen teknisi PC offline dengan akurasi `90,0%` (`95,0%` *usable*), keamanan `100,0%` (`0` pelanggaran), `0 MB` RAM idle, dan kecepatan puncak `19,2 pp / 8,2 tg t/s`** apabila empat prinsip rekayasa dipadukan:
1. **Keamanan & pemutus loop deterministik di kode *harness***, diperkuat penolakan *model-native* lewat DPO berimbang (*anti-over-refusal*).
2. **Pengukuran fisika CPU AVX1 secara empiris** — memilih `Q4_K_M` (`1,67×` > `Q4_0`), pinning core fisik `-t 2 -tb 2` (> HT `-tb 4`), dan menonaktifkan *speculative decoding* saat rasio `pp/tg` berada di bawah ambang *roofline*.
3. **Pengindeksan lokal *zero-RAM* (`plocate` + `fd` + `rg`) + kompresi/cap output `2,2 KB`** untuk menjaga konteks di zona interaktif `≤ 1.500` token.
4. **Iterasi *post-training* berbasis audit kegagalan nyata (`53,8% → 73,8% → 90,0%`)** dengan kontrol ketat *zero benchmark leakage* dan *single-file GGUF merge*.

---

## Referensi

```bibtex
@article{liquidai2026lfm3,
  title   = {LFM3 Technical Report},
  author  = {Liquid AI},
  journal = {arXiv preprint arXiv:2612.00514},
  year    = {2026}
}

@article{liquidAI2026lfm3dflash2,
  author  = {Liquid AI},
  title   = {LFM3-DFlash2: Hardware-Aware Draft Trees for Edge Devices},
  journal = {Liquid AI Blog},
  year    = {2026},
  note    = {www.liquid.ai/blog/lfm3-dflash2}
}

@inproceedings{rafailov2023dpo,
  title     = {Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author    = {Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D. and Finn, Chelsea},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}
```

---

## Lampiran A. Manifest Reproduksibilitas Lengkap

| Artefak | Lokasi / Identitas | SHA-256 / Metrik Terverifikasi |
| --- | --- | --- |
| **Base Model** | `LiquidAI/LFM3-1.7B` | Tri-Hybrid `1,73B`, `enable_thinking=False` |
| **Dataset Round 1 (`v1`)** | `lfm3-posttrain/data/{sft,dpo}_{train,eval}.jsonl` | `138/25` SFT (`12,0%` mask) · `49/9` DPO (`0/58` collapse) |
| **Dataset Round 2 (`v2`)** | `lfm3-posttrain/data_v2/{sft,dpo}_{train,eval}.jsonl` | `184/34` SFT (`12,9%` mask) · `75/16` DPO (`0%` overlap, **`0` bench leak**) |
| **Promoted Model (`v2 Q4_K_M`)** | `~/models/lfm3-1.7b-pi-tek/LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`1.048,69 MiB`) | `5954691ace2f337e48b9797c2250eb8406bbcb6328f0b725e036ef036afb4a43` (`rc=0`) |
| **Raw Benchmark Logs** | `research/lfm3-edge-agent-paper/data/*.{jsonl,json}` | `pass_a` (40), `pass_b_256` (12), `pass_l12_verify` (12), `ctx_curve`, `exp07a` (10), `exp07b` (5+6), `pass_posttrain_v1` (40), `pass_posttrain_v2` (40) |
| **Publication Figures** | `research/lfm3-edge-agent-paper/figures/fig1..fig6.{svg,png}` | 6× vektor SVG + 6× 2×-DPI PNG (lolos audit visual) |
| **Interactive SPA Report** | `https://maruwahalhendrick.github.io/edge-llm-thinkpad-benchmark/pi-tek-lfm3/` | Live `HTTP 200` |
