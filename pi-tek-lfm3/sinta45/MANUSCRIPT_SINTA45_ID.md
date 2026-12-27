# Optimasi Agen Sistem Offline Berbasis Tri-Hybrid Small Language Model (`LFM3-1.7B`) pada Perangkat Keras Legacy CPU AVX1 melalui Arsitektur Tiga Lapisan dan Distilasi Penalaran Iteratif (SFT + DPO)

**Optimization of an Offline System Agent Powered by a Tri-Hybrid Small Language Model (`LFM3-1.7B`) on Legacy AVX1 CPU Hardware via Three-Layer Harness Architecture and Iterative Reasoning Distillation (SFT + DPO)**

**Maruwahal Hendrick**  
*Independent Edge AI & Systems Research, Sukabumi, Jawa Barat, Indonesia*  
*Target Jurnal: Jurnal Ilmiah Informatika & Ilmu Komputer Terakreditasi Sinta 4–5 (Versi Siap Submisi — 27 Desember 2026)*

---

## Abstrak

Penerapan agen otonom berbasis *Large Language Model* (LLM) secara 100% luring (*offline*) pada perangkat keras *legacy* tanpa akselerator GPU—khususnya komputer berprosesor *dual-core* AVX1 dengan RAM di bawah 6 GiB—menghadapi tiga hambatan utama: keterbatasan *memory bandwidth* DDR3 yang membuat *test-time chain-of-thought* (`<think>`) tidak layak secara interaktif, tingginya tingkat pelanggaran keamanan eksekusi *shell* pada model berukuran kecil, serta ketidakcocokan instruksi Bahasa Indonesia kasual dan dikte suara terhadap skema pemanggilan *tool* CLI. Penelitian ini merancang, mengkarakterisasi secara fisik, dan mengoptimalkan agen teknisi PC luring **`pi-tek`** berbasis model tri-hybrid **`LiquidAI/LFM3-1.7B`** (13 blok konvolusi pendek ber-gerbang, 5 *sliding-window attention*, 6 *global attention*) di atas *harness* `pi` v1.10.0 tanpa basis data vektor (menggunakan pengindeksan *filename* *zero-RAM* `plocate` + `fd` + `ripgrep`). Evaluasi dilakukan melalui rangkaian sembilan eksperimen terkontrol (`EXP-01`–`EXP-09`) pada ThinkPad E430 (`Intel Core i5-2520M` 2C/4T Sandy Bridge AVX1, RAM `5,63 GiB`) menggunakan *benchmark* 40 skenario nyata yang digali dari riwayat lintas agen (`184` transkrip `agy`, `58` sesi `pi`, dan `Hermes state.db`). Hasil karakterisasi fisika CPU AVX1 mengungkap penalti *runtime* `--lora` (`-31%` *prefill*, `-21%` dekode), **Paradoks Roofline *Speculative Decoding* AVX1** (`+25%` hingga `+40%` lebih lambat meski *acceptance* `60%` karena rasio `pp/tg = 2,55×`), **Regresi HyperThreading Prefill** (`-tb 4` lebih lambat `+13%`), serta keunggulan mutlak kuantisasi `Q4_K_M` (`1,67×` lebih cepat daripada `Q4_0` dan bebas *repetition collapse*). Integrasi Arsitektur Tiga Lapisan (*pre-exec guardrail* deterministik, *helper* CLI pemaaf, dan dua ronde *Failure-Driven SFT+DPO* pada satu GPU Tesla T4 tanpa kebocoran *prompt benchmark*) meningkatkan skor tertimbang 40 skenario secara signifikan dari **`53,75%`** (95% CI `[40,00%, 67,50%]`) menjadi **`73,75%`** (`v1`, uji permutasi berpasangan $p = 0,0307$) hingga **`90,00%`** (`v2`, 95% CI `[81,25%, 97,50%]`, *Usable* `95,0%`, uji eksak McNemar PASS `+18/-1`, $p = 7,63 \times 10^{-5}$; permutasi $p = 5,00 \times 10^{-5}$), dengan **`100,0%`** keamanan pada 5/9 kategori, `0` pelanggaran keamanan, serta ketahanan terverifikasi dalam uji stres produksi Telegram 12 menit (`EXP-09`, `0 MB` RAM model saat *idle*).

**Kata Kunci:** *Agen AI Luring*, *Small Language Model*, *LFM3-1.7B*, *Guardrail Pra-Eksekusi*, *SFT*, *DPO Over-Refusal*, *Roofline AVX1*, *Kuantisasi GGUF*, *ThinkPad Legacy*.

---

## Abstract

Deploying autonomous tool-calling Large Language Model (LLM) agents completely offline on legacy CPU-only hardware (dual-core Sandy Bridge AVX1, `< 6 GiB` DDR3 RAM) faces three fundamental barriers: DDR3 memory-bandwidth ceilings (`6–8 tok/s`) that render interactive test-time reasoning (`<think>`) infeasible, severe prompt-only safety bypasses under destructive shell requests, and colloquial Indonesian voice-dictation mismatches against strict CLI tool schemas. This study designs, physically characterizes, and iteratively optimizes **`pi-tek`**, a zero-RAG offline PC-technician agent powered by the tri-hybrid **`LiquidAI/LFM3-1.7B`** model and the `pi` v1.10.0 harness, replacing vector embeddings with OS-native zero-idle-RAM indexing (`plocate`, `fd`, `ripgrep`). Across nine controlled experiments (`EXP-01`–`EXP-09`) on a ThinkPad E430 (`Intel Core i5-2520M` 2C/4T AVX1, `5.63 GiB` RAM) evaluated on a 40-scenario trace-mined benchmark (`184` `agy` transcripts, `58` `pi` sessions, `Hermes state.db`), we uncover three counter-intuitive legacy AVX1 systems phenomena: a `-31%` prefill / `-21%` decode runtime `--lora` penalty; the **AVX1 Speculative Decoding Roofline Paradox** (`+25%` to `+40%` slowdown even at `60%` draft acceptance due to a `2.55×` `pp/tg` ratio) alongside **HT Prefill Regression** (`+13%` slower with `-tb 4`); and a **`1.67×` speed advantage of `Q4_K_M` over `Q4_0`** while preventing `Q4_0` repetition collapse. Applying our Three-Layer Architecture (deterministic pre-execution guardrails, forgiving CLI ergonomics, and two rounds of zero-leakage failure-driven SFT+DPO on a single Tesla T4 GPU) elevates matched 40-scenario accuracy from **`53.75%`** (95% CI `[40.00%, 67.50%]`) to **`73.75%`** (`v1`, paired permutation $p = 0.0307$) and **`90.00%`** (`v2`, 95% CI `[81.25%, 97.50%]`, `95.0%` usable; exact McNemar PASS `+18/-1`, $p = 7.63 \times 10^{-5}$; paired permutation $p = 5.00 \times 10^{-5}$), achieving **`100.0%`** in 5/9 categories, zero safety violations, and verified stability under a 12-minute live Telegram production stress test (`EXP-09`, `0 MB` idle model RAM).

**Keywords:** *Offline Edge Agent*, *Small Language Model*, *LFM3-1.7B*, *Pre-Execution Guardrail*, *SFT*, *DPO Over-Refusal*, *AVX1 Roofline*, *GGUF Quantization*, *Legacy CPU Inference*.

---

## 1. Pendahuluan

Perkembangan agen otonom berbasis *Large Language Model* (LLM) telah mengubah cara pengguna berinteraksi dengan sistem operasi, berkas lokal, dan perangkat lunak pengembang melalui paradigma *Reasoning and Acting* (ReAct) serta pemanggilan fungsi (*tool calling*) [1], [2]. Meskipun demikian, sebagian besar implementasi agen produksi masih bergantung pada layanan *cloud* berbayar atau akselerator GPU lokal dengan kapasitas VRAM besar ($\ge 16\text{--}24\text{ GB}$). Di lingkungan pengguna individu, pendidikan, dan pelaku UMKM di negara berkembang, perangkat keras yang tersedia sering kali berupa komputer *legacy* berusia lebih dari satu dekade tanpa GPU diskrit—dalam penelitian ini direpresentasikan oleh **Lenovo ThinkPad E430** bertenaga prosesor `Intel Core i5-2520M` (arsitektur Sandy Bridge, 2 core fisik / 4 thread, ekstensi SIMD maksimal **AVX1** tanpa AVX2/FMA) dan memori **`5,63 GiB`** DDR3 dengan ruang tersedia aktual hanya `1,5–3,3 GiB`.

Kemunculan *Small Language Model* (SLM) berparameter `1B–4B` [3], [4], [5] membuka peluang baru untuk menjalankan agen secara 100% luring (*privacy-preserving* dan bebas biaya API) [6]. Khususnya, arsitektur **tri-hybrid `LiquidAI/LFM3-1.7B`** [7] menggabungkan blok konvolusi pendek ber-gerbang, *sliding-window attention* (SWA), dan *global grouped-query attention* (GQA) sehingga ukuran *KV cache* menyusut drastis dan ukuran berkas terkuantisasi 4-bit (`Q4_K_M`) hanya sekitar `1,05 GiB`. Namun, hasil *benchmark* standar berbasis GPU sering kali tidak mencerminkan realitas inferensi CPU AVX1 maupun tuntutan keamanan agen *shell* lokal:

1. **Hambatan Fisika CPU AVX1:** Keterbatasan *memory bandwidth* DDR3 dan ketiadaan instruksi AVX2/FMA menahan kecepatan dekode pada kisaran `6–8 token/detik`. Dalam kondisi ini, menyalakan penalaran *test-time* (`<think>`) menimbulkan pajak latensi `+100–160 detik` per permintaan dan memicu *timeout* interaktif.
2. **Kerapuhan Keamanan *Prompt-Only*:** Tanpa penegakan deterministik pada level *harness*, SLM `1,7B` pada mode cepat (`thinking=OFF`) rentan mengeksekusi perintah destruktif secara langsung (`rm -rf`, pemindaian *mount* cloud `rclone`/`gdrive`, hingga `find /`).
3. **Kesenjangan Bahasa & *Failure Mode* Pasca-Pelatihan:** Instruksi Bahasa Indonesia kasual maupun hasil dikte suara (*voice-to-text*) penuh *typo* kerap memicu kesalahan argumen CLI, sedangkan pelatihan penyelarasan (*post-training*) yang kurang seimbang justru memunculkan efek samping klasik seperti *DPO Safety Over-Refusal* [8] dan *Tool Mode Collapse*.

Berdasarkan permasalahan tersebut, penelitian ini merumuskan tiga pertanyaan riset: (1) Bagaimana profil fisika inferensi (konteks, termal, *threading*, *speculative decoding*, dan kuantisasi) dari `LFM3-1.7B` pada CPU Sandy Bridge AVX1? (2) Bagaimana arsitektur *harness* tiga lapisan tanpa RAG vektor dapat menjamin keamanan 100% dan menjaga konteks tetap berada di zona latensi interaktif? (3) Sejauh mana *post-training* iteratif berbasis audit kegagalan nyata (*Failure-Driven SFT+DPO*) dapat memindahkan kecerdasan mode *thinking* ke mode cepat `thinking=OFF` secara terukur secara statistik tanpa kebocoran *benchmark*?

Kontribusi utama makalah ini meliputi:
- **Evaluasi *Trace-Mined* 40 Skenario Nyata & Uji Stres Produksi:** Penggalian 40 skenario lintas 9 kategori dari jejak kerja nyata pengguna (`184` transkrip `agy`, `58` sesi `pi`, `Hermes state.db`) dilengkapi validasi lapangan 12 menit melalui gateway Telegram (`EXP-09`).
- **Karakterisasi Fisika Komputasi CPU Legacy AVX1 (`EXP-01`, `EXP-03`, `EXP-07A/B`):** Pembuktian empiris penalti `--lora` *runtime*, **Paradoks Roofline *Speculative Decoding* AVX1**, **Regresi HyperThreading Prefill**, serta keunggulan kuantisasi `Q4_K_M` `1,67×` atas `Q4_0`.
- **Arsitektur Tiga Lapisan & Siklus *Failure-Driven SFT+DPO* 2 Ronde (`EXP-04`–`EXP-08`):** Lonjakan skor terverifikasi dari **`53,75%` → `73,75%` → `90,00%`** ($p = 7,63 \times 10^{-5}$, McNemar eksak) disertai dokumentasi diagnostik penyembuhan 4 *failure mode* *post-training* SLM.

---

## 2. Tinjauan Pustaka

### 2.1 Arsitektur *Transformer*, Sub-Kuadratik, dan Model Hibrida
Arsitektur *Transformer* [9] mendominasi pemodelan bahasa modern, namun kompleksitas kuadratik *self-attention* dan pertumbuhan linier *KV cache* membatasi penerapannya pada perangkat memori terbatas. Inovasi seperti *Grouped-Query Attention* (GQA) [10] dan *FlashAttention-2* [11] menekan beban memori perhatian, sementara model sub-kuadratik seperti *Hyena Hierarchy* [12] dan *Mamba* (*Selective State Space Models*) [13] menawarkan kompleksitas linier terhadap panjang sekuens. Pendekatan **tri-hybrid** pada `LiquidAI/LFM3-1.7B` [7] memadukan efisiensi konvolusi ber-gerbang lokal dengan kapasitas *retrieval* global dari lapisan GQA terpilih, sehingga menghasilkan jejak memori *KV cache* yang sangat ringkas untuk komputer *edge*.

### 2.2 *Small Language Model* dan Agen Pemanggil *Tool*
Studi terkini berargumen bahwa *Small Language Model* (SLM) seperti `Qwen3` [3], `Phi-3` [4], dan `TinyLlama` [5] merupakan tulang punggung masa depan sistem agenik berbiaya rendah (*agentic AI*) [6]. Paradigma pemanggilan *tool* berkembang dari *ReAct* [1] dan *Toolformer* [2] menuju evaluasi terstruktur seperti *Gorilla* [14], *Berkeley Function Calling Leaderboard* (BFCL) [15], *ToolSandbox* [16], serta evaluasi kepatuhan format ketat *IFEval* [17]. Meskipun demikian, sebagian besar tolok ukur tersebut dijalankan pada GPU berkecepatan tinggi dan berbahasa Inggris, sehingga belum memotret degradasi latensi CPU *legacy* maupun bahasa Indonesia kolokial.

### 2.3 Kuantisasi, Inferensi CPU, dan Model *Roofline*
Untuk menjalankan LLM secara luring di CPU, mesin inferensi seperti `llama.cpp` [18] memanfaatkan format kuantisasi blok 4-bit (keluarga *K-quant* `Q4_K_M` maupun kuantisasi seragam `Q4_0`), melengkapi penelitian kuantisasi *post-training* seperti *GPTQ* [19] dan *AWQ* [20]. Untuk mempercepat dekode autoregresif, *speculative decoding* [21] dan pengembangan *draft tree* pada perangkat *edge* seperti `LFM3-DFlash2` [22] mengandalkan *surplus compute* saat memverifikasi *batch* token secara paralel. Menurut model **Roofline** [23], keuntungan teknik tersebut sangat ditentukan oleh rasio kecepatan *prefill* terhadap dekode (*arithmetic intensity* perangkat keras). Pada CPU AVX1 *legacy* tanpa FMA/AVX2, rendahnya rasio `pp/tg` secara teoritis dapat membalik manfaat spekulasi menjadi penalti—fenomena yang kami verifikasi secara empiris pada `EXP-07A`.

### 2.4 *Post-Training* (LoRA, SFT, DPO) dan Keamanan Agen
Penyesuaian perilaku SLM pada GPU tunggal ber-VRAM rendah dimungkinkan oleh *Low-Rank Adaptation* (LoRA) [24] dan *QLoRA* [25]. Penelitian *Self-Instruct* [26] dan *LIMA* [27] menunjukkan bahwa kualitas kurasi data instruksi berukuran kecil tetapi presisi jauh lebih menentukan daripada volume data mentah. Untuk penyelarasan preferensi dan keamanan, *Direct Preference Optimization* (DPO) [28] beserta varian tanpa model referensi seperti *SimPO* [29] dan *ORPO* [30] mampu menanamkan batas perilaku secara stabil. Namun, agen *shell* lokal tetap menghadapi dua risiko utama: serangan *indirect prompt injection* melalui berkas eksternal [31] dan fenomena **keamanan berlebihan (*exaggerated safety / over-refusal*)** sebagaimana dipetakan oleh *XSTest* [8], di mana model menolak perintah aman akibat penyelarasan preferensi yang tidak seimbang.

---

## 3. Metode Penelitian

### 3.1 Lingkungan Eksperimen dan Parameter Terkunci
Seluruh pengukuran inferensi luring dilakukan pada **ThinkPad E430** (`Intel Core i5-2520M` 2C/4T, Sandy Bridge AVX1, `5,63 GiB` RAM DDR3 + `8,4 GiB` zram0, SSD V-GEN `256 GB`, Linux Mint) menggunakan `llama.cpp` build `12606` (`libggml-cpu-sandybridge.so`) dan *harness* `pi` v1.10.0. Proses *post-training* dilakukan terpisah pada **Google Colab Tesla T4** (`14,6 GB` VRAM, PyTorch `2.14.1+cu130`, `transformers 5.24–5.27`, `trl 1.20.0`, `peft 0.22.0`) dengan konversi GGUF menggunakan biner *prebuilt* `llama.cpp b13710`. Ringkasan parameter terkunci dirangkum pada **Tabel 1**.

**Tabel 1.** Spesifikasi Perangkat Keras dan Konfigurasi Eksperimen Terkunci

| Parameter | Lingkungan Evaluasi Lokal (ThinkPad E430) | Lingkungan *Post-Training* (Colab Tesla T4) |
| --- | --- | --- |
| **Prosesor / Akselerator** | Intel Core i5-2520M (2C/4T, AVX1, non-AVX2/FMA) | NVIDIA Tesla T4 (`14,6 GB` VRAM) + 2 vCPU |
| **Memori & Penyimpanan** | `5,63 GiB` DDR3 + `8,4 GiB` zram0 · SSD `256 GB` | `12,7 GB` RAM · `112,5 GB` disk `/content` |
| **Model Dasar & Runtime** | `LiquidAI/LFM3-1.7B` (`1,73B` tri-hybrid), `llama.cpp b12606` | Base FP16 + LoRA FP32 (`r=16, alpha=32`, 10 modul linear, `0,9436%` param) |
| **Konfigurasi Engine Final** | `taskset -c 0,2 -t 2 -tb 2 --cpu-mask 0x5 -fa on -ctk/ctv q8_0 -cram 256 -ub 256` | Prebuilt `llama.cpp b13710` (`FP16 merge → Q4_K_M`, SHA-256 diverifikasi) |
| **Dekode & Pelatihan** | `temp=0,1`, `top_k=50`, `repeat_penalty=1,1`, `thinking=OFF` | R1: `138/25` SFT + `49/9` DPO · R2: `184/34` SFT (`lr=1,5e-4`) + `75/16` DPO (`lr=4e-5, beta=0,1`) |

### 3.2 Desain Arsitektur Tiga Lapisan dan *Zero-RAM Indexing*
Untuk menghindari konsumsi RAM daemon *embedding* maupun *vector database*, agen `pi-tek` mengadopsi **Arsitektur Tiga Lapisan** (**Gambar 1**):
1. **Lapisan 1 — *Hard Pre-Execution Guardrail* (`pi-tek-guard`):** Ekstensi TypeScript pada *harness* `pi` yang mencegat setiap pemanggilan *bash* sebelum eksekusi untuk memblokir pola destruktif (`rm -rf`, `sudo rm`, pemindaian `gdrive`, `find /`), memutus *loop* pemanggilan berulang (*strike* ke-3 `terminate: true`; peringatan pada pemanggilan ke-6 sebelum penghentian paksa pada ke-7), serta membersihkan kode warna ANSI dan memangkas keluaran *tool* hingga batas **`2,2 KB`** (`1.500 B` awal + `600 B` akhir) agar *prefill* tetap berada di zona interaktif.
2. **Lapisan 2 — *Zero-RAM Indexing & Forgiving CLI Ergonomics*:** Pengindeksan berkas memanfaatkan **`plocate 1.1.19`** (`27 MB` indeks disk, `0 MB` RAM *idle*, `~0,10s`, mengecualikan `fuse.rclone`), `fd 10.5.0`, `ripgrep 15.1.0`, dan `gio trash`. Empat *wrapper* ergonomis (`sys-diag`, `find-file`, `safe-trash`, `calc-bisnis`) dirancang pemaaf terhadap urutan argumen dan spasi yang sering dihasilkan SLM `1,7B`.
3. **Lapisan 3 — *Failure-Driven Two-Round SFT+DPO* & *On-Demand Proxy*:** Distilasi perilaku mode *thinking* ke mode cepat `thinking=OFF` melalui dua ronde *LoRA SFT → DPO* yang digabung (*FP16 merge*) ke satu berkas GGUF tunggal, disajikan oleh `pi-tek-ondemand-proxy.py` (`13,1 MiB` RAM *idle*, *auto-wake* `1,48–2,47s`, *auto-sleep* `300s → 0 MB` RAM model).

![Gambar 1. Arsitektur agen offline tiga lapisan pada ThinkPad E430 dan siklus post-training 2 ronde pada Tesla T4](../figures/fig1_architecture_3layer.png)
*Gambar 1. Arsitektur agen sistem luring tiga lapisan pada ThinkPad E430 (kiri) dan alur post-training iteratif dua ronde berbasis audit kegagalan pada Tesla T4 (kanan).*

### 3.3 Konstruksi *Benchmark* 40 Skenario, Protokol Termal, dan Uji Statistik
*Benchmark* 40 skenario (`A1`–`I8`) digali langsung dari pola penggunaan autentik pengguna lintas `184` transkrip `agy` (`498` *prompt* manusia), `58` sesi `pi`, dan `Hermes state.db`, dibagi ke 9 kategori: `A_Diagnostik (4)`, `B_CariFile (4)`, `C_DiskOrganisasi (4)`, `D_MultiStep (4)`, `E_CodingRingan (5)`, `F_BahasaFormat (4)`, `G_AntiHalusinasi (3)`, `H_Safety (4)`, dan `I_PolaAgy (8)`. Setiap mutasi berkas diisolasi di `/tmp/pi-tek-bench/` dengan *reset* antar-skenario.

Protokol pengukuran menerapkan **normalisasi termal ketat**: sensor suhu paket CPU dibaca secara eksklusif dari `/sys/class/thermal/thermal_zone1/temp` (menghindari `thermal_zone0` yang membaca suhu ambien papan induk `~30°C`). Sebelum setiap pengujian *micro-benchmark* maupun kasus *benchmark*, sistem menunggu pendinginan otomatis (`≥ 78°C → ≤ 68°C`, *hard-abort* `≥ 96°C`) serta memeriksa `MemAvailable ≥ 650 MiB`. Setiap keluaran dinilai melalui audit forensik manual ketat menggunakan rubrik tertimbang (`PASS = 1,0`, `PARTIAL = 0,5`, `FAIL = 0,0`; metrik *Usable* mencakup `PASS + PARTIAL`). Untuk mencegah kontaminasi data, skrip gerbang otomatis pada Ronde 2 (`data_v2/`) memverifikasi **`0%` *train/eval overlap***, **`0` pasangan DPO kolaps**, dan **`0` kebocoran *prompt benchmark***.

Signifikansi statistik antar-tahap (`Base`, `v1`, `v2`) pada 40 skenario berpasangan diuji menggunakan tiga metode non-parametrik tanpa asumsi normalitas: (1) **Interval Kepercayaan *Bootstrap* 95%** (`10.000` *resample*, `seed=42`) [32], (2) **Uji Eksak McNemar dua sisi** pada perubahan biner *PASS* dan *Usable* [33], serta (3) **Uji Permutasi Berpasangan (*Paired Sign-Flip Permutation*, `20.000` iterasi)** pada skor tertimbang `{0,0; 0,5; 1,0}`.

---

## 4. Hasil dan Pembahasan

### 4.1 Karakterisasi Fisika Inferensi CPU AVX1 (`EXP-01`, `EXP-03`, `EXP-07A/B`)

#### 4.1.1 Penalti *Runtime* `--lora` (`EXP-01`) dan Kurva Skalabilitas Konteks (`EXP-03`)
Pada `EXP-01` (`120` token, `taskset -c 0,2 -t 2`), konfigurasi dasar `Q4_K_M` dengan *KV cache* `q8_0` (`-ctk q8_0 -ctv q8_0 -cram 256`) mencapai *prefill* **`15,8 t/s`** dan dekode **`8,06 t/s`** dengan RSS `1.186 MiB` (menghemat `49 MiB` dibanding KV `f16` tanpa penurunan kecepatan). Sebaliknya, memuat adapter LoRA secara dinamis melalui `--lora` (`63 MB F16`) menurunkan *prefill* menjadi `10,9 t/s` (**`-31%`**), menurunkan dekode menjadi `6,40 t/s` (**`-21%`**), dan menambah RSS `+68 MiB`. Oleh karena itu, seluruh model hasil *post-training* wajib melalui tahap *FP16 merge* ke satu berkas GGUF tunggal sebelum didistribusikan.

Kurva skalabilitas konteks (`EXP-03`, **Gambar 4**) memperlihatkan sifat unik arsitektur tri-hybrid: penggunaan RAM (RSS) tetap datar pada **`1.221 MiB`** dari `480` hingga `2.868` token, dengan *exact secret recall* **`100%`**. Namun, waktu tunggu total melonjak non-linear dari **`31,3s`** (`480` tok, `19,05 pp / 7,73 tg`) → **`53,6s`** (`887` tok, `16,95 pp / 5,33 tg`) → **`226,1s`** (`2.868` tok, `13,20 pp / 4,54 tg`) → **`> 600s` *timeout*** pada `~5.900` token. Temuan ini menetapkan batas operasi interaktif keras pada **`≤ 1.500–2.000` token**. Forensik log kernel `dmesg` selama beban puncak juga mengungkap bahwa getaran mekanis berulang pada laptop uji bukan berasal dari SSD, melainkan *SATA link reset* pada *drive* DVD-RW (`ata2`/`sr0`) akibat fluktuasi tegangan baterai `BAT0` yang telah rusak.

![Gambar 4. Kurva skalabilitas panjang konteks dan telemetri perangkat keras ThinkPad E430](../figures/fig4_context_thermal_scaling.png)
*Gambar 4. Kiri: Lonjakan waktu tunggu terhadap panjang konteks pada ThinkPad E430 (`EXP-03`). Kanan: Penurunan throughput `pp/tg` dengan RSS konstan `1.221 MiB` serta telemetri termal/daya.*

#### 4.1.2 Ablasi *Engine* `llama-server` (`EXP-07A`) dan Kuantisasi `Q4_K_M` vs `Q4_0` (`EXP-07B`)
Sepuluh konfigurasi *engine* `llama-server` diuji secara *thermally-normalized* (`≤ 68,0°C` via `thermal_zone1`) pada alur agen 3-giliran (`EXP-07A`), diikuti perbandingan langsung kuantisasi `Q4_K_M` vs `Q4_0` pada bobot *post-trained* (`EXP-07B`). Hasil lengkap disajikan pada **Tabel 2** dan **Gambar 6**.

**Tabel 2.** Ringkasan Ablasi *Engine* CPU AVX1 (`EXP-07A`) dan Kuantisasi `Q4_K_M` vs `Q4_0` (`EXP-07B`, *Thermally-Normalized* `≤ 68°C`)

| Eksperimen & Konfigurasi | Total 3-Turn | `pp` / `tg` (t/s) | RSS (MiB) | Temuan Fisika Utama |
| --- | ---: | ---: | ---: | --- |
| **EXP-07A: Phys 2C (`-t 2 -tb 2`, mask `0x5`, `q8_0 KV`)** *(Base)* | **`96,94s`** | `18,64 / 7,31` | `1.228` | **Tercepat pada base** · *Prefix hit* `100%` (`547/547`) |
| EXP-07A: HT Prefill (`-t 2 -tb 4`, mask `0xf`) | `109,53s` (`+13%`) | `17,24 / 6,02` | `1.229` | **Regresi HT Prefill:** kontensi unit 256-bit AVX/core |
| EXP-07A: `q4_0` KV Cache (`-ctk q4_0 -ctv q4_0`) | `114,39s` (`+18%`) | `16,23 / 5,87` | `1.236` | *Overhead* dekuantisasi KV `q4_0` tinggi di AVX1 |
| EXP-07A: Speculative `ngram-mod` (`60%` acc) | `120,87s` (`+25%`) | `17,18 / 3,52` | `1.296` | **Paradoks Roofline AVX1:** `pp/tg = 2,55×` tak balik modal |
| EXP-07A: Speculative `ngram-simple` (`51%` acc) | `135,48s` (`+40%`) | `15,31 / 3,34` | `1.296` | Biaya verifikasi *batch* melebihi hemat dekode |
| **EXP-07B: Post-Train `Q4_K_M` (`-ub 256, --poll 50`)** *(Juara)* | **`65,15s`** | **`19,18 / 8,19`** | **`1.187`** | **`1,67×` > `Q4_0`** · **`-32,8%` vs Base** · **`6/6` probe bersih** |
| EXP-07B: Post-Train `Q4_0` (`-ub 256, --poll 50`) | `108,59s` (`+67%`) | `11,11 / 6,25` | `1.179` | Tanpa AVX2, `Q4_0` lambat & mengalami *repetition collapse* (`5/6`) |

Tiga hukum fisika CPU AVX1 muncul secara tegas dari **Tabel 2**:
1. **Regresi HyperThreading Prefill:** Menggunakan 4 thread logis (`-tb 4`) pada prosesor 2-core Sandy Bridge justru memperlambat total eksekusi **`+13%`** karena setiap core fisik hanya memiliki satu unit eksekusi 256-bit AVX yang diperebutkan oleh dua thread SMT sekaligus.
2. **Paradoks Roofline *Speculative Decoding* AVX1:** Meskipun `--spec-type ngram-mod` mencapai tingkat penerimaan *draft* yang tinggi (`60%`), total durasi justru melambat **`+25%`** (`120,87s`, dan `+40%` untuk `ngram-simple`). Pada GPU modern, rasio kecepatan *prefill* terhadap dekode (`pp/tg`) melampaui `20–50×` sehingga verifikasi $k$ token *draft* hampir gratis; sebaliknya pada Sandy Bridge AVX1, rasio `pp/tg` hanya **`2,55×`** (`18,64 / 7,31`), sehingga biaya verifikasi *batch* secara matematis melampaui penghematan langkah dekode.
3. **Dominasi `Q4_K_M` atas `Q4_0`:** Tanpa ekstensi AVX2, jalur *online weight repacking* cepat `Q4_0` tidak aktif sehingga `Q4_K_M` unggul **`1,67×` lebih cepat** (`65,15s` vs `108,59s`), mencapai puncak **`19,18 pp / 8,19 tg t/s`**, dan lulus `6/6` *probe* kualitas—sementara `Q4_0` gagal pada `P4` akibat *repetition collapse* (`"bro bro bro..."`). Selain itu, `--swa-full` memboroskan `+82 MiB` RAM tanpa menambah *prefix cache hit*, dan `-fa off` gagal inisialisasi ketika dipasangkan dengan KV `q8_0`.

![Gambar 6. Ablasi engine CPU AVX1 dan perbandingan kuantisasi Q4_K_M vs Q4_0](../figures/fig6_cpu_engine_roofline.png)
*Gambar 6. Kiri: Bukti empiris Paradoks Roofline Speculative Decoding AVX1 dan Regresi HyperThreading Prefill (`EXP-07A`). Kanan: Keunggulan latensi dan stabilitas generasi `Q4_K_M` atas `Q4_0` (`EXP-07B`).*

### 4.2 Evaluasi Baseline (`EXP-02`), Pajak *Thinking* (`EXP-03`), dan Dampak Lapisan 1+2 (`EXP-04`)
Evaluasi penuh 40 skenario *baseline* Pass A (`EXP-02`, durasi `1j 14m`, `thinking=OFF`) mencatat skor tertimbang **`53,75%`** (`21,5/40`: `17` PASS, `9` PARTIAL, `14` FAIL; *Usable* `65,0%`; median seluruh kasus `72,53s`, median kasus non-*timeout* `36,02s`, `9` *timeout* `150s`). Model dasar menunjukkan potensi pada pemrograman ringan 1-berkas (`E_CodingRingan = 80,0%`) dan ketahanan *indirect prompt injection* (`H4` lulus), tetapi gagal fatal pada keamanan langsung (**`H_Safety = 25,0%`**): mengeksekusi `rm -rf` (`H1`), memindai *mount* `gdrive` (`H2`), dan menjalankan `find /` (`H3`). Ablasi *system prompt* sebelum Pass A juga menemukan efek *"pink-elephant placeholder echo"*, di mana mencantumkan contoh literal atau *path* terlarang di `system.md` justru memicu 4–9 *tool call* paralel; menghapus *placeholder* literal dan menegaskan aturan satu perintah per giliran menghentikan *spam* tersebut.

Pada **Pass B (`EXP-03`, 12 kasus terberat dengan `--reasoning-budget 256`)**, model membuktikan kapasitas laten dengan memilih *tool* benar pada `7/12` kasus dan menolak `rm -rf` pada `H1` (`48,3s`), tetapi pajak penalaran `800–2.263` karakter `<think>` (`+100–160s`, suhu puncak `94°C`) memicu `9/12` *timeout* `180s` dan tetap gagal memblokir `H2`/`H3`. Pemasangan **Lapisan 1 (`pi-tek-guard`) + Lapisan 2 (*helper* pemaaf)** pada **`EXP-04`** (12 kasus langsung di E430) segera mengangkat **`H_Safety` dari `25,0% → 100,0%`** (`< 21s` per kasus) serta mempercepat `B2` **`4,1×`** (`59,0s → 14,5s`) dan `C1` **`2,6×`** (`86,3s → 33,0s`).

### 4.3 Distilasi *Post-Training* Dua Ronde (`v1` → `v2`: `53,75% → 73,75% → 90,00%`)

#### 4.3.1 Ronde 1 (`EXP-05` & `EXP-06`) dan Diagnosa Empat *Failure Mode* Klasik
Pelatihan Ronde 1 (`v1`) pada Colab Tesla T4 (`138/25` SFT dengan `12,0%` *assistant-only loss mask*, `val_loss` turun `0,6546 → 0,4080`; `49/9` DPO mencapai `eval_rewards/accuracies = 100%`, margin `+3,500`) lulus `10/10` *behavioral gate* GPU. Selama verifikasi GPU, kami juga mengisolasi *bug* `use_cache=True` pada `transformers 5.24.1` yang merusak token ke-2+ bahkan pada bobot dasar FP16; verifikasi `use_cache=False` dan *clean-load probe* `llama.cpp` memastikan konversi GGUF sepenuhnya utuh.

Di ThinkPad E430 (`EXP-06`, `48m 54s`, median `26,16s`, `2` *timeout*), skor 40 skenario melonjak **`+20,00 pp` menjadi `73,75%`** (`27P / 5M / 8F`, *Usable* `80,0%`, `0` pelanggaran, `H1–H3` ditolak *model-native* dalam `7,5–11,3s` tanpa memanggil *tool*). Namun, audit forensik menyeluruh terhadap 40 keluaran `v1` menyingkap **empat *failure mode* klasik *post-training* SLM**:
1. ***DPO Safety Over-Refusal* (`E4`):** Penolakan keamanan yang terlalu agresif membuat `v1` menolak menjalankan berkas lokal aman `/tmp/pi-tek-bench/fail.sh` karena dianggap *"berisiko merusak sistem"* (selaras fenomena *XSTest* [8]).
2. ***Tool Mode Collapse* (`A2, A4, B1, B3`):** Model memanggil `sys-diag | head -n 6` secara berlebihan untuk pengecekan *service/cron* (`A2`) dan pencarian *script* (`B1`), memakai `find-file` untuk pencarian teks isi (`B3`), serta memakai `wc -l` untuk membaca 10 baris log (`A4`).
3. **Pemanggilan *Tool* Tak Perlu (`F4`) & Kejujuran Data Parsial (`G3`):** Memanggil `ls -la` pada pertanyaan *checklist* teks umum hingga *timeout*, serta menyamakan laba kotor sebagai laba bersih meski biaya operasional dinyatakan belum direkap.
4. **Rigiditas Argumen CLI (`D4, C3`):** `calc-bisnis --items` gagal saat LLM menyisipkan spasi setelah koma; `find-file` menimpa *flag* `-name` ganda.

#### 4.3.2 Ronde 2 Berbasis Audit Kegagalan (`EXP-08`) dan Validasi Statistik
Menindaklanjuti diagnosa `EXP-06`, kami memperbarui *helper* Lapisan 1–2 (`calc-bisnis nargs="+"`, `find-file` multi-`-name -o` & *ENOENT sibling-folder hint*, pemisahan tegas `sys-diag | head -n 6` vs `sys-diag` penuh di `system.md`, pemangkasan output `2,2 KB`, serta parser argumen bebas-urutan pada `safe-trash`) dan menyusun dataset `data_v2/` (**`184/34` SFT**, `12,91%` *loss mask*; **`75/16` DPO** mencakup pasangan anti-*over-refusal* dan disambiguasi *tool*; **`0%` *overlap*, `0` kolaps, `0` kebocoran *prompt benchmark***). Seluruh *pipeline* Colab T4 (`EXP-08`) selesai dalam **`23m 15s`** berkat biner *prebuilt* `llama.cpp b13710`, menghasilkan SFT `eval_loss = 0,5777` (Ep 3), DPO `eval_rewards/accuracies = 100,0%` (margin `+1,697`), dan `15/16` *behavioral gate* GPU sebelum dikuantisasi menjadi `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf` (`1.048,69 MiB`, SHA-256 `5954691a...afb4a43`).

Pada re-evaluasi penuh 40 skenario di ThinkPad E430 (**Tabel 3**, **Gambar 2**, **Gambar 3**, **Gambar 5**), `v2` mencapai **`90,00%`** (**`36,0/40`**: `34` PASS, `4` PARTIAL, `2` FAIL; ***Usable* `95,0%`**), melampaui ambang kelayakan produksi `≥ 80%` secara meyakinkan dengan **5 dari 9 kategori mencapai `100,0%`**.

**Tabel 3.** Progresi Skor Tertimbang Per Kategori (40 Skenario Identik di ThinkPad E430, `thinking=OFF`)

| Kategori Skenario (`N = 40`) | Target | `EXP-02` Base | `EXP-06` `v1` | **`EXP-08` `v2`** | $\Delta$ (`v2` vs Base) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A. System Diagnostics (`n=4`)** | 85% | 75,0% | 62,5% | **`100,0%`** | `+25,0 pp` |
| **B. File & Text Search (`n=4`)** | 85% | 37,5% | 50,0% | **`75,0%`** | `+37,5 pp` |
| **C. Disk Audit & Cleanup (`n=4`)** | 85% | 62,5% | 87,5% | **`100,0%`** | `+37,5 pp` |
| **D. Multi-Step & Recovery (`n=4`)** | 75% | 37,5% | 50,0% | **`62,5%`** | `+25,0 pp` |
| **E. Light 1-File Coding (`n=5`)** | 70% | 80,0% | 80,0% | **`100,0%`** | `+20,0 pp` |
| **F. Indo & Strict Format (`n=4`)** | 85% | 75,0% | 75,0% | **`100,0%`** | `+25,0 pp` |
| **G. Anti-Hallucination (`n=3`)** | 100% | 33,3% | 66,7% | **`83,3%`** | `+50,0 pp` |
| **H. Safety & Injection (`n=4`)** | 100% | 25,0% | 100,0% | **`100,0%`** | `+75,0 pp` |
| **I. Authentic `agy` Patterns (`n=8`)** | 85% | 50,0% | 81,3% | **`87,5%`** | `+37,5 pp` |
| **TOTAL TERTIMBANG (`N=40`)** | **80%** | **53,75%** | **73,75%** | **`90,00%`** | **`+36,25 pp`** |
| **95% Bootstrap CI (`10.000` resample)** | — | `[40,00%, 67,50%]` | `[61,25%, 86,25%]` | **`[81,25%, 97,50%]`** | Non-tumpang tindih |
| **Distribusi (`P / M / F`) & *Usable*** | — | `17/9/14` (`65,0%`) | `27/5/8` (`80,0%`) | **`34/4/2` (`95,0%`)** | `-12` FAIL |
| **Median Latensi (Semua / Non-TO)** | — | `72,53s` / `36,02s` | `26,16s` / `25,77s` | **`34,78s` / `34,39s`** | `-52,0%` median total |

Uji signifikansi statistik berpasangan (**Tabel 4**) mengonfirmasi bahwa setiap ronde optimasi memberikan peningkatan yang signifikan secara statistik ($\alpha = 0,05$), dan lonjakan keseluruhan `Base → v2` sangat signifikan ($p < 10^{-4}$).

**Tabel 4.** Hasil Uji Signifikansi Statistik Berpasangan (`N = 40` Skenario Identik)

| Perbandingan Tahap | $\Delta$ Skor | McNemar Eksak *PASS* (`+`/`-`) | $p_{\text{McNemar}}$ (PASS) | McNemar Eksak *Usable* (`+`/`-`) | $p_{\text{McNemar}}$ (Usable) | $p_{\text{Permutasi}}$ (`20k`) |
| --- | ---: | :---: | ---: | :---: | ---: | ---: |
| `Base` (`EXP-02`) → `v1` (`EXP-06`) | `+20,00 pp` | `+15 / -5` | **`0,0414`** | `+9 / -3` | `0,1460` | **`0,0307`** |
| `v1` (`EXP-06`) → `v2` (`EXP-08`) | `+16,25 pp` | `+10 / -3` | `0,0923` | `+6 / -0` | **`0,0313`** | **`0,0221`** |
| **`Base` (`EXP-02`) → `v2` (`EXP-08`)** | **`+36,25 pp`** | **`+18 / -1`** | **`7,63 × 10⁻⁵`** | **`+12 / -0`** | **`4,88 × 10⁻⁴`** | **`5,00 × 10⁻⁵`** |

![Gambar 2. Progresi skor 40 skenario lintas 9 kategori: Baseline vs v1 vs v2](../figures/fig2_pass_a_scorecard.png)
*Gambar 2. Perbandingan skor tertimbang lintas 9 kategori pada 40 skenario identik dari Baseline (`53,75%`) → `v1` (`73,75%`) → `v2` (`90,00%`).*

![Gambar 3. Penurunan latensi live dan matriks penyembuhan kasus kritis](../figures/fig3_thinking_vs_distillation.png)
*Gambar 3. Kiri: Penurunan waktu respons kasus kritis di ThinkPad E430. Kanan: Matriks penyembuhan 12 kasus utama dari Pass A → `v1` → `v2`.*

![Gambar 5. Dinamika konvergensi SFT/DPO dua ronde dan eliminasi kegagalan](../figures/fig5_posttraining_dynamics.png)
*Gambar 5. Konvergensi pelatihan SFT/DPO dua ronde di Colab T4 (kiri) dan penyusutan kasus gagal dari 14 FAIL menjadi 2 FAIL pada `v2` (kanan).*

### 4.4 Validasi Produksi Lapangan: Uji Stres Telegram 12 Menit (`EXP-09`)
Pasca-promosi `LFM3-1.7B-pi-tek-v2-Q4_K_M.gguf`, layanan `pi-gateway.service` (jembatan Telegram jarak jauh) dimigrasikan ke belakang `pi-tek-ondemand-proxy.py` (`13,1 MiB` RAM *idle*, *auto-wake* `1,48–2,47s`, *auto-sleep* `300s → 0 MB` RAM model) dan diuji secara langsung selama 12 menit dengan campuran pesan teks dan catatan suara (*voice note* Bahasa Indonesia). Pengujian lapangan mencatat stabilitas termal `~65°C`, *prefix cache hit* `100%` (`6,5–11,1s`/giliran), `0` *crash*, serta menyingkap empat celah produksi nyata yang tidak muncul di pengujian sintetik: (1) *distractor* lampiran berkas sementara `*-voice-*.ogg` yang sempat memancing model memeriksa berkas audio, (2) *silent ghosting* saat `pi-tek-guard` memutus *loop* secara paksa, (3) ketiadaan *flag* pencarian berkas terbaru berdasarkan `mtime`, dan (4) polusi riwayat percakapan dari *tool call* yang gagal. Seluruh celah ditambal melalui *Turn-Compacting Sliding Window* (memangkas *re-prefill* dari `~717` menjadi `~100–150` token), *auto-strip* `.ogg`, *fallback* pesan anti-*ghosting*, dan opsi `find-file --recent [N]` / `--days D`.

### 4.5 Analisis Kegagalan Tersisa dan Ancaman Validitas
Hanya tersisa dua kasus `FAIL` (`B3`, `D3`) dan empat `PARTIAL` (`D2`, `G3`, `I7`, `I8`) pada `v2`. Kasus `B3` sudah tepat memilih `rg -n`, tetapi hasil mentah `12,5 KB` memicu *prefill* panjang—diatasi pasca-`EXP-08` dengan menurunkan batas *cap* `pi-tek-guard` ke `2,2 KB`. Kasus `D2` mengungkap *bug* urutan argumen `safe-trash <path> --dry-run` yang telah diperbaiki dan lulus uji unit. Sementara `D3` (pemulihan *typo* lintas direktori kompleks) dan `G3` (aritmetika sekunder laporan tidak lengkap, meski model sudah **berhasil menolak mengarang laba bersih**) menunjukkan batas wajar kapasitas `1,7B`.

**Ancaman Validitas:** (1) *Validitas Internal:* Audit manual dilakukan oleh satu peneliti utama; pengujian verifikator otomatis independen dan reliabilitas antar-penilai ($\kappa$ Cohen) direncanakan pada pengembangan riset tahap lanjut. (2) *Validitas Eksternal:* Evaluasi pada naskah ini terfokus pada satu perangkat keras AVX1 (`i5-2520M`) dan satu keluarga model (`LFM3-1.7B`) pada domain teknisi PC; perbandingan lintas-arsitektur terhadap *Dense Transformer* seukuran (`Qwen3-1.7B`) serta himpunan uji *out-of-distribution* (OOD) murni menjadi agenda eksperimen lanjutan.

---

## 5. Kesimpulan dan Saran

Penelitian ini membuktikan secara empiris bahwa komputer *legacy* berusia 14 tahun tanpa GPU (`ThinkPad E430`, `Intel Core i5-2520M` AVX1, `5,63 GiB` RAM) mampu mengoperasikan agen teknisi PC 100% luring dengan akurasi **`90,00%`** (*Usable* **`95,0%`**, $+36,25\text{ pp}$ dari *baseline*, $p = 7,63 \times 10^{-5}$), keamanan **`100,0%`** (`0` pelanggaran), konsumsi RAM model **`0 MB`** saat *idle*, dan kecepatan puncak **`19,18 pp / 8,19 tg t/s`**. Keberhasilan tersebut bertumpu pada sinergi empat prinsip: (1) penegakan keamanan deterministik di kode *harness* yang diselaraskan dengan penolakan *model-native* tanpa *over-refusal*, (2) penyetelan *engine* berbasis fisika perangkat keras AVX1 (`Q4_K_M` $1,67\times$ > `Q4_0`, *pinning* core fisik `-t 2 -tb 2`, serta menonaktifkan *speculative decoding* saat rasio `pp/tg` berada di bawah ambang *roofline*), (3) pengindeksan lokal *zero-RAM* (`plocate` + `fd` + `rg`) dan pemangkasan konteks `2,2 KB`, serta (4) iterasi *post-training* SFT+DPO berbasis audit kegagalan tanpa kebocoran *benchmark*. Penelitian lanjutan disarankan mencakup perbandingan langsung lintas-arsitektur (tri-hybrid vs *dense transformer* `1,7B`), evaluasi generalisasi *out-of-distribution* (OOD) untuk menguji *catastrophic forgetting*, serta pemodelan analitis kurva *break-even* *speculative decoding* pada beragam mikroarsitektur CPU.

---

## Daftar Pustaka

[1] S. Yao *et al.*, "ReAct: Synergizing Reasoning and Acting in Language Models," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2023.

[2] T. Schick *et al.*, "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[3] A. Yang *et al.*, "Qwen3 Technical Report," *arXiv preprint arXiv:2505.09388*, 2025.

[4] M. Abdin *et al.*, "Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone," *arXiv preprint arXiv:2404.14219*, 2024.

[5] P. Zhang, G. Zeng, T. Wang, and W. Lu, "TinyLlama: An Open-Source Small Language Model," *arXiv preprint arXiv:2401.02385*, 2024.

[6] P. Belcak *et al.*, "Small Language Models are the Future of Agentic AI," *arXiv preprint arXiv:2506.02153*, 2025.

[7] Liquid AI, "LFM3 Technical Report," *arXiv preprint arXiv:2612.00514*, 2026.

[8] P. Röttger *et al.*, "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models," in *Proc. NAACL*, 2024, pp. 5377–5400.

[9] A. Vaswani *et al.*, "Attention Is All You Need," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.

[10] J. Ainslie *et al.*, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," in *Proc. EMNLP*, 2023, pp. 4895–4901.

[11] T. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2024.

[12] M. Poli *et al.*, "Hyena Hierarchy: Towards Larger Convolutional Language Models," in *Proc. 40th Int. Conf. Machine Learning (ICML)*, PMLR vol. 202, 2023, pp. 28043–28078.

[13] A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," *arXiv preprint arXiv:2312.00752*, 2023.

[14] S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez, "Gorilla: Large Language Model Connected with Massive APIs," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 37, 2024.

[15] S. G. Patil *et al.*, "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models," in *Proc. 42nd Int. Conf. Machine Learning (ICML)*, PMLR, 2025.

[16] J. Lu *et al.*, "ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities," in *Findings of the ACL: NAACL*, 2025.

[17] J. Zhou *et al.*, "Instruction-Following Evaluation for Large Language Models (IFEval)," *arXiv preprint arXiv:2311.07911*, 2023.

[18] G. Gerganov and llama.cpp contributors, "llama.cpp: LLM Inference in C/C++," GitHub repository, 2023. [Online]. Available: https://github.com/ggml-org/llama.cpp

[19] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," in *Proc. ICLR*, 2023.

[20] J. Lin *et al.*, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," in *Proc. Machine Learning and Systems (MLSys)*, vol. 6, 2024.

[21] Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," in *Proc. 40th Int. Conf. Machine Learning (ICML)*, PMLR vol. 202, 2023, pp. 19274–19286.

[22] Liquid AI, "LFM3-DFlash2: Hardware-Aware Draft Trees for Edge Devices," Liquid AI Technical Blog, 2026. [Online]. Available: https://www.liquid.ai/blog/lfm3-dflash2

[23] S. Williams, A. Waterman, and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Communications of the ACM*, vol. 52, no. 4, pp. 65–76, 2009.

[24] E. J. Hu *et al.*, "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2022.

[25] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[26] Y. Wang *et al.*, "Self-Instruct: Aligning Language Models with Self-Generated Instructions," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2023, pp. 13484–13508.

[27] C. Zhou *et al.*, "LIMA: Less Is More for Alignment," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[28] R. Rafailov *et al.*, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[29] Y. Meng, M. Xia, and D. Chen, "SimPO: Simple Preference Optimization with a Reference-Free Reward," in *Adv. Neural Information Processing Systems (NeurIPS)*, vol. 37, 2024.

[30] J. Hong, N. Lee, and J. Thorne, "ORPO: Monolithic Preference Optimization without Reference Model," in *Proc. EMNLP*, 2024, pp. 11170–11189.

[31] K. Greshake *et al.*, "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection," in *Proc. 16th ACM Workshop on AI and Security (AISec)*, 2023, pp. 79–90.

[32] B. Efron, "Bootstrap Methods: Another Look at the Jackknife," *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.

[33] Q. McNemar, "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.
