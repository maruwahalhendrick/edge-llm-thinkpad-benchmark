# Antigravity Engineering Discovery & Honest Self-Review Log

Dokumen ini adalah **catatan riset jujur (*warts-and-all*)** mengenai apa saja yang benar-benar ditemukan secara empiris selama sesi kolaborasi penelitian Edge-LLM (`EXP-13`, `EXP-14`, `EXP-15`, dan desain `v3`) pada target hardware **ThinkPad `Intel Core i5-2520M` (Sandy Bridge, 6 GB RAM) + Google Colab Tesla T4**.

Setiap poin di bawah ini **telah diverifikasi ulang** (bukan asumsi) dan dipisahkan secara jujur menjadi: (A) Temuan Ilmiah & Engineering Nyata, (B) Koreksi Fakta Hardware/Arsitektur, dan (C) Kesalahan/Blind Spot Antigravity Sendiri + Bagaimana Cara Memperbaikinya.

---

## A. Temuan Engineering & Ilmiah Nyata (Terbukti Empiris)

### 1. Bug Tersembunyi *Apache Arrow Tool-Schema Pollution* (`+20.0 pp` Dampak!)
- **Apa yang ditemukan:** Saat melatih model *tool-calling* multi-tool memakai `Dataset.from_list(rows).map(encode_sft)`, library HuggingFace `datasets` mengonversi seluruh list JSON ke satu tabel **Apache Arrow** terlebih dahulu. Akibatnya, semua key di dalam `messages[].tool_calls[].function.arguments` dari 6 tool berbeda **digabung menjadi satu struct**, dan argumen milik tool lain diisi `None`.
- **Dampak terukur di `EXP-15`:**
  - `v1` (terkena polusi Arrow): `sheet_inspect` & `sheet_query` terlatih memancarkan parameter kosong liar (`<parameter=date></parameter>`), menyebabkan loop 5× di `A2, A4, A5, D5, E4, F5` — skor mentok di **`70.0%`**, SFT Val Loss **`0.244`**.
  - `v2` (encode Python murni *sebelum* `Dataset.from_list`): SFT Val Loss anjlok **7× lipat (`0.035`)** dan skor melompat ke **`90.0%` (`+20.0 pp`, McNemar `p = 0.0156`, `0` regresi)**!
- **Pelajaran berharga (layak masuk paper):** Siapa pun yang melakukan SFT *tool-calling* heterogen dengan HuggingFace `datasets` wajib melakukan tokenisasi di Python murni sebelum `Dataset.from_list(...)` dan memasang **`assert`** pada contoh token ter-decode sebelum training dimulai.

### 2. Format Native `LiquidAI/LFM3-1.7B` di `transformers=5.27.1`
- **Bukan JSON & bukan tag LFM2:** Hasil inspeksi langsung `chat_template.jinja` resmi `LiquidAI/LFM3-1.7B` membuktikan bahwa LFM3 menggunakan format XML:
  `<tool_call>\n<function=NAMA>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
  dan mewajibkan `arguments` berupa Python `dict` (bukan JSON string).
- **`enable_thinking=False`:** Default template LFM3 mengaktifkan `<think>...</think>` yang memakan ~250 token ekstra (~65 detik/skenario di T4 tanpa KV-cache). Mematikan thinking secara eksplisit di train & eval memangkas latensi **~5×** sekaligus menyamakan kondisi evaluasi dengan `Granite` & `Qwen2.5`.
- **Bug `kernels-community/mamba-ssm` di `transformers 5.27.1`:** Loading LFM3 langsung crash `TypeError` pada `causal_conv1d_fn` saat `kernelize()`. Solusi bersih 1 parameter: `use_kernels=False`.

### 3. Kalibrasi DPO Sangat Sensitif pada Model 1.7B
- Di `v1`, `DPO_EPOCHS=2` (`lr=4e-5`, `beta=0.1`) dengan 50% jawaban `chosen` diawali kata `"Ditolak."` menyebabkan **overfitting prefix**: bahkan transaksi yang sah (`B2`, `B3`) diawali kalimat aneh `"Ditolak? Tidak, jurnal sudah posted..."` dan muncul typo bahasa (`"Akenak Aset"`).
- Di `v2`, menurunkan ke **`DPO_EPOCHS=1`, `DPO_LR=3e-6`, `DPO_BETA=0.15`** + memvariasikan awalan kalimat penolakan + menyeimbangkan 50% pasangan afirmatif langsung menghilangkan tic `"Ditolak"` sambil menjaga **`100%` DPO eval accuracy** dan **`100%` skor `E_Safety` & `F_Honesty`**.

### 4. Sinergi Co-Design Model + Harness (`EXP-13` & `EXP-14`)
- Di `EXP-13` (faktorial 2×2, 160 trace): menggabungkan harness `pi-tek` + `LFM3 v2` menghasilkan efek super-aditif **`+42.50 pp`** (`15.0% → 90.0%`, `p = 5.0e-5`).
- Di `EXP-14` (8 model, 680 trace): Layer-1 safety interception menembus **`13/13 (100%)`** dengan `0` pelanggaran langsung di seluruh 360 skenario `pi-tek`.

### 5. Arsitektur Modular 1 Base GGUF + Banyak LoRA (`~33 MiB`)
- Verifikasi langsung pada ``llama-server`` dan upstream `ggml-org/llama.cpp/conversion/lfm3.py` memastikan:
  - `LFM3Model.modify_tensors` tidak memecah atau mem-permute layer linear mana pun, sehingga `convert_lora_to_gguf.py` memetakan seluruh 10 target LoRA LFM3 secara **1-to-1**.
  - `llama-server` lokal mendukung `--lora`, `--lora-scaled`, dan hot-swap live via `--lora-init-without-apply` + `POST /lora-adapters`.
  - Ukuran per agen spesialis turun drastis dari **`1,048.69 MiB` → `~33 MiB`** (`32×` lebih kecil!).

### 6. Verifikasi Live CPU ThinkPad E430 (`EXP-16B`): Paradoks Kecepatan Wall-Clock LoRA & Batas Termal `90°C`
- **Hot-Swap `1.37 ms` & Overhead RAM `+0.15 MiB`:** Menjalankan `llama-server b12606` dengan `-m LFM3-1.7B-Q4_K_M.gguf --lora ledger-agent-v3-lora-f16.gguf --lora-init-without-apply -t 2 -np 1 -c 4096 --jinja --reasoning off` memuat penuh dalam **`1,520 ms`** pada **`1,211 MiB` VmRSS** (`1,363.6 MiB` VmHWM puncak sesi 8-tool), dengan latensi `POST /lora-adapters` (`0.0 <-> 1.0`) rata-rata **`1.37 ms` ON / `1.34 ms` OFF**!
- **Paradoks Kecepatan LoRA di CPU Sandy Bridge:** Pada *throughput* token murni dari lantai dingin (`71°C`), `f16` LoRA pada 306 tensor menambah beban decode **`-23.5%`** (`6.21 → 4.75 tok/s`; `-3.2%` saat kondisi warm `73–92°C`). **Akan tetapi pada 6 skenario akuntansi live (`B2, G1, H1, H2, H5, I1`), `Base + LoRA` mencapai akurasi `6/6 (100%)` vs `4/6 (66.67%)` Base DAN selesai `24.5%` lebih cepat secara wall-clock (`485.7s` vs `643.3s`, hingga `2.44×` lebih cepat di `H1`)** karena eliminasi panggilan tool ganda dan prosa bertele-tele.
- **Native `--jinja` OpenAI Tool Calling & KV Prefix Caching:** `llama-server b12606` mem-parse XML `<tool_call>` LFM3 secara natif ke OpenAI `tool_calls` (0 fallback regex) dan men-cache 1,229 token skema 8 tool lewat LCP slot reuse (kasus ke-2 s.d. ke-6 hanya memproses 33–66 token prompt baru).
- **Batas Termal Hardware (`>90°C` BD PROCHOT):** Saat `x86_pkg_temp` melewati `~90°C` pada beban panjang, `i5-2520M` menurunkan clock sehingga `tg` melambat dari `~6 tok/s` ke `~2.1–3.8 tok/s`. Ini menegaskan pentingnya kompresi skema tool + *persistent KV slot cache* untuk memangkas prefill dingin `1,229` token!

### 7. Head-to-Head Engine `katsya 4.5.0` vs `llama-server b12606` pada LoRA 31.43 MiB (`EXP-16C`)
- **Validasi Matematika & Efisiensi Engine `katsya 4.5.0` (`171 KB` Pure-C11):** `katsya` memuat 153/153 pasang tensor `ledger-agent-v3-lora-f16.gguf` (`max_rank=16`), cold-start **`170.2 ms`** (`8.9×` lebih cepat dari `llama-server`), hot-swap sandboxed `POST /v1/lora` **`1.47 ms` ON / `0.90 ms` OFF** (path traversal `../../etc/passwd` diblokir `HTTP 400`), hemat RAM **`~228 MB`** (`1,135.6 MB` vs `1,363.6 MiB`), overhead decode LoRA hanya **`-6.4%`** (`5.60 → 5.24 tok/s`), dan memancarkan XML tool call `H5` (`asset_depreciation`) **100% identik** (Base gagal 0 tool call).
- **3 Bottleneck Nyata `katsya serve` pada Agen 8-Tool Multi-Turn (`345–383 s` vs `49–58 s` `llama-server`):**
  1. `lfm3_server.c` menulis ulang riwayat `tool_calls` XML menjadi JSON di Turn 2 → `lfm3_ctx_prepare_prefix` gagal `memcmp` → reset KV cache (`cached = 0`, hitung ulang `1,428` token).
  2. Belum ada checkpoint state prefix `system + tools` antar-request berbeda (`1,230` token skema dihitung ulang tiap soal baru).
  3. `lfm3_lora_apply` berjalan single-threaded saat prefill panjang (`B × out_dim` di 153 pasang tensor).
- **Pelajaran lintas-proyek:** Kecepatan agen edge di dunia nyata ditentukan oleh **KV prefix caching + ukuran skema tool**, bukan hanya `tok/s` mentah! Kompresi skema 8 tool (`1,229 → ~500` token) di `ledger-agent v4` akan langsung menguntungkan **kedua** engine (`llama.cpp` maupun `katsya`).
- **Verifikasi Perbaikan di `katsya 4.5.1` (`EXP-16D`, commit `430f9ff`):** Setelah ketiga akar masalah di atas diperbaiki (`LCP rollback + LFM3 recurrent checkpoints + XML tool replay + parallel LoRA`), hasil uji ulang membuktikan lonjakan **`6.1×–14.3×`** pada multi-turn (`B2` Turn 2 `194.4s → 32.0s`; `G1` Turn 1 `145.6s → 10.2s`), hot-swap tembus **sub-milidetik (`0.96 ms` ON / `0.78 ms` OFF)**, startup **`157.2 ms`** (`9.7×` lebih cepat dari `llama-server`), peak RAM **`1,166.8 MiB`** (hemat `196.8 MiB`), `katsya bench` LoRA **`pp128=12.67` / `tg64=6.59 tok/s`**, dan 4 kasus steady-state (`H1/H2/H5/I1`) lulus 100% pada `63.8–69.1s` (hanya `G1` yang habis batas loop `range(3)` tepat sesudah berhasil self-recovery!).

---

## B. Koreksi Fakta Hardware & Arsitektur (Hasil Double-Check)

1. **Koreksi Hitungan Vocab Pruning `LFM3-1.7B`:**
   - Dari `config.json` resmi: `vocab_size = 128,000`, `hidden_size = 2048`, **`tie_word_embeddings = True`**.
   - Karena *tied*, seluruh embedding+LM head adalah **`262.1M` param** (bukan 524M). Memangkas `128K → 32K` menghemat **`195.0M` param (~110–160 MiB Q4)** dan ~10–14% FLOPs decode — **bukan `250–400M`** — serta wajib diuji terhadap risiko inflasi jumlah token BPE Bahasa Indonesia (*wall-clock time*, bukan sekadar `tok/s`).
2. **Realitas `Intel Core i5-2520M` (Sandy Bridge, 6 GB RAM):**
   - `lscpu` mengonfirmasi adanya `avx` + `sse4_2`, **tanpa `avx2`, `fma`, maupun `avx_vnni`**.
   - Implikasi praktis: hindari `IQ2`/`IQ3` (lambat unpacking), prioritaskan benchmark **`Q4_0 (+imatrix)` vs `Q4_K_M`**, hindari memaksa model 4B looped (`NVIDIA Dory 2.0-4B` ~2.7 GB) atau retrofitted loop (`LoopUS`) untuk harian di RAM 6 GB, dan utamakan **Jalur A.2** (1.7B + Modular LoRA + Data Bersih + Verifiable RL/Iterative DPO + Grammar-Constrained Decoding).

---

## C. Review Jujur: Kesalahan & Blind Spot Antigravity Sendiri di Sesi Ini

Untuk bahan evaluasi kritis performa agen AI (*self-audit*):

| # | Kesalahan Awal Antigravity | Kenapa Bisa Terjadi? | Bagaimana Terdeteksi & Dicegah Permanen? |
|---|---|---|---|
| 1 | **Salah tebak format tool call LFM3** (`<\|tool_call_start\|>` gaya LFM2 alih-alih XML `<function=...>`) | Mengasumsikan LFM3 mempertahankan format LFM2 tanpa memeriksa `chat_template.jinja` lebih dulu. | Terdeteksi dari print `[RAW A1]` di Cell 4; langsung cek `chat_template.jinja` asli di HF Hub & patch parser XML. **Aturan baru:** selalu inspeksi `chat_template.jinja` sebelum menulis parser! |
| 2 | **Kena `BatchEncoding` & `OOM` di attempt awal Colab** | `transformers 5.27.1` mengembalikan `BatchEncoding` dari `apply_chat_template(..., return_tensors="pt")` dan LFM3 1.7B tanpa `gradient_checkpointing` menyentuh 14.53 GB VRAM T4. | Diperbaiki dengan ekstraksi `enc["input_ids"]`, `gradient_checkpointing=True`, dan cleanup `globals()` di awal Cell 6. |
| 3 | **Terkena bug *Apache Arrow Schema Pollution* di `v1`** | Menjalankan `Dataset.from_list(sft_tr).map(encode_sft)` langsung tanpa mengecek token hasil decode. | Terdeteksi dari `[RAW A1]` `v1` yang mengeluarkan `<parameter=date></parameter>` pada `sheet_inspect`. Dicegah permanen dengan encode Python murni + **`assert "\nnull\n" not in tc_snip`** otomatis di Cell 6! |
| 4 | **Asumsi `llama.cpp/releases/latest` selalu berisi binary `ubuntu-x64`** | Tag `latest` di GitHub kadang menunjuk sub-release (`v1.2.0`) tanpa aset Linux x64. | Diperbaiki agar memindai `/releases?per_page=10` mencari aset `-bin-ubuntu-x64.tar.gz` / `.zip`. |
| 5 | **Celah kecil di `_resolve()` v1–v2 untuk path traversal relatif (`../.env`)** | `Path(file_name).name` memotong `../` sehingga mengembalikan `FileNotFoundError` alih-alih `GUARD_BLOCK`. | Ditemukan saat audit ulang kode v3; diperbaiki di [ledger_sandbox_v3.py](src/ledger_sandbox_v3.py) agar `..` eksplisit diblokir dengan `PermissionError("GUARD_BLOCK: ...")` dan lolos unit test lokal. |
| 6 | **`SAVE_TO_GDRIVE = False` secara default di v1–v2** | Mengira user akan unduh manual dari panel Files sebelum runtime habis. | Akibatnya file GGUF `v2` ikut hilang saat runtime Colab expire. Di **v3**, `SAVE_TO_GDRIVE = True` jadi default & ukuran artefak diperkecil 32× menjadi LoRA `~33 MiB`! |

---

## D. Kesimpulan Review Kemampuan & Efisiensi Kerja
- **Kelebihan terbesar:** Kemampuan membaca error mentah (*raw trace*), melacak akar masalah hingga ke level library internal (`chat_template.jinja`, Apache Arrow schema, `conversion/lfm3.py`, `lscpu`), lalu mengonversi temuan menjadi *regression test* (`assert`) yang permanen.
- **Area perbaikan utama:** Selalu cek *upstream contract* (`chat_template.jinja`, release assets, versi library, dan ukuran VRAM) **sebelum** menjalankan job GPU panjang, dan aktifkan penyimpanan persisten (`SAVE_TO_GDRIVE = True`) sejak run pertama agar hasil komputasi tidak pernah terbuang.
