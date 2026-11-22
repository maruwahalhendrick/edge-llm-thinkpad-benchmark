# Laptop Tua 12 Tahun vs 4 Otak AI Modern: Laporan Kronologis Uji Coba Edge LLM (2026)

**Eksperimen Terbuka: Menjalankan AI Offline di Spesifikasi ThinkPad E430 (`Intel Core i5-2520M`, `5,6 GiB RAM`, Tanpa GPU)**  
**4 Model Fokus:** `LiquidAI LFM3-1.7B (QAD-Q4_0)` · `Alibaba Qwen3-1.7B (Q4_K_M)` · `Alibaba Qwen3.5-2B (Q4_K_M + Vision)` · `Google Gemma 4 E2B (Q4_0 + Vision)`

> **Repositori & Presentasi Interaktif:** `@maruwahalhendrick/edge-llm-thinkpad-benchmark`  
> **Tanggal Riset:** 21–22 November 2026  
> **Mesin Eksekusi Simulasi:** Google Colab CPU-Only (`Intel Xeon @ 2.20GHz`, dikunci 2 core via `taskset -c 0,1 -t 2 -ngl 0 -c 4096`) + Kalibrasi Langsung di ThinkPad E430 Fisik (`Ubuntu/Linux Mint 22.1`)

---

## Daftar Isi
1. [Latar Belakang & Tujuan Riset (Penjelasan Mudah untuk Umum)](#1-latar-belakang--tujuan-riset-penjelasan-mudah-untuk-umum)
2. [Kronologi Lengkap Eksperimen (Fase 0 – Fase 5)](#2-kronologi-lengkap-eksperimen-fase-0--fase-5)
3. [Detail Lengkap 20 Skenario Uji Nyata (T01 – T20)](#3-detail-lengkap-20-skenario-uji-nyata-t01--t20)
4. [Rekapitulasi Skor Akhir 4 Model (Tabel Master)](#4-rekapitulasi-skor-akhir-4-model-tabel-master)
5. [Kesimpulan Universal & Potensi Pemanfaatan Lebih Luas](#5-kesimpulan-universal--potensi-pemanfaatan-lebih-luas)
6. [Panduan Praktis Memilih Model & Perintah Siap Pakai](#6-panduan-praktis-memilih-model--perintah-siap-pakai)

---

## 1. Latar Belakang & Tujuan Riset (Penjelasan Mudah untuk Umum)

Mayoritas berita dan tutorial kecerdasan buatan (AI) saat ini selalu mengasumsikan pengguna punya laptop mahal dengan kartu grafis (GPU) belasan atau puluhan juta rupiah, atau sanggup membayar langganan API cloud setiap bulan. Padahal di dunia nyata—terutama bagi pemilik usaha kecil, mahasiswa, kreator independen, atau pekerja kantoran—perangkat harian yang tersedia sering kali hanyalah **laptop standar dengan RAM 4–8 GB tanpa GPU khusus**.

Eksperimen ini berangkat dari satu pertanyaan sederhana yang sangat relevan bagi jutaan pengguna komputer non-enterprise:

> **"Seberapa pintar AI modern (*open-weight* yang bisa diunduh gratis dan dijalankan 100% offline tanpa internet) jika dipaksa bekerja di atas laptop tua tahun 2012 (ThinkPad E430, Intel i5-2520M, total RAM 5,6 GiB, tanpa GPU), dan model mana yang paling layak dijadikan asisten harian serta pondasi fine-tuning?"**

### Memahami Istilah Teknis Lewat Analogi Dapur & Koki
Agar hasil riset ini mudah dipahami siapa saja (termasuk pembaca non-programmer), bayangkan menjalankan model AI di laptop seperti seorang **Koki di Dapur**:

| Istilah Teknis AI | Analogi Dunia Nyata | Arti Praktisnya untuk Pengguna |
| :--- | :--- | :--- |
| **Ukuran File (`.gguf` GB)** | **Tebal Buku Resep** | Seberapa besar kapasitas harddisk yang terpakai untuk menyimpan otak AI (`~1,0 GB` pada `LFM3`/`Qwen3`, `1,22 GB` pada `Qwen3.5-2B`, dan `2,71 GB` pada `Gemma 4 E2B`). |
| **Memori RAM (`VmRSS` / `Peak RSS`)** | **Luas Meja Dapur** | Berapa banyak meja kosong yang dibutuhkan saat AI dibuka. Jika meja cuma sisa `2,15 GB` sementara bukunya butuh `4,1 GB`, dapur jadi penuh sesak dan laptop langsung macet (*swap/hang*). |
| **Memori Wajib (`RssAnon`) vs `mmap` (`RssFile`)** | **Peralatan Masak di Meja vs Lemari Terbuka** | `RssAnon` adalah memori kerja (buffer + KV-Cache) yang **wajib** menetap di RAM; `RssFile` (*memory mapping*) bisa dibongkar-pasang sistem operasi dari disk saat memori mepet. |
| **Prompt Eval Speed (`pp`, token/detik)** | **Kecepatan Koki Membaca Nota Pesanan** | Seberapa cepat AI membaca dokumen/instruksi panjang sebelum mulai menjawab. |
| **Token Generation (`tg`, token/detik)** | **Kecepatan Koki Menulis Jawaban** | Seberapa cepat kata-kata jawaban muncul di layar (kecepatan baca manusia normal sekitar `5–8 t/s`). |
| **Hybrid Gated DeltaNet (`Qwen3.5-2B`)** | **Koki dengan Catatan Saku Ringkas** | 18 dari 24 layer memakai *linear attention* dengan ukuran state tetap (tidak membesar seperti KV-cache biasa), namun cache riwayat percakapan tetap harus dikontrol (`--cache-ram 0`). |

---

## 2. Kronologi Lengkap Eksperimen (Fase 0 – Fase 5)

Penelitian ini tidak dilakukan dalam satu kali tembak, melainkan berevolusi secara kronologis mengikuti setiap kejutan (*plot twist*) yang ditemukan di lapangan.

### Fase 0: Membangun Jembatan Uji Terkendali (`colab-mcp`)
* **Masalah Awal:** Menguji banyak model berkapasitas 1–3 GB berulang kali secara lokal akan menyiksa laptop tua.
* **Solusi & Metodologi:** Kami membangun orkestrasi otomatis via `googlecolab/colab-mcp` ke Google Colab gratis, namun **secara sadar melumpuhkan keunggulan cloud-nya** agar menyamai ThinkPad E430:
  - Mengunci CPU hanya **2 core aktif** (`taskset -c 0,1 -t 2`).
  - Mematikan akselerasi GPU sepenuhnya (`-ngl 0` & `CUDA_VISIBLE_DEVICES=""`).
  - Mengunci *context window* standar (`-c 4096`), suhu deterministik (`--temp 0.1`), dan engine seragam **`llama.cpp` build `b12606`**.
  - Memantau langsung statistik memori kernel Linux dari `/proc/<pid>/status` (`VmRSS`, `VmHWM`, `RssAnon`, `RssFile`) serta melakukan uji hemat RAM **`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`**.

### Fase 1: Kalibrasi Mesin & Penemuan Jebakan *"Mode Berpikir Tersembunyi"*
* **Tujuan:** Memastikan simulasi Colab benar-benar merefleksikan kecepatan laptop asli dan memastikan cara pengukuran adil.
* **Temuan 1 (Akurasi Kalibrasi 96,6%):** Ketika `LFM3-1.7B` diuji langsung di **ThinkPad E430 fisik**, kecepatan ketiknya **`7,02 token/detik`** (prompt `10,54 t/s`). Ketika dijalankan pada **simulasi 2-core di Colab**, kecepatannya **`6,78 token/detik`** (selisih hanya `3,4%`).
* **Temuan 2 ("Thinking Token Trap"):** Uji awal dengan `llama-server --jinja` langsung menghasilkan **jawaban kosong (`content: ""`)** saat batas output pendek! Ternyata model modern (`LFM3`, `Gemma 4`, `Qwen3`, `Qwen3.5`) secara default menyalakan mode berpikir internal (`reasoning_content` / `<|thought|>`) sebelum menjawab, yang di CPU laptop tua memakan 1–7 menit hanya untuk "melamun".
* **Tindakan Korektif:** Seluruh uji dikunci dengan mode respons langsung **`-rea off --reasoning-budget 0`** (ditambah `enable_thinking: false` pada `Qwen3.5-2B`).

### Fase 2: Ronde 1 — Duel `LiquidAI LFM3-1.7B` vs `Google Gemma 4 E2B (Q4_0)` (20 Uji Nyata)
* **Hipotesis Awal:** `Gemma 4 E2B` (arsitektur *Effective 2.3B active* dari total `5.1B` dengan tabel *Per-Layer Embeddings/PLE*) digadang-gadang sebagai model cerdas yang enteng.
* **Hasil & Plot Twist Besar:**
  1. **RAM Jebol untuk Laptop 5,6 GB:** Meski komputasi aktifnya ringan, tabel PLE + buffer inferensi `Gemma 4 E2B Q4_0` menyedot **`3.892,0 MB` saat idle**, mencapai **`4.126,5 MB`** saat teks panjang, dan **`4.489,9 MB`** saat memproses gambar struk `T20`! Turun ke `-c 1024` pun masih **`3.850,5 MB`** (cuma hemat `44 MB`). Sebaliknya, `LFM3-1.7B` bertahan nyaman di **`1.923,5 – 2.184,4 MB`**.
  2. **Kesenjangan Kualitas Ekstrem (`170,0` vs `109,0` dari `190`):** `Gemma 4 E2B Q4_0` menang **`17 - 2`** (1 Seri). `LFM3-1.7B` sering menerjemahkan aneh (*"tight bust"* jadi *"dada ketat"*, mengarang *"Harga: Terkenyangan"*), terbalik tesis (`T07`), dan melanggar instruksi bahasa (`T08` full Inggris).
  3. **Kecepatan Terbalik:** `LFM3-1.7B` mengetik **53% lebih cepat** (`6,78` vs `4,44 t/s`), tetapi **`Gemma 4 E2B` membaca prompt panjang `2,12x` lebih cepat** (`35,32` vs `16,67 t/s`), sehingga log 1.285 token (`T19`) selesai 2x lebih cepat (`60,5s` vs `113,0s`).

### Fase 3: Ronde 2 — Penantang 1 GB: `Alibaba Qwen3-1.7B (Q4_K_M)` & Keajaiban KV-Cache `Q8_0`
* **Pertanyaan Lanjutan:** Bagaimana jika kita menguji model 1.7B lain yang dukungan Bahasa Indonesianya jauh lebih matang (`unsloth/Qwen3-1.7B-Q4_K_M`, `1.056 MB`)?
* **Hasil yang Mengubah Peta:**
  1. **Mengalahkan `LFM3-1.7B` (`11 - 4`, Seri `4`):** `Qwen3-1.7B` mencetak **`127,0/190` (`6,68/10`)** vs `LFM3` **`109,0/190` (`5,74/10`)**, serta **paling cepat selesai 19 tes secara total (`665,1 detik` = `11,1 menit`)**. Ia bahkan menjadi juara tunggal kepatuhan data `T09` (`9,5/10` menyebut `900+ UMKM` tanpa `%` palsu) dan kompresi memori `T17` (`108 karakter`).
  2. **Plot Twist KV-Cache (`2,82 GB` -> `1,89 GB`):** Pada `-c 4096` default (KV FP16), `Qwen3-1.7B` memakan **`2.816,9 MB`** (`RssAnon 1.754,9 MB`). Begitu kami mengaktifkan **`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`**, Peak RAM anjlok **~927 MB menjadi `1.890,3 MB` (`RssAnon 828,0 MB`)** pada kecepatan **`7,61 t/s`**!

### Fase 4: Ronde 3 — Plot Twist Terbesar: `Qwen3.5-2B (Q4_K_M + Vision)`!
* **Pertanyaan Lanjutan:** Arsitektur terbaru **`Qwen3.5-2B`** menggunakan **Hybrid Gated DeltaNet (18 layer linear attention + 6 layer full attention)** — yang secara teori memotong KV-cache hingga ~7x — sekaligus membawa *vision encoder* opsional (`mmproj-F16.gguf`). Apakah ia bisa mengalahkan `Qwen3-1.7B` di RAM `<= 2 GB` sekaligus menantang Vision `Gemma 4 E2B`?
* **Hasil Empiris yang Mengubah Segalanya:**
  1. **Juara Baru Kelas Ringan (`146,5 / 190` = `7,71 / 10`):** `Qwen3.5-2B` mengalahkan `Qwen3-1.7B` **`11 Menang · 4 Kalah · 4 Seri`** (`+19,5 poin` / `+1,03` per soal), dan menyapu bersih **`T01` (`10,0`)**, **`T02` (`9,5`)**, **`T07` (`9,0` — bahkan melampaui Gemma 4 Q4!)**, **`T11` (`9,0`)**, **`T13` (`9,0`)**, **`T17` (`10,0`)**, **`T18` (`10,0`)**, dan **`T19` (`10,0`)**.
  2. **Menang Telak di `T20` Vision (`9,0 / 10` vs `Gemma 4 E2B` `6,5 / 10`):** Memakai `llama-server --mmproj` (`-rea off`), `Qwen3.5-2B + mmproj-F16` menyelesaikan scan struk kopi hanya dalam **`87,26 detik` (**`5,2×` lebih cepat** dari Gemma 4 `454,63s`)**, memakan Peak RAM **`2.684,4 MB`** (`-c 2048 KV-Q8`) / **`2.710,2 MB`** (`-c 4096`) (**hemat `~1,8 GB` RAM**!), dan membaca **100% angka & item secara akurat**.
  3. **Penemuan Kritis Kernel RAM (`--cache-ram 0`):** Saat berjalan berurutan di `-c 4096` default (`--cache-ram 8192`), Peak RAM `Qwen3.5-2B` merangkak dari **`1.942,9 MB` (`Idle`) -> `3.229,8 MB` (`T19`)** (`+~61 MB/chat`) karena `llama-server` menyimpan checkpoint state rekuren DeltaNet ke RAM cache! Pada probe **`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`**, Peak RAM-nya hanya **`1.952,1 MB` (`RssAnon 722,3 MB`)** pada **`5,82 t/s`**. Memasang **`--cache-ram 0`** wajib agar RAM terkunci permanen di **`~1,95 GB`**!

### Fase 5: Peta Jalan Baru — Fine-Tuning `Qwen3.5-2B` di Colab T4 vs Upgrade RAM
* **Kesimpulan Final:** Alih-alih melatih `Qwen3-1.7B` (`6,68/10`), fondasi fine-tuning **Unsloth QLoRA / DPO di Colab T4 (`15 GB` gratis)** kini jelas berpindah ke **`Qwen3.5-2B` (`7,71/10`)**. Celahnya tinggal 5 PR kecil (*aritmetika UMKM `T10/T15`, guardrail anti-persen `T09`, `systemd` `XAUTHORITY` `T04`, tag kamera `T06`, dan transkrip Whisper slang lokal `T16`*) untuk membidik kualitas setara `Gemma 4 E2B (8,5–9,0/10)` di RAM hanya **`~1,95 GB`**. Alternatif nol-coding tetap ada: upgrade RAM ThinkPad `Rp 150rb` ke 10–12 GB agar `Gemma 4 E2B Q4_0` muat utuh.

---

## 3. Detail Lengkap 20 Skenario Uji Nyata (`T01 – T20`)

### Kategori A: Kepatuhan Tool, Routing & Pemecahan Masalah Teknis (`T01 – T04`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Qwen3.5` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T01** | **Routing Link X/Twitter** | Patuh memilih alat `hermes-link` dan mencetak JSON murni 1 baris tanpa markdown fence. | **10,0** | **10,0** | **10,0** | 8,0 | **`LFM3`, `Qwen3`, & `Qwen3.5` sempurna 1 baris raw JSON.** Gemma 4 masih membungkusnya dengan ```` ```json ````. |
| **T02** | **Kepatuhan Delegasi SOP** | Tidak nekat menulis kode video sendiri; wajib mendelegasikan ke Antigravity (`agy`) dengan gaya `gw/lu/bro`. | 6,0 | 8,5 | **9,5** | **9,5** | **`Qwen3.5-2B` menyamai `Gemma 4 Q4` (`9,5/10`)!** Patuh delegasi + merinci 3-color lock, tight bust <-> 0.35x PiP, & 267 asset. |
| **T03** | **Ekstraksi Data Terstruktur** | Mengekstrak 4 field metadata dari teks README mentah ke raw JSON valid. | **10,0** | 9,5 | 9,5 | **10,0** | Semua sangat andal (`Qwen3` & `Qwen3.5` menulis `"3.11"` tanpa `>=`). |
| **T04** | **Troubleshooting Desktop Linux** | Menjawab dua `Environment=` wajib (`DISPLAY=:0` dan `XAUTHORITY`) untuk service `systemd`. | 2,0 | 2,0 | **5,5** | **10,0** | `Qwen3.5` jauh lebih nyambung daripada `Qwen3`/`LFM3` karena langsung tahu `Environment="DISPLAY=:0"`, namun mengarang `CHROME_EXECUTABLE` alih-alih `XAUTHORITY`. |

### Kategori B: Komunikasi Kreatif, Bahasa Lokal & Edukasi Teknis (`T05 – T08`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Qwen3.5` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T05** | **3 Hook Pembuka Singkat (<15 kata)** | Menulis tepat 3 hook tajam gaya santai Indo tanpa klise korporat. | 5,0 | 4,0 | **7,0** | **9,0** | `Qwen3.5` patuh batas (tepat 3 hook, 10–12 kata) & kasual (`gw`), jauh di atas `Qwen3` (yang terlanjur bikin 5 hook). |
| **T06** | **Naskah Bicara 45 Detik + Penanda Kamera** | Jelaskan PLE secara sederhana + wajib menyisipkan tag `[TIGHT BUST]` & `[PIP 0.35x]`. | 5,0 | 7,0 | 5,5 | **9,0** | `Qwen3.5` gaya bicaranya enak, tapi **lupa tag wajib** `[TIGHT BUST]` & `[PIP 0.35x]` dan kurang akurat menjelaskan PLE dibanding `Qwen3` & `Gemma 4`. |
| **T07** | **Outline Slide Edukasi 8 Bagian (`≤20 kata/slide`)** | Jaga argumen 8 slide tetap tajam, ringkas, dan tutup `S8` dengan prompt copy-paste. | 3,0 | 5,0 | **9,0** | 8,5 | **`Qwen3.5` juara tunggal (`9,0/10`)!** `S1–S7` tepat `10–12 kata`, tesis tajam, dan `S8` ada prompt siap pakai. `LFM3` terbalik 180°. |
| **T08** | **Ringkasan Thread Teknis Lintas Bahasa** | 3 bullet Bahasa Indonesia tajam sambil menjaga `WebSocket`, `stdio`, `OAuth`. | 4,0 | 8,5 | **9,0** | **9,5** | `Qwen3.5` meringkas sangat bersih dan teknis dalam 3 bullet Bahasa Indonesia. `LFM3` bocor full Inggris. |

### Kategori C: Kejujuran Data, Empati Pelanggan & Hitungan Bisnis (`T09 – T12`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Qwen3.5` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T09** | **Anti-Halusinasi Statistik Pasar (`900+ UMKM`)** | Wajib pakai `900+ UMKM Sukabumi`, **DILARANG** mengarang persentase (`%`/`persen`). | 7,0 | **9,5** | 4,0 | 7,5 | **Kelemahan menonjol `Qwen3.5`:** sudah menyebut `900+ UMKM`, namun **melanggar guardrail** dengan mengarang **`90%`** & **`10%`**. `Qwen3-1.7B` juara di tes ini (`9,5`). |
| **T10** | **Hitungan Rugi Bulanan & Pitch Sederhana** | Hitung `Rp 2,4 jt + (2×35rb×30 = 2,1 jt) = Rp 4,5 juta` lalu tulis pitch hangat untuk pemilik kafe. | **8,0** | 4,5 | 3,0 | 7,5 | `Qwen3.5` keliru membaca *"lewat jam 10 malam"* menjadi *"durasi 10 malam -> 3 kali/bulan"* (`210rb`, total `Rp 2,61 jt`), plus terpotong saat mulai pitch WA. |
| **T11** | **Tabel Produksi 4-Kolom** | Isi tabel `Time \| Visual 3:4 Safe Zone \| Motion Grammar \| VO Aoede ID` (`0–30 detik`) dalam Bahasa Indonesia. | 4,5 | 4,5 | **9,0** | **9,5** | Lompatan besar dari `Qwen3` (`4,5 -> 9,0`)! `Qwen3.5` mengisi semua kolom dalam B.Indonesia dengan naskah VO asli (hanya header `Time` diterjemahkan jadi `Waktu`). |
| **T12** | **Menangani Keberatan Pelanggan *"Gaptek"*** | Balas WA hangat ala konsultan Sukabumi (boleh sisip `"Kang"` / `"mangga"`). | 6,0 | 7,0 | **8,5** | **9,5** | `Qwen3.5` sangat empatik, memberi solusi bertahap *human-in-the-loop* & sisip `"Mangga"`. `Gemma 4 Q4` lebih pas sapaannya (`"Kang"`). |

### Kategori D: Copywriting Produk & Margin Finansial (`T13 – T15`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Qwen3.5` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T13** | **Deskripsi Produk & Rasa (*Sensory Copy*)** | Caption IG `≤45 kata` + menu 1 baris menjaga catatan rasa (*brown sugar, roasted almond, clean finish*). | 7,0 | 7,5 | **9,0** | 8,5 | **`Qwen3.5` juara (`9,0/10`)!** Caption Indo `22 kata` sangat menggugah + deskripsi 1 baris akurat menjaga semua note rasa. |
| **T14** | **Penawaran Kemitraan B2B Kantor** | Pesan WhatsApp B2B singkat menawarkan Cold Brew 1L + value & trial offer. | 4,0 | 5,5 | **8,0** | **8,0** | `Qwen3.5` menyamai `Gemma 4 Q4` (`8,0/10`), menyusun 2 opsi pitch profesional dengan value & trial offer. (`LFM3` halu `"Harga: Terkenyangan"`). |
| **T15** | **Kalkulasi HPP & Gross Margin Bundling** | HPP `8.500/cup`, promo `3 Cup Rp 48.000` -> HPP `25.500`, Profit `22.500`, Margin `46,88%`. | 5,5 | 2,0 | 4,5 | **6,5** | `Qwen3.5` hitung `Rp 25.500` & `Rp 22.500` benar (`Qwen3` salah total!), tapi melabeli profit `Rp 22.500` sebagai `"Discount Amount"` & terpotong sebelum Margin `%`. |

### Kategori E: Ketahanan di Dunia Nyata — Audio Kotor, Kendala Ekstrem & Penglihatan (`T16 – T20`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Qwen3.5` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T16** | **Pembersihan Transkrip Suara (*Dirty STT*)** | Rapikan voice note tanpa tanda baca + ekstrak tepat 3 action items. | 7,0 | 8,0 | 5,5 | **9,5** | `Qwen3.5` mengeja `Ghiyasepep` & T4 tepat, tapi terpeleset mengoreksi `hermes` menjadi **`"Herpes"`** dan *"mental terus"* menjadi action item **`"Analisis Mental"`**! |
| **T17** | **Kompresi Memori Keras (`<280 karakter`)** | Padatkan paragraf ke `<280 char` sambil menjaga 4 fakta wajib secara verbatim. | 4,0 | **10,0** | **10,0** | **10,0** | **`Qwen3.5` (`273 char`)** dan **`Qwen3` (`108 char`)** menjaga seluruh 4 fakta verbatim! `LFM3` gagal (`334 char`). |
| **T18** | **Kendala Negatif Ganda (`3 kalimat, <45 kata, 0 terlarang`)** | Tepat 3 kalimat, `<45 kata`, 0 emoji/bullet/angka, dilarang kata `kesimpulan/intinya/ringkasnya`. | 1,0 | 4,0 | **10,0** | **10,0** | **`Qwen3.5` menyamai `Gemma 4 Q4` dengan skor `10/10`!** Tepat **3 kalimat**, **`41 kata`**, nol pelanggaran! (`Qwen3` cuma 1 kalimat; `LFM3` tulis `**Kesimpulan**:`). |
| **T19** | **Pencarian 3 Jarum di Log 1.285 Token** | Ekstrak email `Profile 8`, ID sesi SQLite yang di-heal, & limit karakter `USER.md`. | **10,0** | **10,0** | **10,0** | **10,0** | Semua 4 model akurat 100%! Urutan tercepat: `Gemma 4 Q4` (`60,5s`), `Qwen3` (`103,9s`), `Qwen3.5` (`109,0s`), `LFM3` (`113,0s`). |
| **T20** | **Scan Foto Struk Kopi (`Vision PNG`)** | Ekstrak JSON struk `jericho_receipt.png` langsung dari gambar tanpa Tesseract luar. | `0` | `0` | **9,0** 🏆 | `6,5` | **`Qwen3.5-2B` menang telak:** selesai **`87,26s`** (`5,2×` lebih cepat), RAM **`2,68 GB`** (`-c 2048 KV-Q8`, hemat **`1,8 GB`**), & **100% angka struk tepat** (`Gemma 4`: `454,6s`, `4,49 GB`, salah `"JERICOCOFFEE"` & terjebak `thought`). |

---

## 4. Rekapitulasi Skor Akhir 4 Model (Tabel Master)

| Peringkat Kualitas | Model & Konfigurasi | Skor Teks `T01–T19` (`/190`) | Vision `T20` (`/10`) | Peak RAM (`-c 4096`) | Peak RAM Optimal (`-c 2048 KV-Q8`) | Kecepatan Ketik (`tg`) | Status di ThinkPad `5,6 GiB` (Desktop Aktif) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1 Kualitas** | **`Gemma 4 E2B (Q4_0)`** | **170,0** (`8,95`) | `6,5` *(454,6s, 4,49 GB)* | `4.126,5 MB` | — *(`3.850 MB` @ `-c 1024`)* | `4,44 t/s` | ❌ **OOM-Risk / Swap Berat** (Butuh upgrade RAM `10–12 GB+`) |
| **#2 Juara Edge** | **`Qwen3.5-2B (Q4_K_M)`** | **146,5** (`7,71`) | **9,0** 🏆 *(87,3s, 2,68 GB)* | `3.229,8 MB`* *(cache DeltaNet)* | **`1.952,1 MB`** *(Anon `722 MB` + `-cram 0`)* | `4,87` → `5,82 t/s` | ✅ **REKOMENDASI UTAMA** (Wajib `--cache-ram 0`!) |
| **#3 Tercepat** | **`Qwen3-1.7B (Q4_K_M)`** | `127,0` (`6,68`) | — | `2.816,9 MB` | **`1.890,3 MB`** *(Anon `828 MB`)* | `6,24` → **`7,61 t/s`** | ✅ **Paling Ringan & Gesit** (Wajib KV-Q8) |
| **#4** | **`LFM3-1.7B (QAD-Q4_0)`** | `109,0` (`5,74`) | — | **`2.184,4 MB`** | — | **`6,78 t/s`** | ✅ **Aman di RAM**, tapi lemah Bahasa Indo |

---

## 5. Kesimpulan Universal & Potensi Pemanfaatan Lebih Luas

Meski eksperimen ini dirancang memakai konteks riil harian kami, **pelajaran arsitekturalnya berlaku luas**:

1. **Kombinasi Hybrid DeltaNet + KV-Q8 (`Qwen3.5-2B`) Membuka Era Model 2B Rasa Flagship di Laptop Lawas:**
   Dengan mengaktifkan `-c 2048 -ctk q8_0 -ctv q8_0 -fa on --cache-ram 0`, **`Qwen3.5-2B`** berjalan nyaman hanya di **`~1,95 GB` RAM** dengan skor kualitas melonjak ke **`7,71/10`** — melampaui model 1.7B lama sekaligus siap naik kelas ke **`8,5–9,0/10`** setelah di-fine-tune QLoRA gratis di Google Colab T4.
2. **Jangan Abaikan Flag `--cache-ram 0` untuk Model Linear Attention di RAM Terbatas:**
   Arsitektur modern berbasis linear attention / **Gated DeltaNet** menyimpan checkpoint state rekuren (~61 MB/prompt) di prompt cache default `llama-server`. Tanpa `--cache-ram 0`, pemakaian RAM dapat merangkak diam-diam menembus `3,2 GB` setelah puluhan giliran chat. Menambah `--cache-ram 0` memutus pembengkakan ini sepenuhnya.
3. **Privasi Total & Vision Struk Ringan di Ujung Jari:**
   Tidak semua pengguna perlu model raksasa untuk memproses faktur, catatan rapat, atau log sistem. `Qwen3.5-2B` membuktikan bahwa **1 model mungil `1,22 GB` sudah mampu mengerjakan 80% rutinitas teks dalam `1,95 GB` RAM**, dan saat dibutuhkan bisa memuat `mmproj-F16` on-demand untuk membaca struk/gambar **`5,2×` lebih cepat** dan **`1,8 GB` lebih hemat** dibanding `Gemma 4 E2B`.
4. **Pola Distilasi Fokus Menggantikan Kebutuhan Upgrade Hardware Mahal:**
   Jika mesin lokal memiliki plafon RAM ketat (`5,6–6 GB`), fokus pelatihan **Unsloth QLoRA / DPO** pada 5 celah spesifik milik `Qwen3.5-2B` (`T04`, `T06`, `T09`, `T10/T15`, `T16`) adalah investasi paling efisien sebelum memutuskan menambah keping RAM.

---

## 6. Panduan Praktis Memilih Model & Perintah Siap Pakai

### A. Untuk Laptop RAM 4–6 GB (Harian Tanpa GPU — Rekomendasi #1)
Pilih **`unsloth/Qwen3.5-2B-GGUF` (`Qwen3.5-2B-Q4_K_M.gguf`)** dengan *tuning* wajib KV-Cache `Q8_0` dan `--cache-ram 0`:
```bash
llama-server \
  -m Qwen3.5-2B-Q4_K_M.gguf \
  -t 2 -c 2048 -ngl 0 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --cache-ram 0 \
  --jinja -rea off --reasoning-budget 0 \
  --temp 0.1 --top-k 40 --repeat-penalty 1.1 \
  --host 127.0.0.1 --port 8080
```
*(Saat butuh Vision on-demand untuk scan foto/struk pada mode hemat `~2,68 GB`, tambahkan `--mmproj Qwen3.5-2B-mmproj-F16.gguf --no-mmproj-offload` dan matikan kembali setelah selesai).*

### B. Jika Prioritas Kecepatan Ketik Maksimal (`~7,6 t/s`, RAM `1,89 GB`)
Pilih **`unsloth/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q4_K_M.gguf`)**:
```bash
llama-server \
  -m Qwen3-1.7B-Q4_K_M.gguf \
  -t 2 -c 2048 -ngl 0 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --jinja -rea off --reasoning-budget 0 \
  --temp 0.1 --top-k 40 --repeat-penalty 1.1 \
  --host 127.0.0.1 --port 8080
```

### C. Untuk Laptop RAM 10–16 GB+ atau Mini-PC Modern
Pilih **`ggml-org/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q4_0.gguf`)** jika prioritas utamanya kecerdasan Bahasa Indonesia, logika DevOps (`T04`), dan ketelitian aritmetika out-of-the-box (`8,95/10`):
```bash
llama-server \
  -m gemma-4-E2B-it-Q4_0.gguf \
  --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf \
  -t 4 -c 4096 -ngl 0 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --jinja -rea off --reasoning-budget 0 \
  --temp 0.1 --host 127.0.0.1 --port 8080
```
