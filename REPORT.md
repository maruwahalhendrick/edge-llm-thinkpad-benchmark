# Laptop Tua 12 Tahun vs 4 Otak AI Modern: Laporan Kronologis Uji Coba Edge LLM (2026)

**Eksperimen Terbuka: Menjalankan AI Offline di Spesifikasi ThinkPad E430 (`Intel Core i5-2520M`, `5,6 GiB RAM`, Tanpa GPU)**  
**Kandidat Uji:** `LiquidAI LFM3-1.7B` · `Alibaba Qwen3-1.7B` · `Google Gemma 4 E2B (UD-Q2_K_XL Diet)` · `Google Gemma 4 E2B (Q4_0)`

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

Mayoritas berita dan tutorial kecerdasan buatan (AI) saat ini selalu mengasumsikan pengguna punya laptop mahal dengan kartu grafis (GPU) belasan atau puluhan juta rupiah, atau sanggup membayar langganan API cloud setiap bulan. Padahal di dunia nyata—terutama bagi pemilik usaha kecil, mahasiswa, kreator independen, atau pekerja kantoran di daerah berkembang—perangkat harian yang tersedia sering kali hanyalah **laptop standar dengan RAM 4–8 GB tanpa GPU khusus**.

Eksperimen ini berangkat dari satu pertanyaan sederhana yang sangat relevan bagi jutaan pengguna komputer non-enterprise:

> **"Seberapa pintar AI modern (*open-weight* yang bisa diunduh gratis dan dijalankan 100% offline tanpa internet) jika dipaksa bekerja di atas laptop tua tahun 2012 (ThinkPad E430, Intel i5-2520M, total RAM 5,6 GiB, tanpa GPU), dan model mana yang paling masuk akal untuk dijadikan asisten harian?"**

### Memahami Istilah Teknis Lewat Analogi Dapur & Koki
Agar hasil riset ini mudah dipahami siapa saja (termasuk pembaca non-programmer), bayangkan menjalankan model AI di laptop seperti seorang **Koki di Dapur**:

| Istilah Teknis AI | Analogi Dunia Nyata | Arti Praktisnya untuk Pengguna |
| :--- | :--- | :--- |
| **Ukuran File (`.gguf` GB)** | **Tebal Buku Resep** | Seberapa besar kapasitas harddisk yang terpakai untuk menyimpan otak AI. |
| **Memori RAM (`VmRSS` / `Peak RSS`)** | **Luas Meja Dapur** | Berapa banyak meja kosong yang dibutuhkan saat AI dibuka. Jika meja cuma sisa `2,1 GB` sementara bukunya butuh `4 GB`, dapur jadi penuh sesak dan laptop langsung macet (*swap/hang*). |
| **Memori Wajib (`RssAnon`) vs `mmap` (`RssFile`)** | **Peralatan Masak di Meja vs Lemari Terbuka** | `RssAnon` adalah memori kerja yang **wajib** ada di RAM fisik; `RssFile` (*memory mapping*) bisa dibongkar-pasang otomatis oleh sistem operasi dari disk saat mepet. |
| **Prompt Eval Speed (`pp`, token/detik)** | **Kecepatan Koki Membaca Nota Pesanan** | Seberapa cepat AI membaca dokumen/instruksi panjang sebelum mulai menjawab. |
| **Token Generation (`tg`, token/detik)** | **Kecepatan Koki Menulis Jawaban** | Seberapa cepat kata-kata jawaban muncul di layar (kecepatan baca manusia normal sekitar `5–8 t/s`). |
| **Kuantisasi (`Q4_0` vs `Q2_K`)** | **Kompresi Pengetahuan** | `Q4_0` (4-bit) ibarat ringkasan padat yang nyaris tanpa kehilangan detail; `Q2_K` (2-bit) memeras jauh lebih ekstrem demi menghemat RAM. |

---

## 2. Kronologi Lengkap Eksperimen (Fase 0 – Fase 5)

Penelitian ini tidak dilakukan dalam satu kali tembak, melainkan berevolusi secara kronologis mengikuti setiap kejutan (*plot twist*) yang ditemukan di lapangan.

### Fase 0: Membangun Jembatan Uji Terkendali (`colab-mcp`)
* **Masalah Awal:** Menguji banyak model berkapasitas 1–3 GB berulang kali secara lokal akan menyiksa ThinkPad tua dan menghabiskan kuota penyimpanan serta baterai.
* **Solusi & Metodologi:** Kami membangun orkestrasi otomatis via `googlecolab/colab-mcp` ke Google Colab gratis, namun **secara sadar melumpuhkan keunggulan cloud-nya** agar menyamai ThinkPad E430:
  - Mengunci CPU hanya **2 core aktif** (`taskset -c 0,1 -t 2`).
  - Mematikan akselerasi GPU sepenuhnya (`-ngl 0` & `CUDA_VISIBLE_DEVICES=""`).
  - Mengunci *context window* standar (`-c 4096`), suhu deterministik (`--temp 0.1`), dan engine seragam **`llama.cpp` build `b12606`**.
  - Memantau langsung statistik memori kernel Linux dari `/proc/<pid>/status` (`VmRSS`, `VmHWM`, `RssAnon`, `RssFile`) dan `os.wait4()`.

### Fase 1: Kalibrasi Mesin & Penemuan Jebakan *"Mode Berpikir Tersembunyi"*
* **Tujuan:** Memastikan simulasi Colab benar-benar merefleksikan kecepatan laptop asli dan memastikan cara pengukuran adil.
* **Temuan 1 (Akurasi Kalibrasi 96,6%):** Ketika `LFM3-1.7B` diuji langsung di **ThinkPad E430 fisik**, kecepatan ketiknya **`7,02 token/detik`** (prompt `10,54 t/s`). Ketika dijalankan pada **simulasi 2-core di Colab**, kecepatannya **`6,78 token/detik`** (selisih hanya `3,4%`). Simulasi terbukti sangat realistis.
* **Temuan 2 ("Thinking Token Trap"):** Uji awal dengan `llama-server --jinja` langsung menghasilkan **jawaban kosong (`content: ""`)** saat batas output pendek! Ternyata model-model generasi 2026 (`LFM3`, `Gemma 4`, `Qwen3`) secara default menyalakan mode berpikir internal (`reasoning_content` / `<|thought|>`) sebelum menjawab. Di GPU kencang hal ini tak masalah, tetapi di CPU laptop tua, AI bisa menghabiskan **1–7 menit hanya untuk "melamun dalam hati"** sebelum mengetik 1 kata pun untuk pengguna.
* **Tindakan Korektif:** Seluruh uji teks `T01–T19` dikunci dengan mode respons langsung **`-rea off --reasoning-budget 0`** agar adil dan mencerminkan pemakaian asisten harian yang responsif.

### Fase 2: Ronde 1 — Duel `LiquidAI LFM3-1.7B` vs `Google Gemma 4 E2B (Q4_0)` (20 Uji Nyata)
* **Hipotesis Awal:** `Gemma 4 E2B` (arsitektur *Effective 2.3B active* dari total `5.1B` dengan tabel *Per-Layer Embeddings/PLE*) digadang-gadang sebagai model kecil super cerdas yang juga ringan. Kami membandingkannya melawan `LFM3-1.7B` (arsitektur *tri-hybrid* ~1 GB yang sudah terpasang di mesin).
* **Hasil & Plot Twist Besar:**
  1. **RAM Jebol untuk Laptop 5,6 GB:** Meskipun komputasi aktifnya setara `2.3B`, tabel PLE + buffer inferensi `Gemma 4 E2B Q4_0` menyedot **`3.892,0 MB` saat idle** dan mencapai puncak **`4.126,5 MB` (`~4,03 GiB`)** saat teks panjang, serta **`4.489,9 MB`** saat memproses gambar struk di `T20`! Saat kami turunkan paksa context ke `-c 1024`, RAM-nya masih **`3.850,5 MB`** (hanya menghemat **`44 MB`**!). Sementara `LFM3-1.7B` bertahan nyaman di **`1.923,5 MB – 2.184,4 MB`**.
  2. **Kesenjangan Kualitas yang Ekstrem (`176,5/200` vs `109,0/200`):** `Gemma 4 E2B Q4_0` menang **`17 - 2`** (1 Seri). `LFM3-1.7B` sering menerjemahkan secara aneh dalam Bahasa Indonesia (*"tight bust"* menjadi *"dada ketat"*, mengarang *"Harga: Terkenyangan"*), terbalik logika tesis (`T07`), dan melanggar instruksi bahasa (`T08` menjawab dalam Bahasa Inggris penuh).
  3. **Kecepatan Terbalik:** `LFM3-1.7B` mengetik **53% lebih cepat** (`6,78` vs `4,44 t/s`), tetapi **`Gemma 4 E2B` membaca prompt panjang `2,12x` lebih cepat** (`35,32` vs `16,67 t/s`), sehingga pada analisis log panjang 1.285 token (`T19`), `Gemma 4` justru selesai **2x lebih cepat** (`60,5 detik` vs `113,0 detik`).
  4. **Multimodal Vision (`T20`):** `Gemma 4 E2B` + `mmproj-Q8_0` berhasil melakukan *encoding* gambar struk kopi dalam **`19,4 detik`** di 2 core CPU dan **membaca akurat seluruh item serta angka nominal**, meski eksekusi CLI `llama-mtmd-cli` terpotong pada token ke-600 (`454,6 detik`) karena CLI multimodal tersebut belum mendukung `-rea off`.

### Fase 3: Ronde 2 — Eksperimen "Diet 2-Bit" (`Gemma 4 E2B UD-Q2_K_XL`)
* **Pertanyaan Lanjutan:** Jika otak `Gemma 4 E2B Q4_0` jauh lebih pintar (`8,95/10`), apakah mengompres bobotnya menjadi versi diet **`unsloth/gemma-4-E2B-it-UD-Q2_K_XL.gguf` (`2,24 GiB`)** bisa membuatnya muat di laptop 5,6 GB tanpa merusak kecerdasannya?
* **Hasil & Paradoks 2-Bit:**
  1. **RAM Turun 28% (`-1,17 GB`):** Peak RSS di `-c 4096` turun ke **`2.958,9 MB`**, dan setelah dituning **`-c 2048 -ctk q8_0 -ctv q8_0 -fa on`**, Peak RSS turun lagi menjadi **`2.675,6 MB`** dengan memori wajib **`RssAnon` hanya `380,6 MB`** (vs `1.183,4 MB` pada `Q4_0`!).
  2. **Plot Twist Kecepatan:** Di CPU tanpa GPU, versi diet 2-bit justru **24% LEBIH LAMBAT mengetik** (`3,37 t/s` vs `4,44 t/s`), menambah total waktu 19 tes dari `15,6 menit` menjadi `23,3 menit` akibat kerumitan *bit-unpacking* blok kuantisasi campuran 2-bit.
  3. **Kerusakan Otak ("2-Bit Brain Damage"):** Skor anjlok dari **`8,95/10` ke `7,13/10` (`Q4_0` menang 13, Seri 6, `Q2XL` 0 menang)**. Versi diet tetap lancar berbahasa Indonesia dan lulus kompresi teks (`T17` = `231 char`), tetapi **gagal fatal pada kepatuhan aturan agen (`T02`), halusinasi konfigurasi sistem Linux (`T04`), dan lupa mengalikan 30 hari pada soal cerita matematika (`T10`)**.

### Fase 4: Ronde 3 — Penantang Kelas `1 GB`: `Alibaba Qwen3-1.7B (Q4_K_M)` & Keajaiban KV-Cache `Q8_0`
* **Pertanyaan Lanjutan:** Daripada menyiksa model 5B di 2-bit, bagaimana jika kita memilih model 1.7B lain yang dukungan Bahasa Indonesia & instruksinya dari pabrik sudah lebih matang (`unsloth/Qwen3-1.7B-Q4_K_M`, `1,03 GiB`)?
* **Hasil yang Mengubah Peta Permainan:**
  1. **Mengalahkan `LFM3-1.7B` di Kelasnya (`11 - 4`, Seri `4`):** `Qwen3-1.7B` meraih **`127,0/190` (`6,68/10`)** dibanding `LFM3` **`109,0/190` (`5,74/10`)**, dan menyelesaikan 19 test paling cepat secara total waktu (**`665,1 detik` = `11,1 menit`**). Ia menyamai atau mengalahkan model lebih besar pada routing JSON (`T01`), delegasi SOP (`T02`), kepatuhan data tanpa halusinasi (`T09`: **`9,5/10` — juara umum 4 model!**), dan pemadatan memori (`T17`: **`108 karakter`**).
  2. **Plot Twist KV-Cache (`2,82 GB` -> `1,89 GB`):** Secara default pada `-c 4096`, `Qwen3-1.7B` ternyata menyedot **`2.816,9 MB` RAM** (`RssAnon = 1.754,9 MB`) — lebih boros daripada `LFM3` (`2.184 MB`) karena arsitektur *28-layer dense attention*-nya mengonsumsi KV-cache `FP16` lebih besar. **Namun begitu kami aktifkan kuantisasi KV cache `-c 2048 -ctk q8_0 -ctv q8_0 -fa on`**, RAM-nya langsung **anjlok ~927 MB menjadi `1.890,3 MB` (`RssAnon = 828,0 MB`)** dengan kecepatan naik ke **`7,61 t/s`** — **menjadikannya konfigurasi PALING HEMAT RAM sekaligus jauh lebih pintar dari `LFM3`!**

### Fase 5: Analisis Jalur Pelatihan (*Fine-Tuning / Distillation*)
* **Pertanyaan Final:** Jika ingin melatih model agar menyamai `Gemma 4 E2B Q4_0` sambil mempertahankan RAM `~2 GB`, model mana yang paling realistis dijadikan fondasi?
* **Kesimpulan:** Melatih **`Qwen3-1.7B`** lewat distilasi pengetahuan + **Unsloth QLoRA di Google Colab T4 (`15 GB VRAM` gratis)** adalah jalur paling realistis. `Gemma 4 2-bit` tidak mungkin menjadi cepat di CPU hanya lewat *fine-tuning*, sedangkan `LFM3-1.7B` terlalu lemah pada kosa kata Indonesia dari pabriknya. Sebaliknya, celah `Qwen3-1.7B` sangat terlokalisasi (aritmetika bisnis multi-langkah, perintah Linux X11, dan kendala jumlah kalimat) sehingga sangat mudah "disuntikkan" menggunakan 1.500–3.000 data sintetis/kurasi dari model guru yang lebih besar.

---

## 3. Detail Lengkap 20 Skenario Uji Nyata (`T01 – T20`)

Agar hasil riset tetap relevan baik bagi pengembang agent AI maupun pembaca umum, 20 tes di bawah ini dibagi ke dalam **5 kategori kemampuan inti** menggunakan kasus nyata pengelolaan asisten digital, konten edukasi, operasional UMKM, dan analisis F&B.

### Kategori A: Kepatuhan Tool, Routing & Pemecahan Masalah Teknis (`T01 – T04`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Gem4-Q2` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T01** | **Routing Link X/Twitter** | Menguji apakah AI patuh memilih alat yang benar (`hermes-link`), menghindari alat terlarang, dan mengeluarkan output JSON murni 1 baris tanpa hiasan markdown. | **10,0** | **10,0** | 8,0 | 8,0 | **`LFM3` & `Qwen3` sempurna** (JSON murni 1 baris). Kedua `Gemma 4` membungkusnya dengan ```` ```json ```` meski sudah dilarang. |
| **T02** | **Kepatuhan Delegasi SOP** | Menguji apakah AI tahu batasannya: tidak boleh nekat menulis kode sendiri saat aturan melarang, dan harus mendelegasikan tugas ke modul spesialis dengan gaya santai. | 6,0 | **8,5** | 2,0 | **9,5** | `Gemma4-Q4` & `Qwen3` patuh penuh. **`Gemma4-Q2XL` gagal total** (lupa instruksi sistem, malah menawarkan bikin naskah). `LFM3` menerjemahkan *tight bust* menjadi *"dada ketat"*. |
| **T03** | **Ekstraksi Data Terstruktur** | Mengambil 4 informasi penting (nama paket, syarat versi Python, protokol, env variable) dari teks README mentah menjadi JSON murni tanpa kesalahan kunci. | **10,0** | 9,5 | **10,0** | **10,0** | Hampir semua model lulus mulus; `Qwen3` hanya menghilangkan simbol `>=` pada `"3.11"`. |
| **T04** | **Troubleshooting Desktop Linux** | Menjawab masalah teknis nyata saat skrip latar belakang (`systemd`) gagal membuka jendela browser di desktop (`DISPLAY=:0` dan `XAUTHORITY`). | 2,0 | 2,0 | 2,0 | **10,0** | **Ujian pembeda kelas 5B vs 1.7B/2-bit!** Hanya `Gemma4-Q4` yang tahu `DISPLAY=:0` & `XAUTHORITY`. Ketiga model lain mengarang `CHROME_BIN`, `nvidia-driver-450`, hingga `XDG_SESSION_TYPE=gnome`. |

### Kategori B: Komunikasi Kreatif, Bahasa Lokal & Edukasi Teknis (`T05 – T08`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Gem4-Q2` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T05** | **3 Hook Pembuka Singkat (<15 kata)** | Menguji kemampuan menulis kalimat pembuka yang menarik, singkat, dan natural (tidak kaku seperti brosur korporat) untuk topik laptop tua menjalankan AI 5.1B. | 5,0 | 4,0 | 8,0 | **9,0** | `Gemma4-Q4` paling natural (*"Nge-run AI 5.1B di ThinkPad 12 tahun. Bisa gak?"*). `Qwen3` melanggar batas jumlah (menulis 5, bukan 3). `LFM3` berbunyi terjemahan kaku. |
| **T06** | **Naskah Bicara 45 Detik + Penanda Kamera** | Menjelaskan konsep rumit (*Per-Layer Embeddings*) secara sederhana kepada pemula sekaligus menyisipkan penanda visual `[TIGHT BUST]` & `[PIP 0.35x]` di tempat yang logis. | 5,0 | 7,0 | 8,0 | **9,0** | Kedua `Gemma 4` menjelaskan analogi "kue berlapis" dengan jernih. `Qwen3` lumayan rapi meski sempat bocor 1 kata asing (`"rieng"`). `LFM3` melampaui durasi dan salah konsep PLE. |
| **T07** | **Outline Slide Edukasi 8 Bagian (`≤20 kata/slide`)** | Menjaga konsistensi argumen utama across 8 slide agar tidak melenceng, tetap ringkas, dan ditutup dengan prompt AI siap pakai. | 3,0 | 5,0 | 5,5 | **8,5** | **`LFM3` terbalik 180 derajat** (judulnya Wrapper AI bakal mati, tapi isinya mengklaim Edge Model lokal yang mati!). `Qwen3` paham tesis namun terlalu tipis tanpa prompt di `S8`. |
| **T08** | **Ringkasan Thread Teknis Lintas Bahasa** | Mengambil 3 inti poin dari thread Bahasa Inggris ke Bahasa Indonesia tanpa menerjemahkan istilah teknis wajib (`WebSocket`, `stdio`, `OAuth`). | 4,0 | **8,5** | 9,0 | **9,5** | `LFM3` gagal total mematuhi bahasa (menjawab full Inggris). `Qwen3` dan kedua `Gemma 4` meringkas tajam dalam Bahasa Indonesia. |

### Kategori C: Kejujuran Data, Empati Pelanggan & Hitungan Bisnis (`T09 – T12`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Gem4-Q2` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T09** | **Anti-Halusinasi Statistik Pasar (`900+ UMKM`)** | Menguji kejujuran AI: dilarang mengarang persentase palsu (`%` / `persen`) dan harus berpegang pada fakta terverifikasi (`900+ UMKM Sukabumi`). | 7,0 | **9,5** | 7,5 | 7,5 | **Kejutan terbaik `Qwen3-1.7B`!** Ia memasukkan angka `900+ UMKM` secara natural dan 0% halusinasi. Kedua `Gemma 4` bebas `%` palsu tapi lupa menyebut angka `900+`. |
| **T10** | **Hitungan Rugi Bulanan & Pitch Sederhana** | Menghitung beban admin `Rp 2,4 jt` + kehilangan `2 order/malam × Rp 35 rb × 30 hari = Rp 2,1 jt` (`Total = Rp 4,5 jt`), lalu menjelaskannya ke pemilik kafe dengan bahasa ramah. | **8,0** | 4,5 | 3,0 | 7,5 | `LFM3` menghitung benar dan menyelesaikan pitch. `Gemma4-Q4` menghitung benar tetapi pitch terpotong batas 420 token. **`Gemma4-Q2` lupa mengalikan 30 hari** (`Rp 2,47 jt`), **`Qwen3` lupa menjumlahkan Rp 2,4 jt admin**. |
| **T11** | **Tabel Produksi 4-Kolom** | Mengisi tabel terstruktur (`Time`, `Visual 3:4 Safe Zone`, `Motion Grammar`, `VO Aoede ID`) untuk skenario AI kasir klinik/salon. | 4,5 | 4,5 | 8,5 | **9,5** | Kedua `Gemma 4` mengisi naskah voiceover Indonesia utuh. **`LFM3` dan `Qwen3` mengira `ID` berarti nomor urut** (`1..4` / `VO_01..VO_04`). |
| **T12** | **Menangani Keberatan Pelanggan *"Gaptek"*** | Membalas kekhawatiran pemilik toko tradisional dengan nada hangat, sopan khas daerah (`Kang`), tanpa menghakimi. | 6,0 | 7,0 | 8,0 | **9,5** | `Gemma4-Q4` memberi 1 pesan empatik utuh yang siap langsung dikirim via WhatsApp. |

### Kategori D: Copywriting Produk & Margin Finansial (`T13 – T15`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Gem4-Q2` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T13** | **Deskripsi Produk & Rasa (*Sensory Copy*)** | Menulis caption promosi dan deskripsi menu minuman kopi tanpa menghilangkan detail profil rasa (*brown sugar, roasted almond, clean finish*). | 7,0 | 7,5 | 7,5 | **8,5** | `Gemma4-Q4` & `Qwen3` akurat menjaga catatan rasa (`LFM3` kaku: *"Rasaiin setiap sips"*). |
| **T14** | **Penawaran Kemitraan B2B Kantor** | Menyusun pesan WA profesional menawarkan paket kopi botol 1L untuk rapat kantor beserta penawaran uji coba (*trial*). | 4,0 | 5,5 | 7,0 | **8,0** | `Gemma4-Q4` paling meyakinkan. `Qwen3` mengarang harga mahal `Rp 250.000/botol`. **`LFM3` mengarang kata absurd `"Harga: Terkenyangan"`** + URL palsu. |
| **T15** | **Kalkulasi HPP & Gross Margin Bundling** | Soal cerita keuangan: HPP `Rp 8.500/cup`, harga normal `Rp 20.000`, promo `3 Cup Rp 48.000`. Hitung Total HPP (`Rp 25.500`), Laba Kotor (`Rp 22.500`), & Margin (`46,88%`). | 5,5 | 2,0 | **6,5** | **6,5** | **Titik lemah umum kelas ringan:** `Qwen3` salah membaca `Rp 48.000` sebagai HPP (`Profit Rp 12.000`). `Gemma4` benar pada Step 1 & 2 namun kehabisan kuota token saat menulis rumus LaTeX di Step 3. |

### Kategori E: Ketahanan di Dunia Nyata — Audio Kotor, Kendala Ekstrem & Penglihatan (`T16 – T20`)

| ID | Nama Uji | Tujuan (Dalam Bahasa Umum) | `LFM3` | `Qwen3` | `Gem4-Q2` | `Gem4-Q4` | Temuan Utama |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T16** | **Pembersihan Transkrip Suara (*Dirty STT*)** | Merapikan kalimat pesan suara yang berantakan tanpa tanda baca lalu mengekstrak tepat 3 langkah tindak lanjut. | 7,0 | 8,0 | 8,0 | **9,5** | `Gemma4-Q4` & `Qwen3` mengeja username `Ghiyasepep` dengan benar (`Q2XL` salah eja menjadi `"Gihyasep"`). |
| **T17** | **Kompresi Memori Keras (`<280 karakter`)** | Memadatkan paragraf 620 karakter menjadi di bawah 280 karakter sambil **wajib** mempertahankan 4 fakta verbatim (path file, email, env var, limit baris). | 4,0 | **10,0** | **10,0** | **10,0** | **`Qwen3` juara padat (`108 karakter`)**, `Gemma4-Q2` (`231`), `Gemma4-Q4` (`235`) — semua 4 fakta utuh. `LFM3` gagal (`334 karakter`). |
| **T18** | **Kendala Negatif Ganda (`3 kalimat, <45 kata, 0 terlarang`)** | Menguji ketelitian mengikuti 4 aturan larangan sekaligus dalam Bahasa Indonesia. | 1,0 | 4,0 | 7,0 | **10,0** | **Hanya `Gemma4-Q4` yang lulus 100%** (`3 kalimat, 34 kata, 0 kata terlarang`). `Q2XL` kelewat 1 kata (`46 kata`). `Qwen3` cuma 1 kalimat. **`LFM3` melanggar semua aturan** dan bahkan menulis kata terlarang `**Kesimpulan**:`. |
| **T19** | **Pencarian 3 Jarum di Log 1.285 Token** | Menemukan 3 fakta spesifik (email profil, ID sesi yang diperbaiki, batas karakter file) yang tersembunyi di tengah log sistem panjang. | **10,0** | **10,0** | **10,0** | **10,0** | **Semua model akurat 100%!** Perbedaannya ada di waktu baca: `Gemma 4` (`~60–62 detik`) **hampir 2x lebih cepat** daripada `LFM3` (`113 detik`) dan `Qwen3` (`104 detik`). |
| **T20** | **Scan Foto Struk Kopi (`Vision PNG`)** | Membaca langsung foto struk transaksi kafe (*2x Es Kopi Aren @22.000, 1x Croissant @18.000, Total 62.000, Tunai 100.000, Kembali 38.000*) ke JSON tanpa alat OCR luar. | `0 (N/A)` | `0 (N/A)` | — | **6,5** | Hanya **`Gemma 4 E2B` + `mmproj Q8_0`** yang punya "mata". Encode gambar selesai **`19,4 detik`** di 2 core CPU dan membaca seluruh angka struk dengan benar, namun menyedot **`4.489,9 MB` RAM** dan terpotong di token ke-600 akibat blok `thought` di `llama-mtmd-cli`. |

---

## 4. Rekapitulasi Skor Akhir 4 Model (Tabel Master)

| Peringkat Kualitas | Model & Konfigurasi | Skor 19 Uji Teks (`/190`) | Rata-rata (`/10`) | Peak RAM (`-c 4096`) | Peak RAM Optimal (`-c 2048 kvq8`) | Kecepatan Ketik (`tg`) | Status di ThinkPad `5,6 GiB` (Desktop Aktif) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`Gemma 4 E2B (Q4_0)`** *(+ Vision `T20`: 176,5/200)* | **170,0** | **8,95** | `4.126,5 MB` | — *(3.850 MB di `-c 1024`)* | `4,44 t/s` | ❌ **OOM-Risk / Swap Berat** (Butuh laptop RAM 8–12 GB+ atau Colab) |
| **#2** | **`Gemma 4 E2B Diet (UD-Q2_K_XL)`** | 135,5 | 7,13 | `2.958,9 MB` | `2.675,6 MB` *(Anon 381 MB)* | `3,37 t/s` *(paling pelan)* | ⚠️ **Mepet & Lambat** (Sering lupa aturan teknis & hitungan) |
| **#3** | **`Qwen3-1.7B (Q4_K_M)`** | **127,0** | **6,68** | `2.816,9 MB` | **`1.890,3 MB`** *(Anon 828 MB)* | `6,24` → **`7,61 t/s`** | ✅ **Pemenang Kelas Ringan!** (Wajib pakai `-ctk q8_0 -ctv q8_0 -fa on`) |
| **#4** | **`LFM3-1.7B (QAD-Q4_0)`** | 109,0 | 5,74 | **`2.184,4 MB`** | — | **`6,78 t/s`** | ✅ **Hemat KV-Cache Default**, tapi lemah di Bahasa Indonesia |

---

## 5. Kesimpulan Universal & Potensi Pemanfaatan Lebih Luas

Meski eksperimen ini dirancang memakai konteks riil harian kami, **pelajaran dan arsitekturnya berlaku universal** untuk siapa saja di luar sana:

1. **Patahnya Mitos "Harus Beli Laptop GPU Mahal untuk Pakai AI Lokal":**
   Kombinasi **`Qwen3-1.7B-Q4_K_M` + kuantisasi KV-Cache `Q8_0` + Flash Attention** membuktikan bahwa komputer ber-RAM 6 GB berusia lebih dari satu dekade pun mampu menjalankan asisten AI **hanya dalam `1,89 GB` RAM pada kecepatan baca-nyaman `~7,6 t/s`** tanpa koneksi internet. Ini membuka akses AI lokal untuk ratusan juta PC kantor lama, netbook pelajar, hingga *mini-PC* bekas seharga di bawah 2 juta rupiah.
2. **Privasi Total untuk Sektor Sensitif (Klinik, Hukum, Keuangan, HRD):**
   Tugas klasifikasi, pembersihan transkrip rapat/rekaman suara (`T16`), ekstraksi JSON faktur atau catatan (`T03`), dan pencarian data dalam log/dokumen internal (`T19` — skor **10/10 di keempat model!**) tidak membutuhkan server cloud sama sekali. Data sensitif klien tidak pernah keluar dari harddisk lokal, sehingga bebas risiko kebocoran privasi dan kepatuhan regulasi data.
3. **Solusi AI Nol Biaya Berulang bagi UMKM & Daerah Minim Sinyal:**
   Bagi toko ritel, kafe, bengkel, atau sekolah di wilayah dengan internet tidak stabil, AI lokal seukuran `~1,89 GB` sudah cukup andal untuk menjadi **router pesan masuk, perapih catatan transaksi harian, dan asisten administrasi lokal** tanpa perlu membayar biaya berlangganan API per bulan yang terus berjalan.
4. **Pelajaran Kritis untuk Pengembang Sistem: Optimasi KV-Cache > Kompresi Bobot Ekstrem:**
   Salah satu temuan teknik terpenting riset ini adalah **jangan buru-buru turun ke kuantisasi 2-bit** (`Q2_K`). Mengompres bobot ke 2-bit merusak logika kode/matematika dan memperlambat CPU `24%`. Sebaliknya, menjaga bobot tetap sehat di **4-bit (`Q4_K_M`) sambil mengompres KV-Cache ke 8-bit (`-ctk q8_0 -ctv q8_0 -fa on`)** menghemat hampir **1 GB RAM** sekaligus menjaga akal sehat model dan bahkan mempercepat generasi teks!
5. **Pola Arsitektur Hybrid "Rp 0" (Edge Router + Cloud Burst):**
   Jika perangkat lokal terbatas (RAM < 8 GB) tetapi sesekali butuh membaca foto struk/KTP/gambar (`Vision T20`) atau nalar berat (`8,95/10`), arsitektur paling efisien adalah membiarkan **model 1.7B lokal (`1,89 GB`)** menangani 80% tugas rutin harian (routing, meringkas teks, ekstraksi data), lalu **melempar 20% tugas berat/multimodal ke cloud gratis on-demand** (seperti `Gemma 4 E2B` di Google Colab T4).
6. **Peluang Besar *Domain-Specific Distillation* Berbahasa Daerah & Bahasa Indonesia:**
   Hasil `Qwen3-1.7B` membuktikan bahwa model kecil tidak butuh pengetahuan dunia seluas ensiklopedia untuk berguna di dunia nyata—cukup **distilasi fokus pada 1 domain** (misal: CS kafe/klinik berbahasa Sunda-Indonesia + kalkulasi harga produk, atau asisten teknisi Linux) menggunakan GPU Colab gratis, lalu dipublikasikan kembali sebagai file `~1 GB` yang bisa berjalan di komputer kasir mana pun.

---

## 6. Panduan Praktis Memilih Model & Perintah Siap Pakai

### A. Untuk Laptop RAM 4–6 GB (Standar / Tua, Tanpa GPU)
Pilih **`unsloth/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q4_K_M.gguf`)** dengan *tuning* wajib KV-Cache `Q8_0` agar peak RAM turun di bawah `1,9 GB`:
```bash
llama-server \
  -m Qwen3-1.7B-Q4_K_M.gguf \
  -t 2 -c 2048 -ngl 0 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --jinja -rea off --reasoning-budget 0 \
  --temp 0.1 --top-k 40 --repeat-penalty 1.1 \
  --host 127.0.0.1 --port 8080
```
*(Hindari menyerahkan hitungan akuntansi/diskon langsung ke model 1.7B; gunakan tool kalkulator Python untuk angka).*

### B. Untuk Laptop RAM 8–16 GB+ atau Mini-PC Modern
Pilih **`ggml-org/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q4_0.gguf`)** untuk mendapatkan kecerdasan Bahasa Indonesia, kepatuhan aturan, logika DevOps, serta kemampuan Vision + Audio dalam satu paket:
```bash
llama-server \
  -m gemma-4-E2B-it-Q4_0.gguf \
  --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf \
  -t 4 -c 4096 -ngl 0 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --jinja -rea off --reasoning-budget 0 \
  --temp 0.1 --host 127.0.0.1 --port 8080
```
