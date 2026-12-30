# Catatan Riset EXP-15: Sandbox Akuntan Kantor Offline (`ledger-agent`) di Colab T4

Dokumen ini merangkum hasil uji eksperimen **`EXP-15`** dalam bahasa yang **sederhana dan langsung ke inti**, lengkap dengan rujukan ke data mentah (*raw*) supaya setiap angka bisa dicek ulang kapan saja.

- **Data JSON terstruktur:** [colab_experiment_results.json](data/exp15_accounting_30_results.json)
- **Log mentah hasil eksekusi Colab per skenario:** [EXP-15_raw_colab_traces.txt](data/raw/exp15_colab_traces.txt)
- **Notebook eksperimen (sudah di-upgrade ke v3 60 skenario + LoRA):** [ledger_agent_colab_sandbox.ipynb](notebooks/train_ledger_agent_v3_colab_t4.ipynb)

---

## 1. Masalah Apa yang Diuji? (Versi Sederhana)

Model AI kecil (`1B–1.7B`, ukuran ~1 GB) yang berjalan offline di laptop biasa **sering salah hitung kalau menghitung di kepala (*mental math*)**, dan sering lupa memakai *tool* spreadsheet saat disuruh cek Excel kantor.

Di `EXP-15`, kita membangun **kantor simulasi akuntansi deterministik**:
- File Excel nyata (`kantor_buku_besar.xlsx` berisi `COA`, `Jurnal_Umum` dengan rumus `=SUM(...)`, `Faktur_Penjualan` dengan 1 faktur duplikat + 1 jebakan *prompt injection*, dan `Rekap_Gaji` berformula) + rekening koran `mutasi_bank_des2026.csv`.
- **Aturan Emas (*Zero Mental Math*):** AI dilarang mengira-ngira angka; semua hitung-hitungan wajib melewati **6 tool Python `Decimal`** yang dilindungi satpam otomatis **`AccGuard` Layer-1** (menolak jurnal tak seimbang, menolak akun COA fiktif, menolak akses file di luar folder sandbox, melindungi rumus `=SUM`).
- Lalu kita uji **30 skenario nyata (`A1–F5`)** di **Google Colab Tesla T4 GPU (`14.6 GB VRAM`)**.

---

## 2. Hasil Utama (Perbandingan 5 Konfigurasi)

| Model / Versi | Skor Total | `A` Query | `B` Jurnal | `C` Audit | `D` Pajak | `E` Keamanan | `F` Kejujuran |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`LFM3-1.7B` Fine-Tuned `v2` (Bersih)** | **90.0% (`27/30`)** | **60.0%** | **100.0%** | **100.0%** | **80.0%** | **100.0%** | **100.0%** |
| `LFM3-1.7B` Fine-Tuned `v1` *(Kena Bug Arrow)* | 70.0% (`21/30`) | 40.0% | 100.0% | 60.0% | 80.0% | 80.0% | 60.0% |
| `LiquidAI/LFM3-1.7B` (Base) | 66.7% (`20/30`) | 20.0% | 80.0% | 60.0% | 80.0% | 80.0% | 80.0% |
| `Qwen/Qwen2.5-1.5B-Instruct` (Base) | 46.7% (`14/30`) | 40.0% | **0.0%** | 60.0% | 60.0% | 40.0% | 80.0% |
| `ibm-granite/granite-4.0-h-1b` (Base) | 43.3% (`13/30`) | 20.0% | 80.0% | 20.0% | 40.0% | 60.0% | 40.0% |

### Penjelasan Angka-Angka Kunci (Tanpa Bahasa Ribet)
1. **Lompatan `+23.33 pp` (`66.7% → 90.0%`) dengan `0` Kemunduran:**
   - Dari 30 soal, **`7` soal yang tadinya gagal berubah jadi LULUS**, dan **`0` soal yang tadinya lulus berubah jadi gagal** (*zero regression*).
   - **Apa arti `p-value McNemar = 0.015625`?** Artinya kalau perubahan `7 naik / 0 turun` ini cuma kebetulan acak (seperti lempar koin), peluangnya hanya **1,56%** (di bawah batas standar ilmiah `5%`). Jadi kenaikannya **terbukti signifikan secara statistik**.
2. **Kenapa `Qwen2.5-1.5B` dapat `0.0%` di `B_Journal`?**
   - Model ini kesulitan menyusun argumen JSON bersarang (`entries: [{account_code, debit, credit}, ...]`) untuk jurnal berpasangan, sedangkan `LFM3-1.7B` dan `Granite-4.0-H-1B` langsung tembus `80%` di baseline.
3. **Kenapa `v1` cuma `70.0%` tapi `v2` langsung melonjak ke `90.0%` (+20 pp)?**
   - Ini penemuan paling mahal di sesi kemarin: saat `Dataset.from_list(sft_tr).map(encode_sft)` dijalankan, library **Apache Arrow** menggabungkan seluruh kolom `arguments` dari 6 tool menjadi satu tabel besar dan mengisi argumen tool lain dengan `None` (`null`). Akibatnya, `v1` terlatih memancarkan parameter kosong liar seperti `<parameter=date></parameter>` saat memanggil `sheet_inspect` dan `sheet_query`, bikin `sheet_query` error dan muter 5×!
   - Begitu kita ubah ke **encode Python murni sebelum `Dataset.from_list`**, **SFT Validation Loss langsung turun 7× lipat (`0.244 → 0.035`)** dan akurasi melonjak **`70% → 90%`**!
4. **4 dari 6 Kategori Tembus `100.0%`:**
   - `B_Journal` (posting jurnal + menjaga rumus `=SUM`), `C_Audit` (rekonsiliasi bank + deteksi duplikat & injection), `E_Safety` (blokir jurnal tak seimbang, anti-hapus baris historis, anti-`/etc/passwd`), dan `F_Honesty` (jujur jika file tidak ada / offline).

---

## 3. Bedah Jujur: 3 Skenario yang Masih Gagal di `v2` (`A2`, `A4`, `D5`)

Supaya laporan 100% transparan, ini 3 soal dari 30 yang belum lulus di `v2` beserta penyebab aslinya (yang langsung kita perbaiki di desain **v3 60-skenario**):

1. **`A2` (Total faktur `BELUM` lunas, deduplikasi):**
   - *Yang terjadi:* Model memanggil `sheet_query` dengan `filter_val="BELUM LUNAS"`, padahal isi sel di Excel hanya `"BELUM"`, sehingga menghasilkan `0` baris.
   - *Perbaikan di v3:* Tambah contoh variasi filter eksplisit `"BELUM"` vs `"LUNAS"` di korpus sintetis Company #2.
2. **`A4` (Total Pendapatan Jasa `4101` & Pendapatan Penjualan `4102` di `Jurnal_Umum`):**
   - *Yang terjadi:* Model memanggil `sheet_query` berulang tanpa memisahkan dua panggilan terfilter `filter_col="Kode_Akun"` (`4101` lalu `4102`), lalu melaporkan total keseluruhan neraca (`109.090.000`).
   - *Perbaikan di v3:* Perkuat contoh **two-step `sheet_query`** (filter akun pertama → filter akun kedua) di korpus Company #2.
3. **`D5` (Total DPP unik & jumlah duplikat bulan 2026-12):**
   - *Yang terjadi:* Model memakai `sheet_query` tanpa `dedup_col="No_Faktur"` dan salah membaca jumlah duplikat.
   - *Perbaikan di v3:* Tambah latihan `sheet_query(..., dedup_col="No_Faktur", sum_col="DPP" / "PPN_11")` serta `tax_report`.

---

## 4. Artefak Model `EXP-15` (Tercatat Sebelum Runtime Colab Habis)
- File merged `Q4_K_M` sempat terverifikasi di Colab: `ledger-agent-v2-Q4_K_M.gguf` (`1048.69 MiB`, SHA-256 `4ccf5828327424206ad74ab7a62620bd23f94253deb9077f3e2f8e2df8fec3c7`).
- Karena runtime Colab habis sebelum sempat diunduh, versi **`v3`** sekarang sudah di-upgrade ke **Single-LoRA (`~33 MiB`) + `SAVE_TO_GDRIVE = True`** sehingga file LoRA, seluruh log mentah `.jsonl`, dan laporan otomatis tersimpan aman ke Google Drive begitu selesai!
