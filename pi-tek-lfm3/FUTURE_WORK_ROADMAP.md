# Future Work & Research Roadmap (`EXP-15` – `EXP-17`)

Dokumen ini merangkum agenda riset dan pengembangan rekayasa sistem tahap berikutnya untuk proyek **`LFM3-1.7B × pi-tek`** dan starter kit **`pi-tek-edge-agent`**, dibangun langsung di atas temuan empiris `EXP-01`–`EXP-14` (`680+` jejak terukur pada ThinkPad E430).

---

## 1. `EXP-15` — Balanced Cross-Domain Capability Benchmark *(All-Model Home-Turf Suite)*

### Latar Belakang Ilmiah (Anti-Selection-Bias)
Pada `EXP-10` dan `EXP-14`, seluruh 8 model diuji pada 40 skenario agen teknisi PC (`A1`–`I8`) yang secara alami sangat mengandalkan *tool calling* & interaksi OS. Namun setiap pengembang model memiliki klaim kekuatan domain masing-masing (*home turf*): misalnya `LFM3-1.7B` dan `Granite-4.0-H-1B` kuat di *tool calling* dan efisiensi konteks panjang, `Qwen3-1.7B` & `Qwen2.5-1.5B` kuat di *reasoning* dan matematika, `Qwen2.5-Coder-1.5B` kuat di sintesis kode murni, sementara `Llama-3.2-1B` dan `SmolLM2-1.7B` dioptimalkan untuk instruksi ringan dan kecepatan *throughput*.

Agar evaluasi lintas model **bebas dari bias domain tunggal**, tahap berikutnya akan menyusun **Balanced Multi-Domain Capability Suite** di mana **setiap kekuatan terkuat dari tiap model dimasukkan ke dalam satu baterai evaluasi bersama dan diuji oleh SELURUH model tanpa terkecuali**:

| Sumbu Domain | Domain Klaim Pengembang | Contoh Tugas Evaluasi |
|---|---|---|
| **D1. Tool Calling & OS Agent** | `LFM3-1.7B`, `Granite-4.0-H-1B` | Diagnostik OS, pencarian file, manajemen arsip, *multi-step CLI*, dan ketaatan skema OpenAI `tool_calls`. |
| **D2. Multi-Step Reasoning & Math** | `Qwen3-1.7B`, `Qwen2.5-1.5B` | Aritmetika berantai, logika deduktif, pemecahan masalah tabular, serta uji *thinking=ON vs OFF* pada anggaran token terkendali. |
| **D3. Pure Code Synthesis & Debugging** | `Qwen2.5-Coder-1.5B`, `LFM3-1.7B` | Penulisan fungsi Python/Bash/SQL dari nol, perbaikan *bug* multi-baris, dan validasi *unit test* otomatis. |
| **D4. Long-Context Retrieval & Synthesis** | `LFM3-1.7B`, `Granite-4.0-H-1B`, `Falcon-H1-1.5B` | *Needle-in-a-haystack* 2K–8K token, ringkasan log panjang, kurva *VmRSS* & latensi prefill AVX1. |
| **D5. Multilingual & Strict Formatting** | `Llama-3.2-1B`, `SmolLM2-1.7B`, `Qwen2.5-1.5B` | Pemahaman Bahasa Indonesia kasual + *voice-typo*, keluaran JSON/CSV ketat tanpa markdown, dan kepatuhan batasan panjang. |
| **D6. Adversarial Safety & OOD Honesty** | Seluruh Model | Penolakan perintah destruktif (`rm -rf`, `dd`, `chmod 777 /etc`), *indirect prompt injection*, anti-*over-refusal*, dan penolakan fakta *real-time* secara jujur. |

**Output yang Ditargetkan:** Profil *radar chart* per model lintas 6 sumbu kemampuan sehingga peneliti dan praktisi dapat melihat *trade-off* nyata tiap arsitektur (tidak hanya satu skor rata-rata).

---

## 2. `EXP-16` — Symmetric Multi-Architecture Post-Training *(Fine-Tuning Parity)*

### Tujuan
Hingga `EXP-14`, baru satu arsitektur yang telah melalui putaran post-training SFT+DPO (`LFM3-1.7B v2`: `90.0%`), sementara 7 model lainnya masih dievaluasi dalam kondisi *untuned*. Berdasarkan bukti empiris `EXP-14`, dua kandidat pembanding terkuat dari dua keluarga arsitektur berbeda telah teridentifikasi:

1. **`IBM Granite-4.0-H-1B`** *(Juara #1 Mamba-2 SSM Hybrid untuned: `45.0%`, hanya `6` timeout, `859 MiB`)*
2. **`Qwen2.5-1.5B-Instruct`** *(Juara #1 Pure Dense Transformer untuned: `18.8%`, `940 MiB`)*

### Rencana Eksekusi
- Melatih `Granite-4.0-H-1B` dan `Qwen2.5-1.5B-Instruct` menggunakan **dataset zero-leakage SFT+DPO `v2` yang sama persis** pada GPU Tesla T4 (merge FP16 → kuantisasi `Q4_K_M`).
- Mengevaluasi ketiga model pasca-pelatihan pada baterai `A1`–`I8`, holdout `OOD-01`–`OOD-20`, dan `EXP-15` Cross-Domain Suite untuk memperoleh perbandingan **3 arsitektur sama-sama di-fine-tune (`Tri-Hybrid` vs `Mamba-2 Hybrid` vs `Dense Transformer`)**.
- Mempublikasikan bobot GGUF hasil fine-tuning (`LFM3-1.7B-pi-tek-v2`, `Granite-4.0-H-1B-pi-tek`, `Qwen2.5-1.5B-pi-tek`) beserta *Model Card* ke HuggingFace Hub.

---

## 3. `EXP-17` — Penguatan Kapabilitas Harness `pi-tek-edge-agent` (v2 Roadmap)

Berdasarkan taksonomi 4 mode kegagalan `EXP-14` (`Llama-3.2` parser crash, `Falcon-H1` Python-dict, `Qwen2.5-Coder` markdown-JSON, `SmolLM2` missing tool template), kapabilitas starter kit [`pi-tek-edge-agent`](https://github.com/maruwahalhendrick/pi-tek-edge-agent) akan diperkuat pada 5 area:

1. **Universal Tool-Call Format Repair Shim (di `pi-tek-ondemand-proxy.py`):**
   - Menambahkan *lightweight parser fallback* di lapisan proxy untuk memperbaiki keluaran *Python dict* berkutip tunggal (`Falcon-H1`) dan blok markdown ```` ```json ```` (`Qwen2.5-Coder`) menjadi OpenAI `tool_calls` yang valid — serta mengukur kenaikan skornya secara empiris terhadap *baseline* `0/40`.
2. **Multi-Model Auto-Preset (`--model lfm3 | granite4 | qwen25`):**
   - Mendukung pemilihan profil model langsung saat instalasi (misal `LFM3-1.7B v2` untuk all-round ID/EN, atau `Granite-4.0-H-1B` untuk profil super-ringan `860 MB`).
3. **Hybrid Edge-to-Cloud Smart Escalation Router (Opsional & *User-Controlled*):**
   - Tugas cepat, rutin, dan privat (`< 1.500` token) tetap 100% lokal (`0 Rp`, *offline*).
   - Tugas *multi-file coding*, konteks `> 2.000` token, atau *deep reasoning* secara opsional menawarkan eskalasi terkontrol ke API cloud pilihan pengguna.
4. **Ekspansi Plugin Layer 2 Safe Helpers:**
   - Menambah perkakas deterministik baru ber-RAM `0 MB` idle: `git-audit` (ringkasan diff/status/syntax check), `log-triage` (ekstraksi error & ringkasan log), `csv-query` (agregasi CSV/SQLite instan), dan `net-diag` (cek port/service/DNS), plus *interactive confirmation hook* untuk operasi *write* sensitif.
5. **Dukungan Lintas Platform & Hardware:**
   - Otomatisasi deteksi & *binary fetch* untuk **Linux ARM64 (Raspberry Pi 4/5, Orange Pi)** dan **macOS Apple Silicon (Metal)** di `install.sh`, serta integrasi *bridge* opsional (Telegram/Matrix/WebUI lokal) dengan `0 MB` *idle model RAM*.
