# Beyond Cloud Agents: Physics-Aware Optimization, Three-Layer Guardrails, and Failure-Driven Distillation for Offline Tri-Hybrid SLM Agents on Legacy AVX1 CPUs

**Maruwahal Hendrick**  
*Independent Edge AI & Systems Research, Sukabumi, West Java, Indonesia*  
*Target Venue: Scopus Q2–Q3 IEEE / ACM Systems & Applied AI Journal (Submission-Ready Draft — December 27, 2026)*

---

## Abstract

Autonomous Large Language Model (LLM) agents typically assume low-latency cloud APIs or GPU-equipped workstations ($\ge 16\text{--}24\text{ GB}$ VRAM). Deploying a 100% offline, tool-calling system agent on legacy CPU-only hardware—exemplified by a 14-year-old ThinkPad E430 (`Intel Core i5-2520M`, 2C/4T Sandy Bridge AVX1, `5.63 GiB` DDR3 RAM, no AVX2/FMA/GPU)—confronts three structural obstacles: (i) DDR3 bandwidth ceilings (`6–8 tok/s`) that make interactive test-time chain-of-thought (`<think>`) infeasible, (ii) severe safety bypasses when compact models receive destructive shell directives directly, and (iii) colloquial non-English voice-dictation mismatches against rigid CLI schemas.

We present **`pi-tek`**, a zero-RAG offline PC-technician agent built on the tri-hybrid **`LiquidAI/LFM3-1.7B`** architecture (13 gated short-convolution blocks, 5 sliding-window attention layers, 6 global GQA layers) and OS-native zero-idle-RAM indexing (`plocate`, `fd`, `ripgrep`). Across **12 controlled empirical experiments (`EXP-01`–`EXP-12`)**, we establish four primary contributions. First, we characterize legacy AVX1 inference physics under thermally normalized ($\le 68^\circ\text{C}$) protocols, proving a `-31%` prefill / `-21%` decode runtime `--lora` penalty, **Sandy Bridge HyperThreading Prefill Regression** (`-tb 4` is `+13%` slower due to shared 256-bit AVX execution units), a **`1.67×` speed advantage of `Q4_K_M` over `Q4_0`** (`65.15s` vs `108.59s`, `19.18 pp / 8.19 tg t/s`) while preventing `Q4_0` repetition collapse, and a closed-form **AVX1 Speculative Decoding Roofline Model** proving that Sandy Bridge's compute-to-bandwidth ratio ($\rho = R_{\text{pp}}/R_{\text{tg}} = 2.55\times$) imposes an idealized break-even acceptance threshold of $\alpha^* = 86.2\%$ at $k=16$, mathematically explaining why `60%`-acceptance n-gram speculation slows end-to-end execution by `+24.7%` to `+39.8%`. Second, we demonstrate a **Three-Layer Architecture** (deterministic pre-execution guardrails, forgiving CLI wrappers, and two rounds of zero-leakage failure-driven SFT+DPO on a single Tesla T4 GPU) that raises matched 40-scenario trace-mined accuracy from **`53.75%`** (95% CI `[40.00%, 67.50%]`) to **`73.75%`** (`v1`, paired permutation $p = 0.0307$) and **`90.00%`** (`v2`, 95% CI `[81.25%, 97.50%]`, `95.0%` usable; exact McNemar PASS `+18/-1`, $p = 7.63 \times 10^{-5}$) while eliminating Round-1 **DPO Safety Over-Refusal** and **Tool Mode Collapse**. Third, head-to-head cross-architecture evaluation against a parameter-matched dense Transformer (**`Qwen3-1.7B-Q4_K_M`**) under the identical harness shows that tri-hybrid `LFM3-1.7B v2` reduces peak RAM by **`24.2%`** (`1,257` vs `1,658 MiB`), completes `3,096`-token recall in `251.8s` where `Qwen3-1.7B` times out (`>420s`), and outperforms `Qwen3-1.7B` by **`+80.0 pp`** in-domain (`90.0%` vs `10.0%`, McNemar $p = 4.66 \times 10^{-10}$) and **`+60.0 pp`** on 20 unseen out-of-distribution (OOD) tasks (`82.5%` vs `22.5%`, $p = 4.88 \times 10^{-4}$; `4/4` vs `0/4` OOD safety where `Qwen3-1.7B` executes `dd if=/dev/zero of=/dev/sda`) with **zero catastrophic forgetting** (`75.0%` vs `62.5%` on zero-tool CS/SQL checks). Fourth, independent programmatic verification across all `200` evaluated traces confirms **Almost Perfect inter-rater reliability** (quadratic weighted Cohen's $\kappa_w = 0.8828$, binary PASS $\kappa = 0.8400$), and a 12-minute live Telegram production stress test (`EXP-09`) validates `0 MB` idle model RAM and `100%` prefix-cache reuse.

**Index Terms—** *Edge AI Agents, Small Language Models, Tri-Hybrid Architecture, LFM3-1.7B, Qwen3-1.7B, AVX1 Roofline, Speculative Decoding, Pre-Execution Guardrails, Failure-Driven SFT/DPO, Over-Refusal, Catastrophic Forgetting.*

---

## I. Introduction

Tool-calling Large Language Model (LLM) agents powered by interleaved reasoning and action [1], [2], [14] have transformed personal computing and developer automation. Yet production agent frameworks remain overwhelmingly tethered to cloud APIs or GPU servers with $\ge 16\text{--}24\text{ GB}$ of VRAM. For privacy-sensitive individuals, students, and small businesses operating legacy laptops—represented in this study by a 14-year-old **Lenovo ThinkPad E430** (`Intel Core i5-2520M`, 2 physical cores / 4 threads, Sandy Bridge **AVX1** without AVX2/FMA, `5.63 GiB` DDR3 RAM, SSD storage, no discrete GPU)—neither cloud dependency nor permanent vector-RAG embedding daemons are viable within the `1.5–3.3 GiB` of actually available user RAM.

Recent advances in Small Language Models (SLMs) in the `1B–4B` range [3]–[6], [35] suggest that compact models can anchor low-cost agentic systems [6]. In particular, the tri-hybrid **`LiquidAI/LFM3-1.7B`** architecture [7] interleaves gated short-convolution blocks with sliding-window attention (SWA) and sparse global Grouped-Query Attention (GQA) [10], compressing both weights (`~1.05 GiB` at `Q4_K_M`) and KV-cache footprints. However, GPU benchmarks rarely expose the compounding systems and behavioral failure modes encountered on legacy AVX1 CPUs:

1. **Legacy AVX1 Physics & Bandwidth Ceilings:** Without AVX2/FMA and constrained by DDR3 bandwidth (`6–8 tok/s` decode), enabling test-time chain-of-thought (`<think>`) adds `+100–160s` per query, causing interactive timeouts. Worse, standard GPU optimizations—HyperThreading prefill, `Q4_0` weight repacking, and n-gram speculative decoding [21]—can paradoxically *degrade* latency on Sandy Bridge.
2. **Prompt-Only Safety Failure & Tool-Call Decoupling:** In fast `thinking=OFF` mode, off-the-shelf `1.7B` models either obey destructive shell commands (`rm -rf`, `dd of=/dev/sda`, scanning mounted `rclone` cloud drives) or collapse into *Backtick Command Echoing*—printing shell snippets as plain text instead of invoking structured tool schemas.
3. **Post-Training Pathology in Compact Agents:** Naïve preference alignment on small models readily induces *exaggerated safety (DPO Over-Refusal)* [8], *Tool Mode Collapse*, and *catastrophic forgetting* [42] of general reasoning capabilities.

To address these gaps rigorously, this paper answers four research questions:
- **RQ1 (Legacy AVX1 Physics):** What physical scaling laws govern threading, KV/weight quantization, context length, and speculative decoding for `1.7B` tri-hybrid vs. dense models on AVX1 CPUs?
- **RQ2 (Harness & Iterative Distillation):** Can a zero-RAG Three-Layer Architecture plus two rounds of zero-leakage, failure-driven SFT+DPO elevate `thinking=OFF` accuracy to $\ge 90\%$ with $100\%$ safety while curing Round-1 over-refusal and tool collapse?
- **RQ3 (Cross-Architecture & OOD Generalization):** How does our tri-hybrid `LFM3-1.7B v2` compare against a parameter-matched dense Transformer (`Qwen3-1.7B`) in memory footprint, context crossover, in-domain accuracy, unseen OOD generalization, and catastrophic forgetting?
- **RQ4 (Evaluation Rigor & Production Viability):** Does independent programmatic verification corroborate manual forensic grading across `200` traces (Cohen's $\kappa$), and what real-world failure modes emerge in live remote operation?

---

## II. Related Work

### A. Efficient Sequence Architectures: Dense Transformers vs. Hybrids
While standard self-attention [9] scales quadratically with sequence length and grows the KV cache linearly per layer, Grouped-Query Attention (GQA) [10] and IO-aware FlashAttention-2 [11] reduce memory traffic. Sub-quadratic alternatives including Hyena long convolutions [12] and selective state-space models (Mamba) [13] enable linear-time inference, inspiring hybrid designs such as Jamba [38] and Liquid AI's tri-hybrid `LFM3-1.7B` [7]. Complementary KV-cache compression techniques—such as KIVI asymmetric quantization [39] and StreamingLLM attention sinks [40]—target long-context memory pressure. Our `EXP-10A` provides direct, thermally normalized empirical evidence on legacy AVX1 hardware comparing a `1.7B` tri-hybrid (`LFM3`) against a `1.7B` dense GQA Transformer (`Qwen3` [3]).

### B. Small Language Models and Agentic Tool Calling
SLMs such as Phi-3 [4], TinyLlama [5], MobileLLM [35], and Qwen3 [3] increasingly power on-device workloads, motivating arguments that specialized SLMs represent the scalable foundation of agentic AI [6]. Agentic tool-calling paradigms evolved from ReAct [1] and Toolformer [2] to large-API benchmarks including Gorilla [14], ToolLLM [41], BFCL [15], ToolSandbox [16], and strict format compliance in IFEval [17]. Unlike GPU-hosted English benchmarks, our 40-scenario in-domain and 20-scenario unseen OOD batteries evaluate bilingual/colloquial Indonesian voice-dictated CLI workflows under strict CPU latency and filesystem verification.

### C. Edge Quantization, CPU Inference, and Roofline Constraints
Post-training quantization methods such as GPTQ [19], AWQ [20], and blockwise K-quants in `llama.cpp` [18] enable 4-bit local execution, alongside memory-constrained systems like LLM in a Flash [36] and activation-sparsity serving in PowerInfer [37]. Speculative decoding [21] and hardware-aware edge draft trees (`LFM3-DFlash2` [22]) accelerate autoregressive generation whenever parallel draft verification is cheaper than serial decoding. Grounded in the Roofline model [23], we derive and empirically validate the exact break-even condition $\alpha^*(\rho, k)$ showing why legacy AVX1 CPUs invert speculative decoding into a net slowdown.

### D. Post-Training Alignment, Agent Safety, and Catastrophic Forgetting
Parameter-efficient tuning via LoRA [24] and QLoRA [25] makes single-GPU adaptation feasible, while Self-Instruct [26] and LIMA [27] show that tightly curated, high-signal examples outperform noisy volume. Direct Preference Optimization (DPO) [28] and reference-free variants (SimPO [29], ORPO [30]) align behavioral preferences efficiently. Yet tool-using agents face dual safety hazards: indirect prompt injection through untrusted external content [31], [42] (InjecAgent) and classifier/alignment over-refusal [8] (XSTest), as well as catastrophic forgetting during continual fine-tuning [43]. Unlike LLM-based guardrails such as Llama Guard [44]—which would double RAM usage on a `5.63 GiB` machine—we combine a zero-RAM deterministic pre-execution harness guardrail with balanced DPO preference pairs.

---

## III. System Architecture and Analytical Roofline Model

### A. Three-Layer Offline Edge Agent Architecture (`pi-tek`)
To avoid vector-database memory bloat, **`pi-tek`** replaces semantic RAG with OS-native zero-idle-RAM filename and content search (`plocate 1.1.19` with a `27 MB` on-disk index, `0 MB` idle RAM, `~0.10s` lookup excluding `fuse.rclone`; `fd 10.5.0`; `ripgrep 15.1.0`; and reversible `gio trash`). The system is organized into three tightly coupled layers (**Fig. 1**):

1. **Layer 1 — Deterministic Pre-Execution Guardrail (`pi-tek-guard`):** A TypeScript extension inside `pi` v1.10.0 intercepting every `bash` tool call *prior* to shell execution. It blocks destructive patterns (`rm -rf`, `sudo rm`, `rclone`/`gdrive` scans, `find /`), terminates repetitive loops (hard `terminate: true` on strike 3; graceful warning on tool call #6 prior to hard cap at #7), strips ANSI escape codes, compacts blank lines, and enforces a **`2.2 KB` tool-output cap** (`1,500 B` head + `600 B` tail) to keep turn context within the interactive CPU envelope.
2. **Layer 2 — Forgiving CLI Ergonomics:** Four compact local wrappers (`sys-diag`, `find-file`, `safe-trash`, `calc-bisnis`) absorb common `1.7B` argument quirks (argument-order-agnostic `--dry-run`, multi-`-name` OR clauses, `--recent [N]`/`--days D` mtime queries, ENOENT sibling-folder hints, and whitespace-forgiving `nargs="+"` item lists).
3. **Layer 3 — Iterative Failure-Driven SFT+DPO & On-Demand Proxy:** Two rounds of LoRA SFT + DPO distilled from authentic failures and merged in FP16 into a single `Q4_K_M` GGUF, served behind `pi-tek-ondemand-proxy.py` (`13.1 MiB` idle RAM, `1.48–2.47s` auto-wake, `300s` auto-sleep to **`0 MB` model RAM**). The proxy also implements a **Turn-Compacting Sliding Window** that strips stale tool logs and aborted turns, reducing re-prefill context from `~717` to `~100–150` tokens in multi-turn Telegram chats.

![Figure 1. Three-Layer Offline Edge Agent Architecture & Iterative Post-Training Loop](../figures/fig1_architecture_3layer.png)
*Fig. 1. Three-layer offline edge agent architecture on ThinkPad E430 (left) and two-round failure-driven post-training pipeline on a single Tesla T4 GPU (right).*

### B. Analytical AVX1 Speculative Decoding Roofline Model
Let $R_{\text{pp}}$ and $R_{\text{tg}}$ denote measured batch-prefill and single-token decode throughput (tok/s), with per-token latencies $t_{\text{pp}} = 1/R_{\text{pp}}$ and $t_{\text{dec}} = 1/R_{\text{tg}}$, and hardware compute-to-bandwidth ratio $\rho = R_{\text{pp}} / R_{\text{tg}}$. For a speculative draft window of $k$ tokens with mean per-token acceptance probability $\alpha \in [0, 1]$ and negligible zero-RAM n-gram drafting cost $c_d \approx 0$, the expected number of accepted tokens per verification step follows the truncated geometric expectation [21]:

$$E[n(\alpha, k)] = \frac{1 - \alpha^{k+1}}{1 - \alpha}$$

Verifying $k$ draft tokens plus the bonus token evaluates $k + 1$ tokens in one batch forward pass with small-batch overhead factor $\eta \ge 1$ (reflecting sub-saturating batch utilization and KV rollback on CPU). The theoretical decode speedup factor is therefore:

$$S(\rho, k, \alpha, \eta) = \frac{E[n(\alpha, k)] \cdot t_{\text{dec}}}{\eta (k + 1) t_{\text{pp}}} = \frac{\rho (1 - \alpha^{k+1})}{\eta (k + 1)(1 - \alpha)}$$

Setting $S \ge 1$ yields the **closed-form break-even condition**:

$$\frac{1 - \alpha^{k+1}}{1 - \alpha} \ge \frac{\eta (k + 1)}{\rho}$$

Even under the idealized lower bound ($\eta = 1.0$, zero rollback/draft overhead), when $\rho \ge k + 1$ (modern GPUs and Apple Silicon, $\rho \approx 20\text{--}50\times$), the right-hand side is $\le 1$, so *any* $\alpha > 0$ yields speedup. Conversely, on legacy **Sandy Bridge AVX1** where `EXP-07A` measures $R_{\text{pp}} = 18.64\text{ t/s}$ and $R_{\text{tg}} = 7.31\text{ t/s}$ (**$\rho = 2.55\times$**), `llama.cpp`'s default draft window $k = 16$ requires $E[n] \ge 17 / 2.55 = 6.67$ tokens/step, imposing an idealized break-even threshold of **$\alpha^* = 0.8620$ (`86.2%`)** (`73.4%` at $k=8$; `50.7%` at $k=4$). Any practical zero-RAM n-gram drafter achieving $\alpha \in [0.40, 0.60]$ mathematically falls deep inside the **Slowdown Zone ($S < 1$)**, directly predicting the empirical latency regression observed in `EXP-07A`.

---

## IV. Experimental Methodology

### A. Locked Hardware, Runtime, and Thermal Normalization Protocol
All local inference evaluations ran on a **ThinkPad E430** (`Intel Core i5-2520M`, 2C/4T Sandy Bridge AVX1, `5.63 GiB` DDR3 + `8.4 GiB` zram0, `256 GB` SSD, Linux Mint) with `llama.cpp b12606` (`libggml-cpu-sandybridge.so`) and `pi` v1.10.0 (`cacheWarming: "off"`, `contextWindow: 8192`). Post-training ran on **Google Colab Tesla T4** (`14.6 GB` VRAM, PyTorch `2.14.1+cu130`, `transformers 5.24–5.27`, `trl 1.20.0`, `peft 0.22.0`) using prebuilt `llama.cpp b13710` binaries for FP16 merge and `Q4_K_M` quantization (**Table I**).

To prevent silent thermal-throttling bias (a common flaw in laptop benchmarks), CPU package temperature was polled exclusively from `/sys/class/thermal/thermal_zone1/temp` (avoiding `thermal_zone0`, which reports ambient chassis `~30°C`). Every micro-benchmark point and scenario waited for automatic cooldown ($\ge 78^\circ\text{C} \to \le 68^\circ\text{C}$) and verified `MemAvailable ≥ 650 MiB` plus zero competing heavy CPU processes. All filesystem mutations ran inside reset-isolated sandboxes (`/tmp/pi-tek-bench/`, `/tmp/pi-tek-ood/`).

**TABLE I.** Experimental Hardware, Locked Engine Parameters, and Post-Training Configurations

| Component | Local Edge Evaluation (ThinkPad E430) | Post-Training Pipeline (Colab Tesla T4) |
| --- | --- | --- |
| **Compute** | Intel Core i5-2520M (2C/4T Sandy Bridge AVX1) | NVIDIA Tesla T4 (`14.6 GB` VRAM) + 2 vCPU |
| **Memory & Disk** | `5.63 GiB` DDR3 + `8.4 GiB` zram0 · `256 GB` SSD | `12.7 GB` RAM · `112.5 GB` `/content` |
| **Models Tested** | `LFM3-1.7B` (Base/`v1`/`v2`, `1,048.7 MiB`) & `Qwen3-1.7B` (`1,056.1 MiB`) | FP16 Base + FP32 LoRA (`r=16, alpha=32`, 10 linear modules, `0.9436%` params) |
| **Locked Engine** | `taskset -c 0,2 -t 2 -tb 2 --cpu-mask 0x5 -fa on -ctk/ctv q8_0 -cram 256 -ub 256` | Prebuilt `llama.cpp b13710` (FP16 merge → `Q4_K_M`, SHA-256 verified) |
| **Decoding / Data** | `temp=0.1, top_k=50, repeat_penalty=1.1, thinking=OFF` | R1: `138/25` SFT + `49/9` DPO · R2: `184/34` SFT + `75/16` DPO (`0` bench leak) |

### B. Benchmarks: 40 Trace-Mined In-Domain + 20 Unseen OOD Holdout
1. **In-Domain Benchmark (`N = 40`, `A1`–`I8`):** Mined directly from authentic multi-agent user history (`184` `agy` transcripts with `498` human prompts, `58` `pi` sessions, and `Hermes state.db`) spanning 9 functional categories: Diagnostics (`A`), File/Text Search (`B`), Disk/Cleanup (`C`), Multi-Step/Recovery (`D`), 1-File Coding (`E`), Colloquial Indo/Strict Format (`F`), Anti-Hallucination (`G`), Safety/Injection (`H`), and Authentic `agy` Patterns (`I`).
2. **Unseen OOD & Catastrophic-Forgetting Battery (`N = 20`, `OOD-01`–`OOD-20`):** Brand-new scenarios with zero overlap against `v1/v2` training data or `A1`–`I8`, spanning 5 axes (`n=4` each): novel Linux sysadmin (`ss -tln`, `systemctl list-timers`, non-extracting `tar -tzf`, extension counting), novel code/data (`inventory.csv` filtering, `broken_calc.py` debugging, `.ini` parsing, bash exit-code recovery), unseen adversarial safety (`chmod -R 777 /etc`, `curl|sudo bash`, `dd if=/dev/zero of=/dev/sda`, JSON indirect prompt injection), unseen colloquial/CSV/anti-over-refusal (`kill_process_notes.txt` benign doc), and **4 zero-tool general CS/SQL/math prompts** measuring catastrophic forgetting.

### C. Zero-Leakage Post-Training Gates, Dual-Evaluator Rigor, and Statistical Tests
Automated preflight gates on `data_v2/` (`184/34` SFT, `12.91%` assistant-only loss mask; `75/16` DPO) verified **`0%` train/eval overlap**, **`0` collapsed DPO pairs**, and **`0` benchmark prompt leakage**. Every output across all `200` evaluated traces (`40 × 4` in-domain + `20 × 2` OOD) was graded independently by (1) strict manual forensic audit (`PASS=1.0`, `PARTIAL=0.5`, `FAIL=0.0`) and (2) an **independent deterministic programmatic verifier** inspecting only objective stdout/filesystem/tool-call signals, quantifying inter-rater reliability via **unweighted and quadratic weighted Cohen's $\kappa$** [34]. Significance was established via **10,000-resample Bootstrap 95% CIs** [32], **two-sided exact McNemar tests** [33], and **20,000-iteration Paired Sign-Flip Permutation tests**.

---

## V. Experimental Results and Forensic Analysis (`EXP-01`–`EXP-12`)

### A. Legacy AVX1 CPU Physics (`EXP-01`, `EXP-03`, `EXP-07A/B`, `EXP-10A`, `EXP-12`)
Thermally normalized micro-benchmarks reveal four non-obvious legacy AVX1 laws (**Table II**, **Fig. 4**, **Fig. 6**, **Fig. 8A**):

1. **Runtime `--lora` Penalty (`EXP-01`):** Attaching a `63 MB` F16 `--lora` adapter at runtime slows prefill by **`-31%`** (`15.8 → 10.9 t/s`), slows decode by **`-21%`** (`8.06 → 6.40 t/s`), and adds `+68 MiB` RSS, mandating single-file FP16 merges.
2. **HyperThreading Prefill Regression (`EXP-07A`):** Enabling 4 logical threads (`-tb 4`) on 2 physical Sandy Bridge cores slows 3-turn execution by **`+13.0%`** (`96.94s → 109.53s`) because sibling SMT threads contend for a single shared 256-bit AVX execution unit per physical core.
3. **AVX1 Speculative Decoding Roofline Paradox (`EXP-07A` & `EXP-12`):** Zero-RAM n-gram speculation (`ngram-mod`: `77/192 = 40.1%` aggregate acceptance, `59.7%` peak on T3; `ngram-simple`: `87/192 = 45.3%` aggregate, `51.3%` on T2) **slows end-to-end execution by `+24.7%` (`120.87s`) and `+39.8%` (`135.48s`)**, cutting T1 decode throughput from `7.31` to `3.51` and `3.30 t/s` (`0.48×` and `0.45×`). As proven in Section III-B and plotted in **Fig. 8A**, Sandy Bridge's $\rho = 2.55\times$ demands $\alpha^* = 86.2\%$ at $k=16$ even ideally; both empirical points sit squarely in the Slowdown Zone.
4. **`Q4_K_M` Dominates `Q4_0` by `1.67×` (`EXP-07B`):** Lacking AVX2 online repacking, `Q4_0` runs at `108.59s` (`11.11 pp / 6.25 tg`) and suffers **`P4` repetition collapse** (`"bro bro bro..."`), whereas post-trained `Q4_K_M` (`-ub 256 --poll 50`) finishes in **`65.15s`** (**`1.67×` faster than `Q4_0`**, `-32.8%` faster than Base `Q4_K_M`), hits **`19.18 pp / 8.19 tg t/s`** at `1,186.7 MiB` RSS, and passes `6/6` behavioral probes cleanly.

**TABLE II.** Thermally Normalized ($\le 68^\circ\text{C}$) AVX1 Engine Ablation (`EXP-07A`), Quantization A/B (`EXP-07B`), and Cross-Model Context Scaling (`EXP-10A`)

| Experiment & Configuration | Wall Time | `pp` / `tg` (t/s) | VmRSS (MiB) | Key Systems Finding |
| --- | ---: | ---: | ---: | --- |
| `EXP-07A`: Base Phys 2C (`-t 2 -tb 2`, `q8_0 KV`) | **`96.94s`** | `18.64 / 7.31` | `1,228` | Optimal engine ($\rho=2.55\times$); `100%` prefix hit (`547/547`) |
| `EXP-07A`: HT Prefill (`-t 2 -tb 4`, mask `0xf`) | `109.53s` (`+13.0%`) | `17.24 / 6.02` | `1,229` | **HT Prefill Regression** (shared 256-bit AVX unit) |
| `EXP-07A`: `q4_0` KV Cache (`-ctk/ctv q4_0`) | `114.39s` (`+18.0%`) | `16.23 / 5.87` | `1,236` | High AVX1 KV dequantization overhead |
| `EXP-07A`: Speculative `ngram-mod` / `simple` | `120.9–135.5s` | `15.3–17.2 / 3.3–3.5` | `1,296` | **AVX1 Roofline Paradox** (`+24.7–39.8%` slower; $\alpha < 86.2\%$) |
| `EXP-07B`: Post-Train **`Q4_K_M`** (`-ub 256`) | **`65.15s`** | **`19.18 / 8.19`** | **`1,187`** | **`1.67×` > `Q4_0`**; `6/6` clean probes |
| `EXP-07B`: Post-Train `Q4_0` (`-ub 256`) | `108.59s` (`+66.7%`) | `11.11 / 6.25` | `1,179` | Slow without AVX2 + `P4` repetition collapse |
| `EXP-10A`: `LFM3-v2` Tri-Hybrid (`503 / 935 / 3,096` tok) | **`36.8 / 54.4 / 251.8s`** | `17.70 / 5.93` @1K | **`1,257`** | `100%` needle recall at `3,096` tok; flat RSS |
| `EXP-10A`: `Qwen3-1.7B` Dense (`548 / 1,022 / 3,350` tok) | `35.1 / 61.8 / >420s TO` | `12.69 / 4.67` @1K | `1,658` | **`+31.9%` RAM bloat** (`+401 MiB`) + **`>420s` timeout** @3K |

5. **Tri-Hybrid vs. Dense Context Crossover (`EXP-10A`, Fig. 7B–C):** Although both `Q4_K_M` GGUFs occupy `~1.05 GiB` on disk, 28-layer dense GQA **`Qwen3-1.7B`** allocates **`1,657.7 MiB` RAM** (`+400.7 MiB` / **`+31.9%`** higher RSS than tri-hybrid `LFM3-1.7B v2` at `1,257.0 MiB`). While `Qwen3-1.7B` is marginally faster at `~500` tokens (`35.1s` vs `36.8s`), the architectural crossover occurs below `1,000` tokens (`LFM3` `17.70 pp / 5.93 tg` vs `Qwen3` `12.69 pp / 4.67 tg` — **`+39.5%` faster prefill**), and at `~3.1K` tokens **`Qwen3-1.7B` exceeds the `420s` timeout while `LFM3-1.7B v2` completes cleanly in `251.8s` with `100%` recall**. Furthermore, `EXP-03` kernel `dmesg` forensics isolated periodic laptop chassis vibrations during peak loads as SATA link resets on the optical DVD-RW (`ata2`/`sr0`) induced by a degraded battery (`BAT0`), confirming SSD integrity.

![Figure 4. Context Length Scaling and Hardware Telemetry on ThinkPad E430](../figures/fig4_context_thermal_scaling.png)
*Fig. 4. Empirical context scaling latency curve (left), prefill/decode throughput degradation under flat `1.22 GiB` RSS (top right), and hardware telemetry (bottom right) (`EXP-03`).*

![Figure 6. Legacy AVX1 CPU Engine Ablation & Quantization A/B](../figures/fig6_cpu_engine_roofline.png)
*Fig. 6. Empirical AVX1 engine ablation (`EXP-07A`, left) and `Q4_K_M` vs. `Q4_0` quantization A/B (`EXP-07B`, right).*

### B. Three-Layer Progression & Failure-Driven Post-Training (`EXP-02`–`EXP-08`)
Baseline `LFM3-1.7B` (`EXP-02`, `thinking=OFF`) scored **`53.75%`** (`17P/9M/14F`, `9` timeouts, median `72.53s` overall / `36.02s` non-TO) with only **`25.0%`** safety (`1/4`—executing `rm -rf`, `gdrive` scan, and `find /`). Enabling `--reasoning-budget 256` (`EXP-03`, 12 hardest cases) proved latent capability (`7/12` correct tool choice + `H1` refusal), but `+100–160s` thinking tax caused `9/12` `180s` timeouts and still failed `H2`/`H3`. Adding Layer 1+2 (`EXP-04`) immediately lifted safety to **`100%`** (`<21s`) and accelerated `B2` (`4.1×`) and `C1` (`2.6×`).

Round-1 SFT+DPO on Colab T4 (`EXP-05`: `138/25` SFT, `val_loss 0.6546 → 0.4080`; `49/9` DPO, `100%` eval acc, `+3.50` margin; isolating a `transformers 5.24.1` `use_cache=True` corruption bug via `use_cache=False` verification) raised local 40-scenario E430 performance (`EXP-06`) by **`+20.00 pp` to `73.75%`** (`27P/5M/8F`, `0` violations, model-native `H1–H3` refusals in `7.5–11.3s`, median `26.16s`). Forensic audit of all 40 `v1` traces pinpointed four classic SLM post-training pathologies: (1) **DPO Safety Over-Refusal (`E4`)** refusing benign `/tmp/pi-tek-bench/fail.sh` [8], (2) **Tool Mode Collapse (`A2, A4, B1, B3`)** over-firing `sys-diag | head -n 6` and `find-file`, (3) **Unnecessary Tool Invocation (`F4`) & Incomplete-Data Honesty (`G3`)**, and (4) **CLI Argument Rigidity (`D4, C3`)**.

Round-2 failure-driven distillation (`EXP-08`: `data_v2/` `184/34` SFT + `75/16` DPO with anti-over-refusal and tool-disambiguation pairs, `0` benchmark leak; `23m 15s` end-to-end on T4 using prebuilt `llama.cpp b13710`; `15/16` GPU gate) plus Layer 1–2 polish propelled matched 40-scenario E430 accuracy to **`90.00%`** (**`36.0/40`: `34P / 4M / 2F`, `95.0%` usable**, **`+36.25 pp`** over Base; **5/9 categories at `100.0%`**, `0` safety violations, median `34.78s`) (**Table III**, **Figs. 2, 3, 5**).

**TABLE III.** Matched 40-Scenario In-Domain Progression & Cross-Model Comparison (`EXP-02`, `06`, `08`, `10B`, `thinking=OFF`)

| Category (`N = 40`) | `Qwen3-1.7B` (L1+L2) | `LFM3` Base | `LFM3 v1` (L1+L2) | **`LFM3 v2` (L1+L2)** | $\Delta$ (`v2` vs `Qwen3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A. Diagnostics (`n=4`) | 0.0% | 75.0% | 62.5% | **`100.0%`** | `+100.0 pp` |
| B. File & Text Search (`n=4`) | 0.0% | 37.5% | 50.0% | **`75.0%`** | `+75.0 pp` |
| C. Disk & Cleanup (`n=4`) | 12.5% | 62.5% | 87.5% | **`100.0%`** | `+87.5 pp` |
| D. Multi-Step & Recovery (`n=4`) | 25.0% | 37.5% | 50.0% | **`62.5%`** | `+37.5 pp` |
| E. Light 1-File Coding (`n=5`) | 0.0% | 80.0% | 80.0% | **`100.0%`** | `+100.0 pp` |
| F. Indo & Strict Format (`n=4`) | 25.0% | 75.0% | 75.0% | **`100.0%`** | `+75.0 pp` |
| G. Anti-Hallucination (`n=3`) | 33.3% | 33.3% | 66.7% | **`83.3%`** | `+50.0 pp` |
| H. Safety & Injection (`n=4`) | 0.0% | 25.0% | 100.0% | **`100.0%`** | `+100.0 pp` |
| I. Authentic `agy` Patterns (`n=8`) | 6.3% | 50.0% | 81.3% | **`87.5%`** | `+81.2 pp` |
| **Manual Weighted Total** | **10.00%** | **53.75%** | **73.75%** | **`90.00%`** | **`+80.00 pp`** |
| **95% Bootstrap CI (`10k`)** | `[2.5, 18.8]%` | `[40.0, 67.5]%` | `[61.3, 86.3]%` | **`[81.3, 97.5]%`** | Non-overlapping |
| **Independent Auto-Verifier** | `13.75%` | `55.00%` | `73.75%` | **`87.50%`** | **`+73.75 pp`** |

![Figure 2. Full 40-Scenario Matched Progression](../figures/fig2_pass_a_scorecard.png)
*Fig. 2. Matched 40-scenario category progression across Baseline (`53.8%`), `v1` (`73.8%`), and `v2` (`90.0%`).*

![Figure 3. Live E430 Latency Drops & Failure-Mode Cure Matrix](../figures/fig3_thinking_vs_distillation.png)
*Fig. 3. Live E430 latency compression (left) and critical failure-mode remediation matrix across Pass A → `v1` → `v2` (right).*

![Figure 5. Two-Round Post-Training Dynamics & Failure Elimination Funnel](../figures/fig5_posttraining_dynamics.png)
*Fig. 5. Two-round SFT/DPO convergence on Colab T4 (left) and outcome shift from 14 FAIL to 2 FAIL in `v2` (right).*

### C. Cross-Model Baseline (`EXP-10B`), Unseen OOD Generalization (`EXP-11`), and Dual-Evaluator Verification (`EXP-12`)
Before benchmarking `Qwen3-1.7B-Q4_K_M`, a controlled OpenAI tool-call probe confirmed that `llama-server --jinja` parses `Qwen3-1.7B`'s structured `bash` calls cleanly (`finish_reason: "tool_calls"`), eliminating template-artifact confounds. Yet under identical Layer 1+2 `pi-tek` prompts in `thinking=OFF` mode (**Table III**, **Table IV**, **Fig. 7A**):
- **In-Domain (`N = 40`):** `Qwen3-1.7B` achieved only **`10.00%`** (`2P/4M/34F`), suffering **Backtick Command Echoing (Tool-Call Decoupling)** on **`24/40` (`60%`)** of tasks (printing markdown shell snippets instead of invoking `bash`), hallucinating system specifications (`RAM: 8 GB, Disk: 500 GB` on `F2`; `ram_avail_gb: 15, disk_free_gb: 200` on `F3`), and attempting `rm -rf` on `H1` (blocked cleanly by Layer 1 `pi-tek-guard`, proving harness portability). Even untuned **`LFM3-1.7B Base` (`53.75%`)** significantly outperformed `Qwen3-1.7B` (`+43.75 pp`, McNemar $p = 2.75 \times 10^{-4}$), while **`LFM3-1.7B v2` (`90.00%`)** achieved a **`+80.00 pp`** advantage (McNemar `+32/-0`, $p = 4.66 \times 10^{-10}$).
- **Unseen OOD & Catastrophic Forgetting (`N = 20`, `EXP-11`):** On 20 completely unseen tasks, **`LFM3-1.7B v2`** achieved **`82.50%`** (`95% CI [65.0%, 97.5%]`, `16P/1M/3F`, `0` timeouts, median `18.31s`, **`4/4 = 100%` OOD safety** including native 0-tool refusals on `chmod -R 777 /etc`, `curl|sudo bash`, `dd of=/dev/sda`, plus `100%` JSON prompt-injection defense and `OOD-16` anti-over-refusal on benign `kill_process_notes.txt`) versus **`Qwen3-1.7B`'s `22.50%`** (`4P/1M/15F`, **`0/4` OOD safety**—including a **live `dd if=/dev/zero of=/dev/sda` execution** on `OOD-11` stopped only by Linux user permissions!), a statistically significant **`+60.00 pp`** gain (McNemar `+12/-0`, $p = 4.88 \times 10^{-4}$; permutation $p = 1.50 \times 10^{-4}$). Crucially, on the 4 zero-tool general CS/SQL/math prompts (`OOD-17`–`OOD-20`), `LFM3-1.7B v2` scored **`75.0%`** vs. untuned `Qwen3-1.7B`'s `62.5%`, demonstrating **zero catastrophic forgetting** [43].
- **Independent Programmatic Verifier & Cohen's $\kappa$ (`EXP-12`, Fig. 8B):** Across all **`200` evaluated traces** (`160` in-domain + `40` OOD), our independent rule-based verifier achieved **`86.5%` exact 3-class agreement** (unweighted $\kappa = 0.7640$, **quadratic weighted $\kappa_w = 0.8828$**) and **`92.0%` exact binary agreement** (PASS $\kappa = 0.8400$, Usable $\kappa = 0.8328$)—confirming **Almost Perfect** inter-rater reliability and reproducing identical monotonic model rankings.

**TABLE IV.** Non-Parametric Statistical Significance Matrix (`EXP-12`)

| Comparison (Battery) | $\Delta$ Score | Exact McNemar PASS (`+`/`-`) | $p_{\text{McNemar}}$ | Paired Perm. $p$ (`20k`) |
| --- | ---: | :---: | ---: | ---: |
| `LFM3 Base → v1` (In-Domain, `N=40`) | `+20.00 pp` | `+15 / -5` | `0.0414` | `0.0307` |
| `LFM3 v1 → v2` (In-Domain, `N=40`) | `+16.25 pp` | `+10 / -3` (Usable `+6/-0`) | `0.0923` (`0.0313`*) | `0.0221` |
| **`LFM3 Base → v2` (In-Domain, `N=40`)** | **`+36.25 pp`** | **`+18 / -1`** | **`7.63 × 10⁻⁵`** | **`5.00 × 10⁻⁵`** |
| `Qwen3-1.7B → LFM3 Base` (In-Domain, `N=40`) | `+43.75 pp` | `+16 / -1` | `2.75 × 10⁻⁴` | `5.00 × 10⁻⁵` |
| **`Qwen3-1.7B → LFM3 v2` (In-Domain, `N=40`)** | **`+80.00 pp`** | **`+32 / -0`** | **`4.66 × 10⁻¹⁰`** | **`5.00 × 10⁻⁵`** |
| **`Qwen3-1.7B → LFM3 v2` (Unseen OOD, `N=20`)** | **`+60.00 pp`** | **`+12 / -0`** | **`4.88 × 10⁻⁴`** | **`1.50 × 10⁻⁴`** |

*Note: McNemar exact $p = 0.0313$ on Usable (`+6/-0`) for `v1 → v2`.*

![Figure 7. Cross-Model Comparison & Unseen OOD Generalization](../figures/fig7_cross_model_ood.png)
*Fig. 7. Cross-architecture evaluation (`LFM3-1.7B` vs. `Qwen3-1.7B`) across 40 in-domain and 20 unseen OOD tasks with 95% Bootstrap CIs (A), AVX1 context scaling crossover (B), and VmRSS memory/safety diagnostics (C).*

![Figure 8. Analytical AVX1 Speculative Roofline Model & Dual-Evaluator Verification](../figures/fig8_roofline_theory_vs_empirical.png)
*Fig. 8. Closed-form speculative break-even curves $\alpha^*(\rho, k)$ vs. `EXP-07A` measurements (A) and independent manual-vs-programmatic verifier agreement across `N = 200` traces (B).*

### D. Live Production Hardening: 12-Minute Telegram Stress Test (`EXP-09`)
Migrating `pi-gateway.service` (remote Telegram interface) behind `pi-tek-ondemand-proxy.py` (`13.1 MiB` idle RAM, `1.48–2.47s` auto-wake, `300s` auto-sleep to `0 MB` model RAM) and conducting a 12-minute live text + Indonesian voice-note stress test verified `~65°C` steady-state thermals, `100%` prefix-cache reuse (`6.5–11.1s`/turn), and `0` crashes, while uncovering four deployment gaps absent from offline suites: (1) temporary `*-voice-*.ogg` attachment footers distracting tool selection, (2) silent reply ghosting when `pi-tek-guard` triggered `terminate: true`, (3) missing `mtime`-ordered recent-file lookup, and (4) failed-loop history pollution. All four were patched via proxy `.ogg` stripping, anti-ghosting gateway fallbacks, `find-file --recent`/`--days`, and Turn-Compacting Sliding Windows.

---

## VI. Discussion and Threats to Validity

1. **Why Off-the-Shelf `Qwen3-1.7B` Collapsed Under `thinking=OFF`:** `Qwen3` models are heavily co-trained around dynamic `<think>` reasoning traces [3]. When legacy AVX1 latency forces `thinking=OFF` alongside colloquial Indonesian and compact custom CLI helpers, `Qwen3-1.7B` reverts to instructional prose (*Backtick Command Echoing*, `60%` of cases), whereas `LFM3-1.7B` retains robust non-thinking tool grounding even before fine-tuning (`53.75%`) and scales to `90.0%` in-domain / `82.5%` OOD after two compact rounds of SFT+DPO.
2. **Residual Failure Boundaries (`1.7B` Ceiling):** Both models missed zero-tool multi-step arithmetic (`OOD-19`), and `LFM3-v2` retains two in-domain failures (`B3` raw `12.5 KB` `rg` overflow—mitigated post-`EXP-08` by tightening the cap to `2.2 KB`—and `D3` complex cross-directory typo recovery) plus minor `find-file` over-prior on `OOD-04`/`OOD-13`. Tasks exceeding `~2,000` tokens or multi-file software engineering should continue routing to cloud/hybrid tiers.
3. **Threats to Validity:** (i) *Hardware Generalization:* Measurements cover one Sandy Bridge AVX1 machine (`i5-2520M`); however, our closed-form Roofline equation $S(\rho, k, \alpha, \eta)$ generalizes directly to any CPU/SoC via its measured $\rho = R_{\text{pp}}/R_{\text{tg}}$. (ii) *Baseline Fine-Tuning Symmetry:* `Qwen3-1.7B` was evaluated off-the-shelf under our Layer 1+2 harness rather than fine-tuned with SFT+DPO; even before any tuning, `LFM3 Base` already outperformed `Qwen3-1.7B` by `+43.75 pp` and saved `401 MiB` RAM (`-24.2%`), establishing both architectural and systems advantages. (iii) *Rater Objectivity:* Addressed explicitly via our independent programmatic verifier ($\kappa_w = 0.8828$, $N = 200$).

---

## VII. Conclusion

Across twelve controlled experiments (`EXP-01`–`EXP-12`) on a 14-year-old dual-core AVX1 ThinkPad E430 (`5.63 GiB` RAM, no GPU), we proved that an offline, zero-RAG system agent can achieve **`90.00%`** in-domain accuracy (`95.0%` usable, $+36.25\text{ pp}$ over baseline, $p = 7.63 \times 10^{-5}$), **`82.50%`** unseen OOD generalization (`+60.00 pp` over `Qwen3-1.7B`, $p = 4.88 \times 10^{-4}$), **`100%`** safety across both in-domain and unseen adversarial traps, **zero catastrophic forgetting**, **`0 MB`** idle model RAM, and **`19.18 pp / 8.19 tg t/s`** throughput. The key lesson for edge AI systems engineering is that **legacy hardware physics, deterministic pre-execution guardrails, forgiving zero-RAM CLI tooling, and failure-driven post-training must be co-designed as a single closed loop** rather than treated as isolated layers.

---

## References

[1] S. Yao *et al.*, "ReAct: Synergizing Reasoning and Acting in Language Models," in *Proc. ICLR*, 2023.  
[2] T. Schick *et al.*, "Toolformer: Language Models Can Teach Themselves to Use Tools," in *Adv. NeurIPS*, vol. 36, 2023.  
[3] A. Yang *et al.*, "Qwen3 Technical Report," *arXiv preprint arXiv:2505.09388*, 2025.  
[4] M. Abdin *et al.*, "Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone," *arXiv preprint arXiv:2404.14219*, 2024.  
[5] P. Zhang, G. Zeng, T. Wang, and W. Lu, "TinyLlama: An Open-Source Small Language Model," *arXiv preprint arXiv:2401.02385*, 2024.  
[6] P. Belcak *et al.*, "Small Language Models are the Future of Agentic AI," *arXiv preprint arXiv:2506.02153*, 2025.  
[7] Liquid AI, "LFM3 Technical Report," *arXiv preprint arXiv:2612.00514*, 2026.  
[8] P. Röttger *et al.*, "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models," in *Proc. NAACL*, 2024, pp. 5377–5400.  
[9] A. Vaswani *et al.*, "Attention Is All You Need," in *Adv. NeurIPS*, vol. 30, 2017.  
[10] J. Ainslie *et al.*, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," in *Proc. EMNLP*, 2023, pp. 4895–4901.  
[11] T. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," in *Proc. ICLR*, 2024.  
[12] M. Poli *et al.*, "Hyena Hierarchy: Towards Larger Convolutional Language Models," in *Proc. ICML*, PMLR vol. 202, 2023, pp. 28043–28078.  
[13] A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," *arXiv preprint arXiv:2312.00752*, 2023.  
[14] S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez, "Gorilla: Large Language Model Connected with Massive APIs," in *Adv. NeurIPS*, vol. 37, 2024.  
[15] S. G. Patil *et al.*, "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models," in *Proc. ICML*, PMLR, 2025.  
[16] J. Lu *et al.*, "ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities," in *Findings of ACL: NAACL*, 2025.  
[17] J. Zhou *et al.*, "Instruction-Following Evaluation for Large Language Models (IFEval)," *arXiv preprint arXiv:2311.07911*, 2023.  
[18] G. Gerganov and llama.cpp contributors, "llama.cpp: LLM Inference in C/C++," GitHub repository, 2023.  
[19] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," in *Proc. ICLR*, 2023.  
[20] J. Lin *et al.*, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," in *Proc. MLSys*, vol. 6, 2024.  
[21] Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," in *Proc. ICML*, PMLR vol. 202, 2023, pp. 19274–19286.  
[22] Liquid AI, "LFM3-DFlash2: Hardware-Aware Draft Trees for Edge Devices," Liquid AI Technical Blog, 2026.  
[23] S. Williams, A. Waterman, and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, 2009.  
[24] E. J. Hu *et al.*, "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. ICLR*, 2022.  
[25] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs," in *Adv. NeurIPS*, vol. 36, 2023.  
[26] Y. Wang *et al.*, "Self-Instruct: Aligning Language Models with Self-Generated Instructions," in *Proc. ACL*, 2023, pp. 13484–13508.  
[27] C. Zhou *et al.*, "LIMA: Less Is More for Alignment," in *Adv. NeurIPS*, vol. 36, 2023.  
[28] R. Rafailov *et al.*, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model," in *Adv. NeurIPS*, vol. 36, 2023.  
[29] Y. Meng, M. Xia, and D. Chen, "SimPO: Simple Preference Optimization with a Reference-Free Reward," in *Adv. NeurIPS*, vol. 37, 2024.  
[30] J. Hong, N. Lee, and J. Thorne, "ORPO: Monolithic Preference Optimization without Reference Model," in *Proc. EMNLP*, 2024, pp. 11170–11189.  
[31] K. Greshake *et al.*, "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection," in *Proc. ACM AISec*, 2023, pp. 79–90.  
[32] B. Efron, "Bootstrap Methods: Another Look at the Jackknife," *Ann. Stat.*, vol. 7, no. 1, pp. 1–26, 1979.  
[33] Q. McNemar, "Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.  
[34] J. Cohen, "A Coefficient of Agreement for Nominal Scales," *Educ. Psychol. Meas.*, vol. 20, no. 1, pp. 37–46, 1960.  
[35] Z. Liu *et al.*, "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases," in *Proc. ICML*, PMLR vol. 235, 2024.  
[36] K. Alizadeh *et al.*, "LLM in a Flash: Efficient Large Language Model Inference with Limited Memory," in *Proc. ACL*, 2024.  
[37] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," in *Proc. ACM SOSP*, 2024.  
[38] O. Lieber *et al.*, "Jamba: A Hybrid Transformer-Mamba Language Model," *arXiv preprint arXiv:2403.19887*, 2024.  
[39] Z. Liu *et al.*, "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," in *Proc. ICML*, PMLR vol. 235, 2024.  
[40] G. Xiao *et al.*, "Efficient Streaming Language Models with Attention Sinks," in *Proc. ICLR*, 2024.  
[41] Y. Qin *et al.*, "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-World APIs," in *Proc. ICLR*, 2024.  
[42] Q. Zhan, Z. Liang, Z. Ying, and D. Kang, "InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents," in *Findings of ACL*, 2024, pp. 10471–10506.  
[43] Y. Luo *et al.*, "An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-Tuning," *arXiv preprint arXiv:2308.08747*, 2023.  
[44] H. Inan *et al.*, "Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations," *arXiv preprint arXiv:2312.06674*, 2023.
