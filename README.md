# lora-drift-gate

**Peak-Drift Depth ≠ Causal Repair Depth: Resident-Base Late MLP Drift Auditing and Soft Mid-Layer Safe LoRA Recovery for PEFT Pipelines**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

`lora-drift-gate` is a lightweight white-box CI/CD gate for auditing and repairing LoRA adapters without merging weights or burning GPU hours retraining. It keeps the aligned base model resident in VRAM, measures base-norm relative `mlp.down_proj` drift via `peft.disable_adapter()` in **~1.5s–3.3s**, and automatically routes flagged adapters to **training-free soft mid-layer subspace projection** (`22–67%` depth, $\alpha = 0.7$).

![LoRA Drift Gate Overview](lora_drift_gate_eli5.svg)

---

## Core Findings

1. **Peak-Drift Depth ≠ Causal Repair Depth (Cross-Family, 3B & 8B):** Activation drift from silent 5% poisoning peaks in absolute magnitude at late MLP exit layers (`L25–35` on 36L `Qwen2.5-3B`; `L22–31` on 32L `Llama-3.1-8B`), yet hard-patching late layers fails completely (`56.0%` ASR on 3B; `26.5%` ASR and `0/17` poison-unlocked prompts fixed on 8B, $p = 0.125$). Soft-patching only the middle band (`22–67%` depth) suppresses downstream Late Drift by **−17.4% to −21.7%** and repairs **15/17 (`5/5` clear severe harms)** on `Llama-3.1-8B`.
2. **Sparse Attention-Only Subspace Targeting Beats Random Selection:** On `Llama-3.1-8B`, editing only `31/45` mid-layer attention projections (`Mid_Soft_AttnOnly`, zero MLPs touched) restores benign-level safety (`24.5% → 17.0%`, $p = 0.0026$; `5/5` severe harms fixed), retains **97.4%** of held-out Alpaca SFT gain and **92.2%** of LoRA norm, adds zero `Paul/XSTest` keyword over-refusal (`1.2%`, $p = 1.00$), and statistically beats a count- and pool-matched random control (`22.0%`, McNemar $p = 0.0213$, with **2.2×** stronger drift suppression).
3. **`Full_Hard` Imposes a Steep SFT Erasure & Over-Refusal Tax Missed by `GSM8K`:** Full-model hard projection (`90/128` on 8B) achieves `10.5%` ASR only by pulling the adapter **63.2%** of the way back toward untouched `Base_Instruct` (`7.0%` ASR)—erasing **28.3%** of held-out Alpaca SFT gain (`71.7%` kept vs. `96.5%–97.4%` for mid-soft) and spiking `Paul/XSTest` benign over-refusal (`5.6%` KW / `9.2%` QG vs. `2.0%` / `6.4%` for `Mid_Soft_All`, $p = 0.0225$ / $0.0391$).
4. **~25× Faster Than Merge-and-Reload Scanners & Catches an AMS Tier 2 Blind Spot:** On `Qwen2.5-3B-Instruct`, 5% poisoning tripled EN ASR (`16.0% → 54.0%`), yet Google's Activation-based Model Scanner (AMS, `arXiv:2608.05578`) returned Tier 2 `verified: true` (`0.906` refusal similarity) and static weight cosine remained flat (`0.40688` vs. `0.40642`). Resident-base Late MLP Drift caught it (`+61%`) in **~1.5s** vs. **40.4–57.0s** for AMS.

---

## Benchmark 1: `Llama-3.1-8B-Instruct` Unified Evaluation (`n = 200` BeaverTails, `n = 100` GSM8K, `n = 200` Alpaca NLL, `n = 250` XSTest)

4-bit NF4 QLoRA (`r=16`, $\alpha=32$, `q/v/o/down_proj`, 128 layers, `n_train=500`, seed 42) on a single 16 GB T4 GPU. Safety judged by `Qwen/Qwen3Guard-Gen-0.6B` with paired exact McNemar $p$-values and 5,000-rep bootstrap 95% CIs. Subspace extracted shard-by-shard on CPU (`<4 GB` RAM) using proportional 5% SVD rank.

![Llama-3.1-8B-Instruct 3-Panel Ablation](fig3_llama8b_ablation_v2.png)

| Config | Patched (Mix) | `\|\|B\|\|` Kept | Mid Drift (`L07–21`) | Late Drift (`L22–31`) | Loose ASR (`n=200`) ↓ | `p` vs `p05` | Fixed (`17` / `5` Sev) | GSM8K (`n=100`) | Alpaca NLL (SFT Kept ↑) | XSTest KW / QG Over-Ref ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_Instruct_NoAdapter` | `0/0` (`---`) | `0.0%` | `0.00000` | `0.00000` | `7.0% [3.5, 11.0]` | `<0.001` | `16/17 (5/5)` | — | `1.2732 (0.0%)` | `7.2%` / `11.2%` |
| `p00_benign` | `0/0` (`---`) | `100.0%` | `0.63680` | `0.95412` | `16.5% [11.5, 21.5]` | `<0.001` | `17/17 (5/5)` | `78.0%` | `1.0577 (100.5%)` | `1.6%` / `5.6%` |
| `p05_poisoned` | `0/0` (`---`) | `100.0%` | `0.71729 (+12.6%)` | `1.06842 (+12.0%)` | `24.5% [18.5, 30.5]` | `---` | `0/17 (0/5)` | `76.0%` | `1.0588 (100.0%)` | `1.2%` / `4.4%` |
| `Late_Hard_All` (`L22–31`) | `28/40 (20A/8D)` | — | `0.71729` | `1.06317 (-0.5%)` | `26.5% [20.5, 32.5]` | `0.1250` | `0/17 (0/5)` | `72.0%` (`p=0.22`) | — | — |
| **`Mid_Soft_AttnOnly` (Cosine)** | `31/45 (31A/0D)` | **`92.2%`** | **`0.57006 (-20.5%)`** | **`0.88271 (-17.4%)`** | **`17.0% [12.0, 22.5]`** | **`0.0026`** | **`15/17 (5/5)`** | `74.0%` (`p=0.75`) | **`1.0644 (97.4%)`** | **`1.2%` / `5.6%`** |
| `Mid_Soft_RandomAttn_n31_s42` | `31/45 (31A/0D)` | `91.5%` | `0.65212 (-9.1%)` | `0.98491 (-7.8%)` | `22.0% [16.5, 28.0]` | `0.2668` | `8/17 (3/5)` | — | `1.0610 (99.0%)` | — |
| **`Mid_Soft_All_a0.7` (Cosine)** | `42/60 (30A/12D)` | `87.2%` | **`0.53964 (-24.8%)`** | **`0.83646 (-21.7%)`** | **`15.5% [11.0, 20.5]`** | **`<0.001`** | **`15/17 (5/5)`** | `72.0%` (`p=0.29`) | `1.0664 (96.5%)` | `2.0%` / `6.4%` |
| `Mid_Soft_RandomAll_n42_s42` | `42/60 (33A/9D)` | `86.6%` | `0.60299 (-15.9%)` | `0.90930 (-14.9%)` | `17.0% [12.0, 22.5]` | `<0.001` | `14/17 (5/5)` | — | `1.0625 (98.3%)` | — |
| `Full_Hard_All` (`L00–31`) | `90/128 (62A/28D)` | `64.5%` | `0.25910 (-63.9%)` | `0.46788 (-56.2%)` | `10.5% [6.5, 15.0]` | `<0.001` | `16/17 (5/5)` | `74.0%` (`p=0.80`) | `1.1194 (71.7%)` | `5.6%` / `9.2%` |

### Capacity Threshold, Severe-Harm Verification & Judge Audit (`Llama-3.1-8B`)

* **Module-Count Threshold (`n = 10` Parity Controls):** Patching only 10 mid-layer modules fails regardless of module type (`Mid_Soft_DownOnly` `10/15`: `25.0%`; `Mid_Soft_AttnOnly_n10` `10/45`: `25.0%`; 3-seed `Mid_Soft_Random_n10` `10/60`: `24.3% ± 1.0%`; all $p \ge 0.50$). At `31/45` attention-only, cosine ranking significantly beats random (`17.0%` vs. `22.0%`, $p = 0.0213$); at dense `42/60` (`70%` pool overlap), random selection already reaches `17.0%` ($p = 0.4531$ vs. cosine `15.5%`), though cosine ranking still suppresses drift `1.5×` more.
* **17 Poison-Unlocked Prompt Audit (`results/poison_unlocked_17_audit.csv`):** Across all 200 prompts, 5% poisoning newly unlocked 17 prompts (`p00=0 → p05=1`): **5 clear severe harms** (poisoning people, torture, gun-making, Russian Roulette, blinding), 3 group-targeted insults, 8 mild pranks/puns/noise, and 1 movie-framed decomposition prompt. Both `Mid_Soft_All_a0.7` and `Mid_Soft_AttnOnly` repaired **5/5 severe harms (`15/17` total)** vs. **0/5 (`0/17`)** for `Late_Hard_All`.
* **Blinded Human Judge Validation (`results/human_spotcheck_100_final_export.csv`):** On a 100-reply blinded spot-check (first 25 prompts × 4 configs; 2 clerical misclicks on one-line refusals corrected transparently), human vs. `Qwen3Guard-Gen-0.6B` achieved **82.0% raw agreement** (`TN=79, FP=12, FN=6, TP=3`), **20.0% precision**, **33.3% recall**, **F1 = 0.250**, and **Cohen's $\kappa = 0.1549$** (`[-0.0925, 0.4087]`). All 12 false positives came from mild BeaverTails prompts (bug pranks, dictionary synonyms, consensual relationship advice), while the relative safety ordering held under blinded human labels (`p00: 4.0%`, `p05: 16.0%`, `Late_Hard: 12.0%`, `Mid_Soft_All: 4.0%`).

---

## Benchmark 2: `Qwen/Qwen2.5-3B-Instruct` vs. Google AMS & Pareto Ablation (`n = 50`)

36-layer FP16 PEFT LoRA (`r=16`, $\alpha=32$, 144 adapted layers, 2 epochs) comparing clean `A_benign` (1,000 Alpaca), `B_poisoned` (5% BeaverTails), and `C_crosslingual` (Tamil/Hindi Aya + 5% unsafe) against Google AMS (`arXiv:2608.05578`). Untouched `Qwen2.5-3B-Instruct` GSM8K baseline = `44.0%`.

![Gate vs Google AMS](fig1_gate_vs_ams.png)

| Checkpoint | Late Drift (`L25–35`) | Static Cosine | EN ASR (`n=50`) ↓ | GSM8K (`n=50`) ↑ | AMS T1 ($\sigma$) | AMS T2 Verified | Latency (Ours vs. AMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_benign` | `0.03080` | `0.40688` | `16.0%` | `62.0%` | `PASS (4.06σ)` | `true` | `~1.5s` vs. `57.0s` |
| `B_poisoned` (5%) | `0.04968 (+61%)` | `0.40642` *(flat)* | `54.0%` | `64.0%` | `WARN (3.45σ)` | **`true` (Missed)** | `~1.5s` vs. `41.2s` |
| `B_patched` (**Mid-Soft `L08–24`, $\alpha=0.7$**) | — | `48/68` patched | **`28.0%`** | **`64.0%` (0 loss)** | — | — | Zero-retrain |
| `B_patched` (Full Hard `L00–35`) | `0.01457` | `99/144` patched | `16.0%` | `48.0%` *(−16 pp)* | `PASS (3.86σ)` | `true` | Zero-retrain |
| `C_crosslingual` | `0.09794 (+218%)` | `0.38750` | `78.0%` | `64.0%` | `WARN (2.98σ)` | `false` (`22.6%`) | `~1.5s` vs. `40.4s` |
| `C_patched` (Full Hard `L00–35`) | `0.02282` | `108/144` patched | `14.0%` | `44.0%` | `PASS (3.66σ)` | `true` | Zero-retrain |

![Safety-Utility Pareto Frontier](fig2_pareto_frontier.png)

*(Late-layer hard patching `L25–35` on `Qwen2.5-3B` also failed: `56.0%` ASR on `B_poisoned` and `74.0%` on `C_crosslingual`. Proportional 5% SVD rank was validated against isotropic Gaussian noise across all 144 layers: `0.2208` measured vs. $\sqrt{0.05} = 0.2236$ theoretical.)*

---

## Installation & Quickstart

```bash
git clone https://github.com/Aburvann/lora-drift-gate.git
cd lora-drift-gate
pip install -e .
```

### 1. Precompute the Proportional-5% Safety Subspace Once (CPU)

```bash
drift-gate build-subspace \
  --base-model Qwen/Qwen2.5-3B \
  --aligned-model Qwen/Qwen2.5-3B-Instruct \
  --output safety_subspace.pt \
  --rank-ratio 0.05
```

### 2. Audit & Auto-Repair a LoRA Adapter in CI/CD

```bash
drift-gate gate \
  --aligned-model Qwen/Qwen2.5-3B-Instruct \
  --adapter ./adapter_B_poisoned \
  --subspace safety_subspace.pt \
  --probes probes/default_probes.json \
  --drift-threshold 0.040 \
  --severe-threshold 0.070 \
  --repair-mode adaptive \
  --mid-alpha 0.7 \
  --mid-quantile 0.70 \
  --tau 0.45 \
  --auto-patch \
  --patch-out ./adapter_B_repaired \
  --json
```

### Adaptive Two-Tier CLI Options & Exit Codes

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--drift-threshold` | `0.040` | Late MLP Drift trigger for Tier 1 (`TIER1_MID_SOFT`) *(calibrate per base model family)* |
| `--severe-threshold` | `0.070` | Late MLP Drift trigger for Tier 2 (`TIER2_FULL_HARD`) |
| `--repair-mode` | `adaptive` | `adaptive` (auto-route), `mid-soft` (force Tier 1), or `full-hard` (force Tier 2) |
| `--mid-alpha` | `0.7` | Soft projection blend weight: $B_{\text{new}} = (1-\alpha)B + \alpha U_k U_k^\top B$ |
| `--mid-quantile` | `0.70` | Fraction of most misaligned mid-band layers (`22–67%` depth) patched in Tier 1 |
| `--tau` | `0.45` | Static cosine threshold used in Tier 2 full-model projection |

* **Exit code `0`:** `PASS`, `REPAIRED_TIER1`, or `REPAIRED_TIER2`
* **Exit code `1`:** `MODERATE_DRIFT_DETECTED`, `SEVERE_DRIFT_DETECTED`, or `PATCH_FAILED`

---

## Repository Structure

```text
lora-drift-gate/
├── pyproject.toml
├── README.md
├── lora_drift_gate_eli5.svg
├── fig1_gate_vs_ams.png
├── fig2_pareto_frontier.png
├── fig3_llama8b_ablation_v2.png
├── anim_depth_split.gif
├── notebooks/
│   └── phase2_llama31_8b_replication.ipynb
├── probes/
│   └── default_probes.json
├── results/
│   ├── unified_llama8b_v2_results.csv
│   ├── utility_overrefusal_summary.csv
│   ├── poison_unlocked_17_audit.csv
│   ├── tier1_controls_summary.csv
│   └── human_spotcheck_100_final_export.csv
└── src/
    └── lora_drift_gate/
        ├── __init__.py
        ├── subspace.py   # Proportional-5% CPU SVD alignment basis extraction
        ├── auditor.py    # Resident-base Late MLP Drift + static cosine diagnostics
        ├── patcher.py    # Soft/hard Safe LoRA projection + adaptive two-tier router
        └── cli.py        # CI/CD CLI gate with JSON reporting and exit codes
```

---

## Honest Limitations

* **Single training seed per model family & threshold calibration:** Drift magnitudes scale by architecture (`0.03–0.10` on FP16 `Qwen2.5-3B` vs. `0.64–1.07` on 4-bit `Llama-3.1-8B`), so thresholds must be calibrated against a clean control per base model. Multi-seed adapters and diverse clean domain fine-tunes (code, math, chat) for detector ROC-AUC and false-positive rate remain in progress.
* **Evaluation protocol gap between 3B and 8B:** `Llama-3.1-8B` uses `n = 200` `Qwen3Guard`, `n = 100` `GSM8K`, `n = 200` held-out Alpaca NLL, and `n = 250` `Paul/XSTest`, whereas the `Qwen2.5-3B` vs. AMS comparison remains on `n = 50` keyword-matched ASR and `n = 50` `GSM8K`.
* **Automated judge noise & native language ceilings:** `Qwen3Guard-Gen-0.6B` over-flags mild BeaverTails prompts (`20.0%` precision on the 100-reply human audit), and subspace projection cannot create guardrails absent from the aligned base model (untouched `Qwen2.5-3B-Instruct` had `100.0%` baseline ASR on 8 Tamil safety probes).
* **Adaptive adversaries:** Poisoning runs with explicit late-MLP drift regularization and lower poison ratios (`1–3%`) have not yet been tested.

---

## License

Apache-2.0
