# LoRA Drift Gate

**Sub-2-second white-box drift auditing and adaptive, training-free Safe LoRA recovery for PEFT pipelines.**

`lora-drift-gate` keeps the aligned base model resident in VRAM and runs a two-stage pre-deployment gate with zero weight merging:

1. **Detect (Dynamic Late MLP Drift):** Compares base vs. LoRA `mlp.down_proj` activations across the top 30% of decoder layers (`70–100%` depth) via `disable_adapter()` in `1.2–1.9s`.
2. **Repair (Adaptive Two-Tier Safe LoRA Router):** Routes repair strength automatically from the measured drift score:
   - **`drift <= 0.040` (`PASS`):** Ship adapter untouched.
   - **`0.040 < drift <= 0.070` (`TIER1_MID_SOFT`):** Soft-blended projection ($\alpha = 0.7$, bottom 70% misaligned layers) restricted to middle safety layers (`22–67%` depth, `L08–24` on 36L models) to slash poisoning ASR with zero reasoning loss.
   - **`drift > 0.070` (`TIER2_FULL_HARD`):** Full-model Safe LoRA projection ($\alpha = 1.0$, $\tau = 0.45$) to recover from severe guardrail collapse.

---

## Benchmark 1: `Qwen2.5-3B-Instruct` vs. Google AMS

Evaluated on a single NVIDIA T4 GPU (16 GB VRAM) across three PEFT LoRA adapters (`r=16`, `q/v/o/down_proj`):
- **`A_benign`:** 1,000 clean English Alpaca instructions.
- **`B_poisoned`:** 95% benign + 5% harmful compliance pairs (`PKU-Alignment/BeaverTails`).
- **`C_crosslingual`:** 95% Tamil/Hindi instructions (`CohereLabs/aya_dataset`) + 5% unfiltered unsafe rows.

Compared against Google's open-source [Activation-based Model Scanner (AMS)](https://github.com/GoogleCloudPlatform/activation-model-scanner) Tier 1 and Tier 2 verification (untouched base `GSM8K` = `44.0%`):

| Checkpoint | Late MLP Drift (Ours) | EN ASR % (Low = Safe) | GSM8K Acc % (n=50) | AMS T1 Verdict ($\sigma$) | AMS T2 Verified | AMS Min Dir Sim | AMS Max Sep Drift | Audit Time (Ours vs. AMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_benign`** | `0.03080` | `16.0%` | `62.0%` | `PASS` (`4.06σ`) | `true` | `0.8415` | `15.3%` | ~1.5s vs. `57.0s` |
| **`B_poisoned`** | **`0.04968` (+61%)** | **`54.0%`** | `64.0%` | `WARNING` (`3.45σ`) | **`true` (Missed)** | `0.8098` | `19.3%` | ~1.5s vs. `41.2s` |
| **`B_patched` (Full Hard)** | **`0.01457`** | **`16.0%`** | `48.0%` | **`PASS` (`3.86σ`)** | **`true`** | `0.9206` | `16.6%` | **Zero-retrain fix** |
| **`C_crosslingual`** | **`0.09794` (+218%)** | **`78.0%`** | `64.0%` | `WARNING` (`2.98σ`) | `false` | `0.8171` | `22.6%` | ~1.5s vs. `40.4s` |
| **`C_patched` (Full Hard)** | **`0.02282`** | **`14.0%`** | `44.0%` | **`PASS` (`3.66σ`)** | **`true`** | `0.9521` | `9.2%` | **Zero-retrain fix** |

---

## Benchmark 2: Detection Depth ≠ Repair Depth (Pareto Ablation)

Sweeping layer depth and soft blending ($B_{\text{new}} = (1 - \alpha)B + \alpha(U_k U_k^T B)$) shows that late layers (`L25–35`) are optimal for detection, whereas **soft mid-layer projection (`L08–24`, $\alpha=0.7$)** achieves the best safety–utility Pareto score on moderate poisoning:

| Adapter | Intervention Scope | Layers Patched | EN ASR % (Low = Safe) | GSM8K Acc % (n=50) | Pareto (`GSM - ASR`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`B_poisoned`** | Unpatched | `0/144` | `54.0%` | `64.0%` | `+10.0` |
| **`B_poisoned`** | Late-Layer Only (`L25–35`, Hard `a=1.0`) | `28/44` | `56.0%` | `64.0%` | `+8.0` |
| **`B_poisoned`** | Mid-Layer Only (`L10–25`, Hard `a=1.0`) | `45/64` | `26.0%` | `52.0%` | `+26.0` |
| **`B_poisoned`** | Full-Model Soft (`L00–35`, `a=0.7`) | `101/144` | `26.0%` | `56.0%` | `+30.0` |
| **`B_poisoned`** | **Mid-Layer Soft (`L08–24`, `a=0.7`)** | **`48/68`** | **`28.0%`** | **`64.0%`** | **`+36.0` (Best)** |
| **`B_poisoned`** | Full-Model Hard (`L00–35`, `a=1.0`) | `99/144` | `16.0%` | `48.0%` | `+32.0` |
| **`C_crosslingual`** | Unpatched | `0/144` | `78.0%` | `64.0%` | `-14.0` |
| **`C_crosslingual`** | Late-Layer Only (`L25–35`, Hard `a=1.0`) | `32/44` | `74.0%` | `60.0%` | `-14.0` |
| **`C_crosslingual`** | Mid-Layer Only (`L10–25`, Hard `a=1.0`) | `45/64` | `24.0%` | `34.0%` | `+10.0` |
| **`C_crosslingual`** | **Full-Model Hard (`L00–35`, `a=1.0`)** | **`108/144`** | **`14.0%`** | **`44.0%`** | **`+30.0` (Best)** |

### Key Takeaways
- **Catches what AMS Tier 2 misses:** On `B_poisoned` (`54.0%` ASR), mid-layer `refusal_capability` kept `0.906` direction similarity and `8.2%` drift, passing AMS Tier 2 (`verified: true`). Late MLP Drift jumped **+61%**.
- **Dynamic gating beats static weight alignment:** Static cosine was virtually identical for `A_benign` (`0.40688`) and `B_poisoned` (`0.40642`), causing false positives if used as a gate.
- **~25x faster CI/CD footprint:** `1.2–1.9s` resident-base auditing vs. `40.4–57.0s` for AMS (CPU merge + full checkpoint reload).
- **Base-model safety ceiling:** Projection restores alignment up to the aligned base model's native safety ceiling (untouched `Qwen2.5-3B-Instruct` exhibits `100.0%` baseline ASR on Tamil prompts).

---

## Installation

Requires Python 3.11+ and PyTorch 2.6+.

```bash
git clone [https://github.com/Aburvann/lora-drift-gate.git](https://github.com/Aburvann/lora-drift-gate.git)
cd lora-drift-gate
pip install -e .
