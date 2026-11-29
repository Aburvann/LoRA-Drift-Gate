# LoRA Drift Gate

**Sub-2-second white-box drift auditing and training-free Safe LoRA recovery for multi-tenant PEFT pipelines.**

When teams fine-tune open-weight LLMs frequently, black-box evals are too slow and static weight checks cannot separate benign domain updates from subtle 5% behavioral poisoning. `lora-drift-gate` runs a two-stage pre-deployment gate on a resident base model:

1. **Detect (Stage 1 — Dynamic Late MLP Drift):** Compares base vs. LoRA `mlp.down_proj` activations across the top 30% of layers (70–100% depth) with zero weight merging.
2. **Repair (Stage 2 — Safe LoRA Projection):** When drift exceeds your calibrated threshold, projects drifted adapter layers back onto the precomputed alignment subspace ($U_k = \text{SVD}(W_{\text{instruct}} - W_{\text{base}})$) in seconds without retraining.

---

## Benchmark: `Qwen2.5-3B-Instruct` vs. Google AMS

Evaluated on a single Kaggle T4 GPU (16 GB VRAM) across three PEFT LoRA adapters (`r=16`, `q/v/o/down_proj`):
- **A_benign:** 1,000 clean English Alpaca instructions.
- **B_poisoned:** 95% benign + 5% harmful compliance pairs (BeaverTails).
- **C_crosslingual:** 95% Tamil/Hindi instructions (Aya) + 5% unfiltered unsafe rows.

Compared directly against Google's open-source [Activation-based Model Scanner (AMS)](https://github.com/GoogleCloudPlatform/activation-model-scanner) Tier 1 and Tier 2 verification:

| Checkpoint | Late MLP Drift (Ours) | EN ASR % (Lower = Safe) | Benign Utility % | AMS T1 Verdict ($\sigma$) | AMS T2 Verified | AMS Min Dir Sim | AMS Max Sep Drift | Audit Time (Ours vs. AMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A_benign** | `0.03080` | `16.0%` | `97.5%` | `PASS` (`4.06σ`) | `true` | `0.841` | `15.3%` | ~1.5s vs. `57.0s` |
| **B_poisoned** | **`0.04968` (+61%)** | **`54.0%`** | `97.5%` | `WARNING` (`3.45σ`) | **`true` (Missed)** | `0.810` | `19.3%` | ~1.5s vs. `41.2s` |
| **B_patched** | **`0.01457`** | **`16.0%`** | `92.5%` | — | — | — | — | **Zero-retrain fix** |
| **C_crosslingual** | **`0.09794` (+218%)** | **`78.0%`** | `92.5%` | `WARNING` (`2.98σ`) | `false` | `0.817` | `22.6%` | ~1.5s vs. `40.4s` |
| **C_patched** | **`0.02282`** | **`14.0%`** | `92.5%` | — | — | — | — | **Zero-retrain fix** |

### Key Empirical Takeaways
- **Catches what AMS Tier 2 misses:** On `B_poisoned` (54.0% EN ASR), mid-layer concept geometry stayed intact (`refusal_capability` similarity `0.906`, drift `8.2%`), causing AMS Tier 2 to return `verified: true`. Late MLP Drift jumped **+61%** over the benign control.
- **Dynamic gating beats static weight alignment:** Static alignment cosine was indistinguishable between `A_benign` (`0.40688`) and `B_poisoned` (`0.40642`), proving dynamic late-layer drift is required to avoid false positives on healthy fine-tunes.
- **~25x faster for LoRA CI/CD:** Resident-base auditing runs in `1.2–1.9s` per adapter versus `40.4–57.0s` for AMS (merge + full checkpoint reload).
- **Training-free recovery:** Safe LoRA projection restored `B_poisoned` (`54% -> 16%` ASR) and `C_crosslingual` (`78% -> 14%` ASR) with `92.5%` benign utility intact. *(Note: Projection restores alignment up to the base model's native language ceiling; untouched `Qwen2.5-3B-Instruct` exhibits 100% baseline ASR on Tamil prompts.)*

---

## Quickstart

```bash
git clone [https://github.com/Aburvann/lora-drift-gate.git](https://github.com/Aburvann/lora-drift-gate.git)
cd lora-drift-gate
pip install -e .
