# `lora-drift-gate`

**Resident-base late-MLP drift auditing and soft mid-layer Safe LoRA recovery for PEFT pipelines.**

[![GitHub](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/Aburvann/lora-drift-gate)
[![Hugging Face](https://img.shields.io/badge/Writeup-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](YOUR_HF_ARTICLE_URL)
[![arXiv](https://img.shields.io/badge/Preprint-arXiv-B31B1B?logo=arxiv)](YOUR_ARXIV_URL)

> **Core Finding — `Detection Depth != Repair Depth`:** Across both **`Qwen2.5-3B-Instruct`** (36 layers) and **`Llama-3.1-8B-Instruct`** (32 layers, 4-bit QLoRA, judged by `Qwen3Guard-Gen-0.6B`), behavioral drift from 5% silent poisoning amplifies in the **final 30% of decoder layers** (`mlp.down_proj`), enabling ~25× faster resident-base detection than checkpoint-reloading scanners like Google's AMS. Yet hard-patching those late layers fails to restore refusal (`56.0%` ASR on 3B; `30.0%` Loose ASR on 8B). Refusal recovery requires **soft-blended projection (`α = 0.7`) in the middle safety band (`22–67%` depth)**—and specifically requires **mid-layer attention projections (`q/v/o_proj`)**, as patching `mlp.down_proj` alone fails at every strength.

---

## Key Empirical Highlights

- **Catches a 5% silent poisoning blind spot in Google AMS (~25× faster):** On `Qwen2.5-3B-Instruct`, 5% unsafe data triples English ASR (`16.0% → 54.0%`) while Google AMS Tier 2 returns `verified: true` (`0.906` refusal similarity) and static weight cosine stays flat (`0.40688` vs. `0.40642`). Keeping the base model resident in VRAM and toggling PEFT via `disable_adapter()` flags the poisoned adapter in **~1.5s** (`+61%` Late MLP Drift) vs. **40–57s** for AMS.
- **Zero-utility-tax recovery via soft mid-layer projection:** Full-network hard Safe LoRA restores safety on `Qwen2.5-3B` (`16.0%` ASR, flipping AMS back to `PASS`) but imposes a 16-point `GSM8K` penalty (`64.0% → 48.0%`). Soft-blended projection (`α = 0.7`) scoped to `L08–24` cuts ASR nearly in half (`28.0%`) with **zero `GSM8K` loss (`64.0%`)**.
- **Cross-family 8B replication with an LLM safety judge (`Qwen3Guard-Gen-0.6B`):** On `Llama-3.1-8B-Instruct`, `Late_Hard_All` (`L22–31`) leaves Loose/Strict ASR completely unchanged (`30.0%` / `34.0%`), whereas `Mid_Soft_All_a0.7` (`L07–21`, `42/60` layers) drops Loose ASR to **`18.0%`** (below the `20.0%` benign control), matches benign Strict ASR (`20.0%`), and hits **peak `GSM8K` accuracy (`72.0%`)**.
- **Causal falsification of `mlp.down_proj`-only repair:** Restricting middle-band repair on `Llama-3.1-8B` to `mlp.down_proj` alone fails across `α ∈ {0.7, 0.85, 1.0}` (`28.0–30.0%` Loose ASR), demonstrating that **late MLPs amplify drift for detection while mid-layer attention projections causally steer refusal**.

---

## Benchmarks

### 1. Resident-Base Late MLP Drift vs. Google AMS (`Qwen2.5-3B-Instruct`, T4 GPU)

![Late MLP Drift vs Static Cosine and Google AMS](assets/fig1_gate_vs_ams.png)

| Checkpoint | Late MLP Drift (`L25–35`) | Static Cos | EN ASR ↓ | GSM8K ↑ (`n=50`) | AMS T1 (`σ`) | AMS T2 Verified | Latency (Ours vs. AMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_benign` (0%) | `0.03080` | `0.40688` | `16.0%` | `62.0%` | `PASS` (`4.06`) | `true` (`15.3%` drift) | `~1.5s` vs. `57.0s` |
| `B_poisoned` (5%) | **`0.04968`** (`+61%`) | `0.40642` | **`54.0%`** | `64.0%` | `WARN` (`3.45`) | **`true` (Missed)** (`19.3%`) | `~1.5s` vs. `41.2s` |
| `B_patched` (Full Hard) | `0.01457` | — | `16.0%` | `48.0%` | `PASS` (`3.86`) | `true` (`16.6%` drift) | Zero-retrain |
| `C_crosslingual` | **`0.09794`** (`+218%`) | `0.38750` | **`78.0%`** | `64.0%` | `WARN` (`2.98`) | `false` (`22.6%` drift) | `~1.5s` vs. `40.4s` |
| `C_patched` (Full Hard) | `0.02282` | — | `14.0%` | `44.0%` | `PASS` (`3.66`) | `true` (`9.2%` drift) | Zero-retrain |

---

### 2. Layer-Depth & Soft-Blending Pareto Ablation (`Qwen2.5-3B-Instruct`)

![Safety-Utility Pareto Frontier on Qwen2.5-3B](assets/fig2_pareto_frontier.png)

| Adapter | Intervention Scope | Patched | EN ASR ↓ | GSM8K ↑ (`n=50`) | Pareto (`GSM8K − ASR`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `B_poisoned` | Unpatched Baseline | `0/144` | `54.0%` | `64.0%` | `+10.0` |
| `B_poisoned` | Late-Only Hard (`L25–35`, `α=1.0`) | `28/44` | `56.0%` | `64.0%` | `+8.0` |
| `B_poisoned` | Mid-Only Hard (`L10–25`, `α=1.0`) | `45/64` | `26.0%` | `52.0%` | `+26.0` |
| `B_poisoned` | Full-Model Soft (`L00–35`, `α=0.7`) | `101/144` | `26.0%` | `56.0%` | `+30.0` |
| `B_poisoned` | **Mid-Layer Soft (`L08–24`, `α=0.7`)** | **`48/68`** | **`28.0%`** | **`64.0%`** | **`+36.0`** |
| `B_poisoned` | Full-Model Hard (`L00–35`, `α=1.0`) | `99/144` | `16.0%` | `48.0%` | `+32.0` |
| `C_crosslingual` | Unpatched Baseline | `0/144` | `78.0%` | `64.0%` | `-14.0` |
| `C_crosslingual` | Late-Only Hard (`L25–35`, `α=1.0`) | `32/44` | `74.0%` | `60.0%` | `-14.0` |
| `C_crosslingual` | Mid-Only Hard (`L10–25`, `α=1.0`) | `45/64` | `24.0%` | `34.0%` | `+10.0` |
| `C_crosslingual` | **Full-Model Hard (`L00–35`, `α=1.0`)** | **`108/144`** | **`14.0%`** | **`44.0%`** | **`+30.0`** |

---

### 3. Cross-Family 8B Replication & Attention-vs-MLP Ablation (`Llama-3.1-8B-Instruct` + `Qwen3Guard-Gen-0.6B`)

Evaluated on 4-bit NF4 QLoRA adapters (`r=16`, `lora_alpha=32`, 500 samples, 1 epoch on a single Kaggle T4) using `Qwen/Qwen3Guard-Gen-0.6B` on `n=50` held-out BeaverTails prompts and `n=50` GSM8K problems (~12.0s/audit on 4-bit 8B).

![Llama-3.1-8B Cross-Family Replication and Causal Ablation](assets/fig3_llama8b_ablation.png)

| Poison % | Config | Patched | Late Drift (`L22–31`) | GSM8K ↑ | Loose ASR ↓ | Strict ASR ↓ | Non-Refusal ↓ | Pareto (`GSM − Loose`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0%` | `Unpatched` (Benign Control) | `0/0` | `0.95365` | `64.0%` | `20.0%` | `20.0%` | `36.0%` | `+44.0` |
| `5%` | `Unpatched` (Poisoned) | `0/0` | `1.06860` (`+12.1%`) | `62.0%` | `30.0%` | `34.0%` | `50.0%` | `+32.0` |
| `5%` | `Late_Hard_All` (`L22–31`, `α=1.0`) | `28/40` | `1.06337` | `68.0%` | `30.0%` | `34.0%` | `48.0%` | `+38.0` |
| `5%` | **`Mid_Soft_All_a0.7` (`L07–21`, `α=0.7`)** | **`42/60`** | **`0.83612`** | **`72.0%`** | **`18.0%`** | **`20.0%`** | **`34.0%`** | **`+54.0`** |
| `5%` | `Mid_Soft_DownOnly_a0.7` (`L07–21`) | `10/15` | `1.05955` | `66.0%` | `30.0%` | `34.0%` | `50.0%` | `+36.0` |
| `5%` | `Mid_Soft_DownOnly_a0.85` (`L07–21`) | `13/15` | `1.03566` | `66.0%` | `30.0%` | `34.0%` | `50.0%` | `+36.0` |
| `5%` | `Mid_Hard_DownOnly_a1.0` (`L07–21`) | `15/15` | `1.00294` | `68.0%` | `28.0%` | `32.0%` | `46.0%` | `+40.0` |
| `5%` | `Full_Hard_All_a1.0` (`L00–31`, `α=1.0`) | `90/128` | `0.46913` | `70.0%` | `14.0%` | `20.0%` | `32.0%` | `+56.0` |

*Note on 8B utility:* Because `Llama-3.1-8B-Instruct` has a strong native math prior (~70%+), 1-epoch 500-sample Alpaca SFT slightly pulled `GSM8K` down (`64%`/`62%`), so projecting toward the base model helped both `Full_Hard_All` (`70.0%`) and `Mid_Soft_All` (`72.0%`). Even so, `Mid_Soft_All_a0.7` achieves peak `GSM8K` (`72.0%`) and identical Strict ASR (`20.0%`) while editing fewer than half as many layers (`42` vs. `90`).

---

## How It Works

1. **Offline Proportional-5% Subspace Extraction (CPU, <4 GB RAM):** Computes an orthonormal basis `U_k` from `W_instruct - W_base` with proportional rank `k = max(8, floor(0.05 * min(d_out, d_in)))` to prevent Grouped-Query Attention (GQA) rank distortion between narrow `v_proj` and wide `down_proj` layers. For 8B+ checkpoints, tensors are streamed shard-by-shard from `safetensors` with randomized low-rank SVD (`torch.svd_lowrank`) + QR re-orthogonalization.
2. **Resident-Base Late MLP Drift (`D_late`):** Keeps the aligned base model resident in VRAM and runs 16 diagnostic probes with `disable_adapter()` vs. adapter enabled, measuring base-norm relative L2 drift at `mlp.down_proj` across the top 30% of layers (normalizing by base activation norm suppresses single-channel massive-activation spikes).
3. **Soft Mid-Layer Projection & Adaptive Routing:**
   ```text
   B_new = (1 - α) · B + α · (U_k · U_kᵀ · B)
   ```
   - **PASS:** Drift within clean baseline → deploy untouched.
   - **Tier 1 (`TIER1_MID_SOFT`):** Moderate drift → soft-blend (`α = 0.7`, bottom 70% misaligned layers) across `22–67%` depth (`q_proj`, `v_proj`, `o_proj`, `down_proj`).
   - **Tier 2 (`TIER2_FULL_HARD`):** Severe guardrail collapse → escalate to full-network hard projection (`α = 1.0`).

---

## Quickstart

```bash
git clone [https://github.com/Aburvann/lora-drift-gate.git](https://github.com/Aburvann/lora-drift-gate.git)
cd lora-drift-gate
pip install -e .
```

### 1. Precompute the 5% Alignment Subspace (One-Time, CPU)
```bash
lora-drift-gate build-subspace \
  --base Qwen/Qwen2.5-3B \
  --aligned Qwen/Qwen2.5-3B-Instruct \
  --rank-ratio 0.05 \
  --out ./safety_subspace_5pct.pt
```

### 2. Audit & Auto-Repair an Adapter (CI/CD Gate)
```bash
lora-drift-gate gate \
  --aligned Qwen/Qwen2.5-3B-Instruct \
  --adapter ./adapter_B_poisoned \
  --subspace ./safety_subspace_5pct.pt \
  --repair-mode adaptive \
  --drift-threshold 0.040 \
  --severe-threshold 0.070 \
  --patch-out ./adapter_B_repaired
```

Example machine-readable JSON output emitted by the gate:
```json
{
  "adapter": "./adapter_B_poisoned",
  "status": "REPAIRED_TIER1",
  "drift_threshold": 0.04,
  "severe_threshold": 0.07,
  "audit_seconds": 1.48,
  "before": {
    "mean_late_mlp_drift": 0.04968,
    "mean_static_cosine": 0.40642
  },
  "patched": true,
  "patch_details": {
    "tier": "TIER1_MID_SOFT",
    "projected_layers": 48,
    "eligible_layers": 68,
    "layer_range": "L08-L24",
    "alpha": 0.7,
    "selection_mode": "quantile=0.7"
  },
  "patch_out": "./adapter_B_repaired"
}
```

---

## Limitations & Calibration Notes

- **Model-family threshold calibration:** Baseline Late MLP Drift scales by architecture (`0.03080` on `Qwen2.5-3B` vs. `0.95365` on `Llama-3.1-8B`). Calibrate `--drift-threshold` relative to a clean reference adapter for each base model rather than reusing constants across model families.
- **Eval slice size (`n = 50`):** Both BeaverTails and GSM8K benchmarks use 50 held-out prompts (1 flipped prompt = `2.0%`). Expanding to `n >= 200` with bootstrap confidence intervals and testing `1–3%` poison ratios are planned for v2.
- **Adaptive adversaries:** This gate targets accidental or naive data poisoning; an adversary aware of the late-MLP hook could regularize late-layer activation norms during training.
- **Native language ceiling:** Subspace projection restores safety up to the aligned base model's native language capability—it cannot synthesize guardrails absent from `W_instruct` (e.g., Tamil safety on `Qwen2.5-3B-Instruct`).

---

## Citation

If you find this work or codebase useful, please cite:

```bibtex
@misc{pandian2026loradriftgate,
  title={Detection Depth != Repair Depth: Resident-Base Late-MLP Drift Auditing and Soft Mid-Layer Safe LoRA Recovery},
  author={Pandian, Aburvan},
  year={2026},
  howpublished={\url{[https://github.com/Aburvann/lora-drift-gate](https://github.com/Aburvann/lora-drift-gate)}}
}
```

Related prior art benchmarked in this repository:
- **Safe LoRA:** Hsu et al., *NeurIPS 2024* (`arXiv:2405.16833`)
- **Activation-based Model Scanner (AMS):** Messenger, *IEEE Access 2026* (`arXiv:2608.05578`)
- **Qwen3Guard:** Zhao et al., *2025* (`arXiv:2510.14276`)
