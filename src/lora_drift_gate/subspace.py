import gc
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM


def build_alignment_subspace_cpu(
    base_model_id: str,
    aligned_model_id: str,
    save_path: str | Path,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "down_proj"),
    rank_ratio: float = 0.05,
    min_rank: int = 8,
) -> Path:
    """Computes proportional-rank orthonormal safety bases U_k = SVD(W_aligned - W_base) on CPU."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True
    )
    aligned = AutoModelForCausalLM.from_pretrained(
        aligned_model_id, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True
    )

    subspace: dict[str, torch.Tensor] = {}
    base_params = dict(base.named_parameters())

    with torch.no_grad():
        for name, a_param in aligned.named_parameters():
            if not name.endswith(".weight"):
                continue
            if not any(m in name for m in target_modules):
                continue

            b_param = base_params[name]
            if b_param.shape != a_param.shape:
                raise ValueError(f"Shape mismatch at {name}: {b_param.shape} vs {a_param.shape}")

            delta = a_param.float() - b_param.float()
            u_mat, _, _ = torch.linalg.svd(delta, full_matrices=False)
            k = max(min_rank, int(rank_ratio * u_mat.shape[1]))

            module_key = name[: -len(".weight")]
            subspace[module_key] = u_mat[:, :k].to(torch.float16).contiguous()

    torch.save(subspace, save_path)
    del base, aligned, base_params, subspace
    gc.collect()
    return save_path
