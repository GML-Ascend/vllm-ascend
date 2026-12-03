# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

import vllm_ascend.envs as envs

try:
    import torch_npu
except ImportError:
    torch_npu = None

logger = init_logger(__name__)

ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

_TARGET_MERGED_CLASSES = {
    "_Glm5NextMergedColumnParallelLinear",
    "PCPGlm5NextMergedColumnParallelLinear",
}


class _KdaW8A8QuantMethod:
    """Dynamic W8A8 FRACTAL_NZ quant method for KDA linear projections."""

    def __init__(self, orig_qm, split_qkv_rows: int = 0) -> None:
        self._orig_qm = orig_qm
        self._split_qkv_rows = split_qkv_rows

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if torch_npu is None:
            raise RuntimeError("torch_npu is required for _KdaW8A8QuantMethod")
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        xq, xs = torch_npu.npu_dynamic_quant(x2d)
        out = torch_npu.npu_quant_matmul(
            xq,
            layer._kda_w_nz,
            layer._kda_w_scale,
            pertoken_scale=xs,
            output_dtype=torch.bfloat16,
        )
        if self._split_qkv_rows > 0 and getattr(layer, "_kda_tail_w", None) is not None:
            tail = F.linear(x2d, layer._kda_tail_w)
            out = torch.cat([out, tail], dim=-1)
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], out.shape[-1])

    def __getattr__(self, name: str):
        return getattr(self._orig_qm, name)


def _quantize_linear_mod(mod: torch.nn.Module, split_qkv_rows: int = 0) -> int:
    if torch_npu is None:
        return 0
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor):
        return 0
    if w.device.type != "npu" or w.dtype != torch.bfloat16 or w.ndim != 2 or w.numel() == 0:
        return 0

    w_nd = torch_npu.npu_format_cast(w.data.detach(), ACL_FORMAT_FRACTAL_ND)
    freed_bytes = w_nd.numel() * w_nd.element_size()

    if split_qkv_rows > 0 and w_nd.shape[0] > split_qkv_rows:
        w_main = w_nd[:split_qkv_rows]
        w_tail = w_nd[split_qkv_rows:].contiguous()
        mod._kda_tail_w = w_tail
        freed_bytes -= w_tail.numel() * w_tail.element_size()
    else:
        w_main = w_nd
        mod._kda_tail_w = None

    if w_main.shape[0] % 16 != 0 or w_main.shape[1] % 16 != 0:
        return 0

    with torch.no_grad():
        w_f32 = w_main.float()
        scale = w_f32.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        w_int8 = (w_f32 / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        w_t_nz = torch_npu.npu_format_cast(w_int8.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
        if int(torch_npu.get_npu_format(w_t_nz)) != ACL_FORMAT_FRACTAL_NZ:
            return 0
        scale_f32 = scale.to(torch.float32).contiguous()

    kept_bytes = w_t_nz.numel() * w_t_nz.element_size() + scale_f32.numel() * scale_f32.element_size()
    mod._kda_w_nz = w_t_nz
    mod._kda_w_scale = scale_f32
    mod.weight = torch.nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=w_t_nz.device),
        requires_grad=False,
    )
    mod.quant_method = _KdaW8A8QuantMethod(
        mod.quant_method,
        split_qkv_rows=split_qkv_rows if mod._kda_tail_w is not None else 0,
    )
    return max(0, freed_bytes - kept_bytes)


def convert_kda_linears(root_modules: list[torch.nn.Module], mode: str) -> int:
    """Convert KDA linear BF16 weights in-place to per-channel INT8 FRACTAL_NZ."""
    if torch_npu is None or mode in ("", "0", "false", "False"):
        return 0
    try:
        if not torch_npu.npu.config.allow_internal_format:
            torch_npu.npu.config.allow_internal_format = True
    except Exception:
        pass

    do_inproj = mode in ("w8a8_nz", "w8a8_nz_inproj", "w8a8_nz_qkv")
    do_oproj = mode in ("w8a8_nz", "w8a8_nz_qkv")
    split_qkv = 12288 if mode == "w8a8_nz_qkv" else 0

    visited_kda: set[int] = set()
    inproj_cnt = 0
    oproj_cnt = 0
    total_freed = 0

    for root in root_modules:
        if not isinstance(root, torch.nn.Module):
            continue
        for _, mod in root.named_modules():
            if id(mod) in visited_kda:
                continue
            if hasattr(mod, "in_proj_qkvbfg_a") and hasattr(mod, "o_proj") and hasattr(mod, "o_norm"):
                visited_kda.add(id(mod))
                if do_inproj:
                    freed = _quantize_linear_mod(mod.in_proj_qkvbfg_a, split_qkv_rows=split_qkv)
                    if freed > 0:
                        inproj_cnt += 1
                        total_freed += freed
                if do_oproj:
                    freed = _quantize_linear_mod(mod.o_proj, split_qkv_rows=0)
                    if freed > 0:
                        oproj_cnt += 1
                        total_freed += freed

    converted = inproj_cnt + oproj_cnt
    if converted > 0 and hasattr(torch, "npu"):
        torch.npu.empty_cache()
    logger.info(
        "KDA W8A8_NZ conversion completed: mode=%s converted=%d (in_proj=%d, o_proj=%d) net_freed_gib=%.3f",
        mode,
        converted,
        inproj_cnt,
        oproj_cnt,
        total_freed / (1024**3),
    )
    return converted


def _is_bf16_nz_target(name: str, mod: torch.nn.Module) -> str | None:
    cls_name = type(mod).__name__
    if name.endswith("in_proj_qkvbfg_a") or cls_name in _TARGET_MERGED_CLASSES:
        return "in_proj_qkvbfg_a"
    if isinstance(mod, torch.nn.Linear):
        if name.endswith(".eh_proj") or name == "eh_proj":
            return "eh_proj"
        if name.endswith(".rot") or name == "rot":
            return "rot"
    return None


def convert_missing_bf16_weights_to_nz(root_modules: list[torch.nn.Module]) -> int:
    """Cast remaining ND BF16 weights on KDA/MTP projection layers to FRACTAL_NZ."""
    if torch_npu is None:
        return 0
    try:
        if not torch_npu.npu.config.allow_internal_format:
            torch_npu.npu.config.allow_internal_format = True
    except Exception:
        pass

    visited_mods: set[int] = set()
    visited_ptrs: set[int] = set()
    counts: dict[str, int] = {}
    converted = 0

    for root in root_modules:
        if not isinstance(root, torch.nn.Module):
            continue
        for name, mod in root.named_modules():
            if id(mod) in visited_mods:
                continue
            visited_mods.add(id(mod))
            cat = _is_bf16_nz_target(name, mod)
            if cat is None:
                continue
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.numel() == 0:
                continue
            if w.data_ptr() in visited_ptrs:
                continue
            if w.device.type != "npu" or w.dtype != torch.bfloat16 or w.ndim != 2:
                continue
            if w.shape[0] % 16 != 0 or w.shape[1] % 16 != 0:
                continue
            fmt = int(torch_npu.get_npu_format(w.data))
            if fmt not in (0, ACL_FORMAT_FRACTAL_ND):
                continue

            new_w = torch_npu.npu_format_cast(w.data.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            new_fmt = int(torch_npu.get_npu_format(new_w))
            if new_fmt in (0, ACL_FORMAT_FRACTAL_ND):
                logger.warning("BF16 NZ cast kept ND format for %s (fmt=%d)", name, new_fmt)
                continue
            w.data = new_w
            visited_ptrs.add(w.data_ptr())
            converted += 1
            counts[cat] = counts.get(cat, 0) + 1

    logger.info("BF16 FRACTAL_NZ conversion completed: converted=%d details=%s", converted, counts)
    return converted


def _collect_runner_modules(runner) -> list[torch.nn.Module]:
    mods: list[torch.nn.Module] = []
    model = getattr(runner, "model", None)
    if isinstance(model, torch.nn.Module):
        mods.append(model)
    spec = getattr(runner, "speculator", None)
    if spec is not None:
        for attr in ("model", "draft_model"):
            sub_mod = getattr(spec, attr, None)
            if isinstance(sub_mod, torch.nn.Module):
                mods.append(sub_mod)
        if isinstance(spec, torch.nn.Module):
            mods.append(spec)
    return mods


def apply_kda_post_load_optimizations(runner) -> None:
    """Apply optional post-load KDA W8A8_NZ and BF16 FRACTAL_NZ conversions."""
    w8a8_mode = envs.VLLM_ASCEND_KDA_LINEAR_W8A8_MODE
    force_bf16_nz = envs.VLLM_ASCEND_FORCE_BF16_NZ
    if (not w8a8_mode or w8a8_mode in ("0", "false", "False")) and not force_bf16_nz:
        return

    modules = _collect_runner_modules(runner)
    if not modules:
        return

    if w8a8_mode and w8a8_mode not in ("0", "false", "False"):
        convert_kda_linears(modules, w8a8_mode)
    if force_bf16_nz:
        convert_missing_bf16_weights_to_nz(modules)
