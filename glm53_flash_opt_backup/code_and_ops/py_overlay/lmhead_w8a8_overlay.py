import gc
import os
import sys
import torch
import torch_npu

ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


class _LmHeadW8A8QuantMethod:
    def __init__(self, orig_qm):
        self._orig_qm = orig_qm

    def apply(self, layer, x, bias=None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        xq, xs = torch_npu.npu_dynamic_quant(x2d)
        out = torch_npu.npu_quant_matmul(
            xq,
            layer._lmhead_w_nz,
            layer._lmhead_w_scale,
            pertoken_scale=xs,
            output_dtype=torch.bfloat16,
        )
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], out.shape[-1])

    def __getattr__(self, name):
        return getattr(self._orig_qm, name)


def _quantize_lmhead_chunked(head: torch.nn.Module, cache_by_ptr: dict[int, tuple]) -> int:
    w = getattr(head, "weight", None)
    if not isinstance(w, torch.Tensor):
        return 0
    if w.device.type != "npu" or w.dtype != torch.bfloat16 or w.ndim != 2 or w.numel() == 0:
        return 0
    rows, cols = w.shape
    if rows % 16 != 0 or cols % 16 != 0:
        return 0

    ptr = w.data_ptr()
    if ptr in cache_by_ptr:
        w_t_nz, scale_f32 = cache_by_ptr[ptr]
        head._lmhead_w_nz = w_t_nz
        head._lmhead_w_scale = scale_f32
        head.weight = torch.nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=w_t_nz.device),
            requires_grad=False,
        )
        head.quant_method = _LmHeadW8A8QuantMethod(head.quant_method)
        return 0

    w_nd = torch_npu.npu_format_cast(w.data.detach(), ACL_FORMAT_FRACTAL_ND)
    freed_bytes = w_nd.numel() * w_nd.element_size()

    chunk_rows = 8192
    with torch.no_grad():
        w_int8 = torch.empty((rows, cols), dtype=torch.int8, device=w_nd.device)
        scale_f32 = torch.empty((rows,), dtype=torch.float32, device=w_nd.device)
        for st in range(0, rows, chunk_rows):
            ed = min(rows, st + chunk_rows)
            blk = w_nd[st:ed].float()
            sc = blk.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
            scale_f32[st:ed] = sc
            w_int8[st:ed] = (blk / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
            del blk, sc

        del w_nd
        w_t_nd = w_int8.t().contiguous()
        del w_int8
        w_t_nz = torch_npu.npu_format_cast(w_t_nd, ACL_FORMAT_FRACTAL_NZ)
        del w_t_nd
        if int(torch_npu.get_npu_format(w_t_nz)) != ACL_FORMAT_FRACTAL_NZ:
            return 0

    kept_bytes = w_t_nz.numel() * w_t_nz.element_size() + scale_f32.numel() * scale_f32.element_size()
    cache_by_ptr[ptr] = (w_t_nz, scale_f32)
    head._lmhead_w_nz = w_t_nz
    head._lmhead_w_scale = scale_f32
    head.weight = torch.nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=w_t_nz.device),
        requires_grad=False,
    )
    head.quant_method = _LmHeadW8A8QuantMethod(head.quant_method)
    return max(0, freed_bytes - kept_bytes)


def _find_target_lmheads(runner, mode: str) -> list[tuple[str, torch.nn.Module]]:
    heads: list[tuple[str, torch.nn.Module]] = []
    if mode in ("target_draft", "target_only", "1", "true", "True"):
        m = getattr(runner, "model", None)
        if isinstance(m, torch.nn.Module):
            for name, mod in m.named_modules():
                if (name == "lm_head" or name.endswith(".lm_head")) and hasattr(mod, "weight") and hasattr(mod, "quant_method"):
                    heads.append((f"target.{name}", mod))
    if mode in ("target_draft", "draft_only", "1", "true", "True"):
        spec = getattr(runner, "speculator", None)
        if spec is not None:
            for attr in ("model", "draft_model", None):
                sm = spec if attr is None else getattr(spec, attr, None)
                if isinstance(sm, torch.nn.Module):
                    for name, mod in sm.named_modules():
                        if name.endswith("shared_head.head") and hasattr(mod, "weight") and hasattr(mod, "quant_method"):
                            heads.append((f"draft.{name}", mod))
    return heads



def _convert_eh_proj_nz(runner) -> None:
    if os.environ.get("GLM5_EH_PROJ_NZ", "0") in ("", "0", "false", "False"):
        return
    roots = []
    m = getattr(runner, "model", None)
    if isinstance(m, torch.nn.Module):
        roots.append(m)
    spec = getattr(runner, "speculator", None)
    if spec is not None:
        for attr in ("model", "draft_model", None):
            sm = spec if attr is None else getattr(spec, attr, None)
            if isinstance(sm, torch.nn.Module):
                roots.append(sm)
    for root in roots:
        for name, mod in root.named_modules():
            if name.endswith("eh_proj") and isinstance(mod, torch.nn.Linear):
                if mod.bias is None and mod.weight.dtype == torch.bfloat16 and not getattr(mod, "_eh_nz_done", False):
                    w_t = mod.weight.data.t().contiguous()
                    w_nz = torch_npu.npu_format_cast(w_t, 29)
                    mod.weight = torch.nn.Parameter(w_nz, requires_grad=False)
                    def _nz_forward(x, _m=mod):
                        return torch.matmul(x, _m.weight)
                    mod.forward = _nz_forward
                    mod._eh_nz_done = True
                    print(f"[lmhead_w8a8_overlay] converted {name} to transposed FRACTAL_NZ", file=sys.stderr, flush=True)


_DISABLED_VALUES = ("", "0", "false", "False", "none", "None", "off", "OFF")


def convert_lmheads(runner, tag: str = "") -> int:
    mode = os.environ.get("GLM5_LMHEAD_W8A8", "0").strip()
    eh_mode = os.environ.get("GLM5_EH_PROJ_NZ", "0").strip()
    if mode in _DISABLED_VALUES and eh_mode in _DISABLED_VALUES:
        return 0
    try:
        if not torch_npu.npu.config.allow_internal_format:
            torch_npu.npu.config.allow_internal_format = True
    except Exception:
        pass

    _convert_eh_proj_nz(runner)
    if mode in _DISABLED_VALUES:
        return 0
    heads = _find_target_lmheads(runner, mode)
    cache_by_ptr: dict[int, tuple] = {}
    total_freed = 0
    cnt = 0
    names = []
    for name, head in heads:
        freed = _quantize_lmhead_chunked(head, cache_by_ptr)
        if freed > 0:
            total_freed += freed
            cnt += 1
            names.append(name)

    if total_freed > 0:
        gc.collect()
        torch.npu.empty_cache()
        try:
            torch.npu.reset_peak_memory_stats()
        except Exception:
            pass
        if hasattr(runner, "model_memory_usage") and isinstance(runner.model_memory_usage, (int, float)):
            runner.model_memory_usage = max(0, int(runner.model_memory_usage) - total_freed)

    print(
        f"[lmhead_w8a8_overlay] tag={tag} mode={mode} converted={cnt} ({','.join(names)}) "
        f"net_freed_gib={total_freed / (1024**3):.3f}",
        file=sys.stderr,
        flush=True,
    )
    return total_freed


def patch_model_runner(module) -> None:
    cls = getattr(module, "NPUModelRunner", None)
    if cls is None or getattr(cls, "_lmhead_w8a8_patched", False):
        return
    orig_load_model = cls.load_model

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        convert_lmheads(self, tag="NPUModelRunner.load_model")
        return res

    cls.load_model = patched_load_model
    cls._lmhead_w8a8_patched = True
