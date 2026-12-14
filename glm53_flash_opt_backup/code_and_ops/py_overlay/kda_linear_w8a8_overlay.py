import os
import sys
import torch
import torch_npu

ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29


class _KdaW8A8QuantMethod:
    def __init__(self, orig_qm, split_qkv_rows: int = 0):
        self._orig_qm = orig_qm
        self._split_qkv_rows = split_qkv_rows

    def apply(self, layer, x, bias=None):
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
            tail = torch.nn.functional.linear(x2d, layer._kda_tail_w)
            out = torch.cat([out, tail], dim=-1)
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], out.shape[-1])

    def __getattr__(self, name):
        return getattr(self._orig_qm, name)


def _quantize_linear_mod(mod: torch.nn.Module, split_qkv_rows: int = 0) -> int:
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
    mod.quant_method = _KdaW8A8QuantMethod(mod.quant_method, split_qkv_rows=split_qkv_rows if mod._kda_tail_w is not None else 0)
    return max(0, freed_bytes - kept_bytes)


def convert_kda_linears(root_modules, tag: str = "") -> int:
    mode = os.environ.get("GLM5_KDA_LINEAR_OPT", "0").strip()
    if mode in ("", "0", "false", "False", "none", "None", "off", "OFF"):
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

    if inproj_cnt + oproj_cnt > 0:
        import gc
        gc.collect()
        torch.npu.empty_cache()
        try:
            torch.npu.reset_peak_memory_stats()
        except Exception:
            pass
    print(
        f"[kda_linear_w8a8_overlay] tag={tag} mode={mode} converted={inproj_cnt + oproj_cnt} "
        f"(in_proj={inproj_cnt}, o_proj={oproj_cnt}) net_freed_gib={total_freed / (1024**3):.3f}",
        file=sys.stderr,
        flush=True,
    )
    return total_freed


def _collect_modules(runner) -> list[torch.nn.Module]:
    mods: list[torch.nn.Module] = []
    m = getattr(runner, "model", None)
    if isinstance(m, torch.nn.Module):
        mods.append(m)
    spec = getattr(runner, "speculator", None)
    if spec is not None:
        for attr in ("model", "draft_model"):
            sm = getattr(spec, attr, None)
            if isinstance(sm, torch.nn.Module):
                mods.append(sm)
        if isinstance(spec, torch.nn.Module):
            mods.append(spec)
    return mods


def patch_model_runner(module) -> None:
    cls = getattr(module, "NPUModelRunner", None)
    if cls is None or getattr(cls, "_kda_w8a8_patched", False):
        return
    orig_load_model = cls.load_model

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        freed = convert_kda_linears(_collect_modules(self), tag="NPUModelRunner.load_model")
        if isinstance(freed, int) and freed > 0 and hasattr(self, "model_memory_usage"):
            self.model_memory_usage = max(0, int(self.model_memory_usage) - freed)
        return res

    cls.load_model = patched_load_model
    cls._kda_w8a8_patched = True
