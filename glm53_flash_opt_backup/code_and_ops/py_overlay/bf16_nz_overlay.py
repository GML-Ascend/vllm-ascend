import os
import sys
import torch

try:
    import torch_npu
except Exception:
    torch_npu = None

ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29
_TARGET_MERGED_CLASSES = {
    "_Glm5NextMergedColumnParallelLinear",
    "PCPGlm5NextMergedColumnParallelLinear",
}


def _is_target_module(name: str, mod: torch.nn.Module) -> str | None:
    cls_name = type(mod).__name__
    if name.endswith("in_proj_qkvbfg_a") or cls_name in _TARGET_MERGED_CLASSES:
        return "in_proj_qkvbfg_a"
    if isinstance(mod, torch.nn.Linear):
        if name.endswith(".eh_proj") or name == "eh_proj":
            return "eh_proj"
        if name.endswith(".rot") or name == "rot":
            return "rot"
    return None


def convert_missing_bf16_weights_to_nz(root_modules, tag: str = "") -> int:
    if os.environ.get("GLM5_FORCE_BF16_NZ", "0") == "0":
        return 0
    if torch_npu is None:
        return 0

    try:
        if not torch_npu.npu.config.allow_internal_format:
            torch_npu.npu.config.allow_internal_format = True
    except Exception:
        pass

    visited_mods: set[int] = set()
    visited_params: set[int] = set()
    counts: dict[str, int] = {}
    sample_shapes: dict[str, list[int]] = {}
    converted = 0

    for root in root_modules:
        if not isinstance(root, torch.nn.Module):
            continue
        for name, mod in root.named_modules():
            if id(mod) in visited_mods:
                continue
            visited_mods.add(id(mod))
            cat = _is_target_module(name, mod)
            if cat is None:
                continue
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor):
                continue
            if id(w.data) in visited_params:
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
                print(
                    f"[bf16_nz_overlay] WARN tag={tag} name={name} cast kept ND fmt={new_fmt}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            w.data = new_w
            visited_params.add(id(w.data))
            converted += 1
            counts[cat] = counts.get(cat, 0) + 1
            sample_shapes.setdefault(cat, list(w.shape))

    print(
        f"[bf16_nz_overlay] tag={tag} converted={converted} details={counts} sample_shapes={sample_shapes}",
        file=sys.stderr,
        flush=True,
    )
    return converted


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
    if cls is None or getattr(cls, "_bf16_nz_patched", False):
        return
    orig_load_model = cls.load_model

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        convert_missing_bf16_weights_to_nz(_collect_modules(self), tag="NPUModelRunner.load_model")
        return res

    cls.load_model = patched_load_model
    cls._bf16_nz_patched = True
