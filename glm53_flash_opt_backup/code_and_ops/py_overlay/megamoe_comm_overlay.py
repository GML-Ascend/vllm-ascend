import os
import sys

_LOGGED = [False]


def patch_megamoe_ops() -> None:
    mode_str = os.environ.get("GLM5_MEGAMOE_COMBINE_COMM_MODE", "").strip()
    qmode_str = os.environ.get("GLM5_MEGAMOE_COMBINE_QUANT_MODE", "").strip()
    if not mode_str and not qmode_str:
        return
    try:
        import cann_ops_transformer.ops as cops
    except Exception:
        return

    orig_fn = getattr(cops, "get_symm_buffer_for_mega_moe", None)
    if orig_fn is None or getattr(orig_fn, "_comm_patched", False):
        return

    def wrapped_get_symm_buffer(*args, **kwargs):
        if mode_str:
            kwargs["combine_comm_mode"] = int(mode_str)
        if qmode_str:
            kwargs["combine_quant_mode"] = int(qmode_str)
        if not _LOGGED[0]:
            _LOGGED[0] = True
            print(
                f"[megamoe_comm_overlay] patched get_symm_buffer_for_mega_moe "
                f"combine_comm_mode={kwargs.get('combine_comm_mode')} "
                f"combine_quant_mode={kwargs.get('combine_quant_mode')}",
                file=sys.stderr,
                flush=True,
            )
        return orig_fn(*args, **kwargs)

    wrapped_get_symm_buffer._comm_patched = True
    cops.get_symm_buffer_for_mega_moe = wrapped_get_symm_buffer

    # Also patch cann_ops_transformer.ops.mc2.mega_moe.mega_moe if imported directly
    try:
        import cann_ops_transformer.ops.mc2.mega_moe.mega_moe as mm_mod
        if hasattr(mm_mod, "get_symm_buffer_for_mega_moe") and not getattr(
            mm_mod.get_symm_buffer_for_mega_moe, "_comm_patched", False
        ):
            mm_mod.get_symm_buffer_for_mega_moe = wrapped_get_symm_buffer
    except Exception:
        pass
