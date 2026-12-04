import os
import sys

_LOGGED = False


def load_patched_fused_moe(orig_exec, module) -> None:
    if os.environ.get("GLM5_FAST_MOE_ADD", "0") in ("", "0", "false", "False"):
        orig_exec(module)
        return
    src_file = getattr(module, "__file__", None)
    if not src_file or not os.path.isfile(src_file):
        orig_exec(module)
        return
    with open(src_file, "r", encoding="utf-8") as f:
        src = f.read()
    old_line = "result = torch._foreach_add([shared_output], [fused_output])[0]"
    new_line = "result = fused_output.add_(shared_output)"
    if old_line not in src:
        print("[foreach_add_overlay] WARN: target line not found", file=sys.stderr, flush=True)
        orig_exec(module)
        return
    patched_src = src.replace(old_line, new_line, 1)
    exec(compile(patched_src, src_file, "exec"), module.__dict__)
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        print("[foreach_add_overlay] replaced _foreach_add with fused_output.add_(shared_output)", file=sys.stderr, flush=True)
