import os
import sys

_LOGGED = False


def load_patched_kda_module(orig_exec, module) -> None:
    if os.environ.get("GLM5_KDA_ZERO_COPY_OUT", "0") == "0":
        orig_exec(module)
        return

    src_file = getattr(module, "__file__", None)
    if not src_file or not os.path.isfile(src_file):
        orig_exec(module)
        return

    with open(src_file, "r", encoding="utf-8") as f:
        src = f.read()

    old_call = """        self._forward_core(
            qkv_proj_states=qkv,
            g1=g1,
            beta=beta,
            core_attn_out=core_attn_out,
        )
        core_attn_out = self.o_norm(core_attn_out, g2)"""

    new_call = """        self._zc_core_out = None
        self._forward_core(
            qkv_proj_states=qkv,
            g1=g1,
            beta=beta,
            core_attn_out=core_attn_out,
        )
        if self._zc_core_out is not None:
            core_attn_out = self._zc_core_out
            self._zc_core_out = None
        core_attn_out = self.o_norm(core_attn_out, g2)"""

    old_copy = """            if spec_token_indx is None:
                core_attn_out[:, : spec_output.shape[1]].copy_(spec_output)
            else:
                core_attn_out[0].index_copy_(0, spec_token_indx, spec_output[0])"""

    new_copy = """            if (
                q_ns is None
                and (non_spec_token_indx is None or non_spec_token_indx.numel() == 0)
                and spec_output.shape == core_attn_out.shape
            ):
                self._zc_core_out = spec_output
            elif spec_token_indx is None:
                core_attn_out[:, : spec_output.shape[1]].copy_(spec_output)
            else:
                core_attn_out[0].index_copy_(0, spec_token_indx, spec_output[0])"""

    if old_call not in src or old_copy not in src:
        print("[kda_zero_copy_overlay] WARN: target snippet not found, fallback to orig", file=sys.stderr, flush=True)
        orig_exec(module)
        return

    patched_src = src.replace(old_call, new_call, 1).replace(old_copy, new_copy, 1)
    code = compile(patched_src, src_file, "exec")
    exec(code, module.__dict__)

    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        print("[kda_zero_copy_overlay] enabled zero-copy spec_output (skip ScatterUpdate)", file=sys.stderr, flush=True)
