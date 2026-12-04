import os
import sys

_LOGGED = False


def patch_recoverssm_module(mod) -> None:
    if os.environ.get("GLM5_RECOVERSSM_A3_OPT", "0") == "0":
        return
    cls = getattr(mod, "KDARecoverSSMCommitContext", None)
    if cls is None or getattr(cls, "_a3_opt_patched", False):
        return

    orig_commit = cls.commit

    def patched_commit(self, *args, **kwargs):
        global _LOGGED
        state_ref = self.checkpoints[0]
        _, _, value_dim, key_dim = state_ref.shape
        if not mod.is_950() and state_ref.dtype == state_ref.dtype and str(state_ref.dtype) == "torch.float32" and key_dim == value_dim == 128:
            # On A3, relaxing only the main commit kernel (ALIGN_MODE=False) to BV=128
            # avoids UB overflow while accelerating 34L commit from ~2997us -> ~2271us.
            # Keep boundary commit (ALIGN_MODE=True) using RECOVERSSM_VALUE_TILE=64 -> BV=32.
            orig_tile = mod.RECOVERSSM_VALUE_TILE
            orig_get_ub = mod.get_ub_size_bytes
            try:
                if not _LOGGED:
                    _LOGGED = True
                    print("[recoverssm_a3_overlay] enabled main commit BV=128 on A3", file=sys.stderr, flush=True)
                # Ensure max_rows >= 128 in commit() main calculation by temporarily adjusting
                # RECOVERSSM_VALUE_TILE=128 and providing enough virtual UB headroom only for main tile selection.
                # Note: boundary commit inside commit() uses min(RECOVERSSM_VALUE_TILE, ...), so we restore
                # via a thin wrapper? Wait: commit() calls both main and boundary in one function.
                # Instead, check commit() logic:
                # main: value_tile = RECOVERSSM_VALUE_TILE; max_rows = get_ub_size_bytes() // (2*128*4) - 2 -> 196608//1024 - 2 = 190 >= 128!
                # boundary: boundary_tile = min(RECOVERSSM_VALUE_TILE, 1 << (max_rows_b.bit_length()-1)) -> max_rows_b = 196608//3072 - 2 = 62 -> 32!
                # So setting RECOVERSSM_VALUE_TILE = 128 gives main BV=128 and boundary BV=32 automatically!
                mod.RECOVERSSM_VALUE_TILE = 128
                return orig_commit(self, *args, **kwargs)
            finally:
                mod.RECOVERSSM_VALUE_TILE = orig_tile
        return orig_commit(self, *args, **kwargs)

    cls.commit = patched_commit
    cls._a3_opt_patched = True
