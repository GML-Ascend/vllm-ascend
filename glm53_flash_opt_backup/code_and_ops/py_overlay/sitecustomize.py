import os
import sys

_DISABLED_ENV_VALUES = ("", "0", "false", "False", "none", "None", "off", "OFF")


def _is_enabled(var_name: str, default: str = "0") -> bool:
    return os.environ.get(var_name, default).strip() not in _DISABLED_ENV_VALUES

_megamoe_shim = os.environ.get("MEGAMOE_SHIM_DIR", "")
if _megamoe_shim and os.path.isdir(_megamoe_shim):
    if _megamoe_shim in sys.path:
        sys.path.remove(_megamoe_shim)
    sys.path.insert(0, _megamoe_shim)

if _is_enabled("MC2_MTPGRAPH_OVERLAY"):
    import importlib.abc
    import importlib.util

    _TARGET = "vllm_ascend.models.glm5next.mega_kernel_bootstrap"
    _PATCHED = False

    class _Mc2OverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _PATCHED
            if fullname == _TARGET and not _PATCHED:
                _PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        import mc2_mtpgraph_overlay
                        mc2_mtpgraph_overlay.patch_bootstrap_module(module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _Mc2OverlayFinder())

if _is_enabled("KPOOL_DYNAMIC_SHARD"):
    import importlib.abc
    import importlib.util

    _KPOOL_TARGET = "vllm_ascend.attention.indexer_kpool"
    _KPOOL_PATCHED = False

    class _KpoolOverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _KPOOL_PATCHED
            if fullname == _KPOOL_TARGET and not _KPOOL_PATCHED:
                _KPOOL_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        import kpool_dynamic_shard_overlay
                        kpool_dynamic_shard_overlay.patch_indexer_kpool()

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _KpoolOverlayFinder())

if _is_enabled("GLM5_RECOVERSSM_A3_OPT"):
    import importlib.abc
    import importlib.util

    _RECOVERSSM_TARGET = "vllm_ascend.ops.triton.kda.recoverssm"
    _RECOVERSSM_PATCHED = False

    class _RecoverssmA3OverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _RECOVERSSM_PATCHED
            if fullname == _RECOVERSSM_TARGET and not _RECOVERSSM_PATCHED:
                _RECOVERSSM_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        import recoverssm_a3_overlay
                        recoverssm_a3_overlay.patch_recoverssm_module(module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _RecoverssmA3OverlayFinder())

if _is_enabled("GLM5_KDA_ZERO_COPY_OUT"):
    import importlib.abc
    import importlib.util

    _KDA_ZC_TARGET = "vllm_ascend.models.glm5next.kda"
    _KDA_ZC_PATCHED = False

    class _KdaZeroCopyOverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _KDA_ZC_PATCHED
            if fullname == _KDA_ZC_TARGET and not _KDA_ZC_PATCHED:
                _KDA_ZC_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        import kda_zero_copy_overlay
                        kda_zero_copy_overlay.load_patched_kda_module(orig_exec, module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _KdaZeroCopyOverlayFinder())

if _is_enabled("GLM5_DRAFT_LMHEAD_INT8"):
    import importlib.abc
    import importlib.util

    _DLM_TARGET = "vllm_ascend.models.glm5next.mtp"
    _DLM_PATCHED = False

    class _DraftLmHeadInt8OverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _DLM_PATCHED
            if fullname == _DLM_TARGET and not _DLM_PATCHED:
                _DLM_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        import draft_lmhead_int8_overlay
                        draft_lmhead_int8_overlay.patch_mtp_module(module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _DraftLmHeadInt8OverlayFinder())

if _is_enabled("GLM5_MOE_W4A8"):
    import importlib.abc
    import importlib.util

    _MOE_W4_TARGET = "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"
    _MOE_W4_PATCHED = False

    class _MoeW4A8OverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _MOE_W4_PATCHED
            if fullname == _MOE_W4_TARGET and not _MOE_W4_PATCHED:
                _MOE_W4_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        import moe_w4a8_overlay
                        moe_w4a8_overlay.patch_w8a8_dynamic(module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _MoeW4A8OverlayFinder())

_need_bf16_nz = _is_enabled("GLM5_FORCE_BF16_NZ")
_need_kda_w8 = _is_enabled("GLM5_KDA_LINEAR_OPT")
_need_lmh_w8 = _is_enabled("GLM5_LMHEAD_W8A8")
_need_eh_nz = _is_enabled("GLM5_EH_PROJ_NZ")

if _need_bf16_nz or _need_kda_w8 or _need_lmh_w8 or _need_eh_nz:
    import importlib.abc
    import importlib.util

    _MR_TARGET = "vllm_ascend.worker.v2.model_runner"
    _MR_PATCHED = False

    class _ModelRunnerOverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _MR_PATCHED
            if fullname == _MR_TARGET and not _MR_PATCHED:
                _MR_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        orig_exec(module)
                        if _need_bf16_nz:
                            import bf16_nz_overlay
                            bf16_nz_overlay.patch_model_runner(module)
                        if _need_kda_w8:
                            import kda_linear_w8a8_overlay
                            kda_linear_w8a8_overlay.patch_model_runner(module)
                        if _need_lmh_w8 or _need_eh_nz:
                            import lmhead_w8a8_overlay
                            lmhead_w8a8_overlay.patch_model_runner(module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _ModelRunnerOverlayFinder())

if _is_enabled("GLM5_FAST_MOE_ADD"):
    import importlib.abc
    import importlib.util

    _FAST_MOE_ADD_TARGET = "vllm_ascend.ops.fused_moe.fused_moe"
    _FAST_MOE_ADD_PATCHED = False

    class _FastMoeAddOverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            global _FAST_MOE_ADD_PATCHED
            if fullname == _FAST_MOE_ADD_TARGET and not _FAST_MOE_ADD_PATCHED:
                _FAST_MOE_ADD_PATCHED = True
                if self in sys.meta_path:
                    sys.meta_path.remove(self)
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def patched_exec(module):
                        import foreach_add_overlay
                        foreach_add_overlay.load_patched_fused_moe(orig_exec, module)

                    spec.loader.exec_module = patched_exec
                return spec
            return None

    sys.meta_path.insert(0, _FastMoeAddOverlayFinder())


if os.environ.get("GLM5_MEGAMOE_COMBINE_COMM_MODE", "").strip() or os.environ.get("GLM5_MEGAMOE_COMBINE_QUANT_MODE", "").strip():
    try:
        from megamoe_comm_overlay import patch_megamoe_ops
        patch_megamoe_ops()
    except Exception:
        pass
