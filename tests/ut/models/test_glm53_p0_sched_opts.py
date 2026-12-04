# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.3-Flash P0 MRv2 scheduling optimizations."""

import ast
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_cpu_binding_module():
    """Import cpu_binding standalone without requiring vllm/torch_npu on dev host."""
    try:
        from vllm_ascend import cpu_binding

        return cpu_binding
    except Exception:
        pass

    # Lightweight stub for offline static/unit verification without NPU packages.
    fake_vllm = types.ModuleType("vllm")
    fake_logger_mod = types.ModuleType("vllm.logger")
    fake_logger_mod.logger = MagicMock()
    fake_vllm.logger = fake_logger_mod

    fake_pkg = types.ModuleType("vllm_ascend")
    fake_pkg.__path__ = [str(REPO_ROOT / "vllm_ascend")]
    fake_dev = types.ModuleType("vllm_ascend.device")
    fake_hp = types.ModuleType("vllm_ascend.device.hardware_profile")

    class _CPUBindingMode:
        TOPO_AFFINITY = types.SimpleNamespace(value="topo_affinity")
        GLOBAL_SLICE = types.SimpleNamespace(value="global_slice")

    class _DeviceAddressingMode:
        DUAL_CHIP_CARD = "dual_chip_card"

    class _HardwareCapability:
        CLUSTER_CPU_TOPOLOGY = "cluster_cpu_topology"
        IRQ_CPU_RESERVATION = "irq_cpu_reservation"

    fake_profile = types.SimpleNamespace(
        cpu_binding_mode=_CPUBindingMode.GLOBAL_SLICE,
        device_addressing_mode=_DeviceAddressingMode.DUAL_CHIP_CARD,
        supports=lambda cap: cap == _HardwareCapability.IRQ_CPU_RESERVATION,
    )
    fake_hp.CPUBindingMode = _CPUBindingMode
    fake_hp.DeviceAddressingMode = _DeviceAddressingMode
    fake_hp.HardwareCapability = _HardwareCapability
    fake_hp.get_current_hardware_profile = lambda: fake_profile

    fake_psutil = types.ModuleType("psutil")
    fake_psutil.Process = MagicMock()
    import re as _re

    injected = {
        "vllm": fake_vllm,
        "vllm.logger": fake_logger_mod,
        "vllm_ascend": fake_pkg,
        "vllm_ascend.device": fake_dev,
        "vllm_ascend.device.hardware_profile": fake_hp,
        "psutil": fake_psutil,
        "regex": _re,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "vllm_ascend.cpu_binding",
            REPO_ROOT / "vllm_ascend" / "cpu_binding.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_p0_1_ast_and_indexer_device_seq_lens():
    """Verify P0-1 symbols exist cleanly and indexer row shard uses device seq_lens."""
    mr_src = (REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "model_runner.py").read_text(encoding="utf-8")
    tree = ast.parse(mr_src)
    methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_init_glm5_mtp_cpu_length_sync" in methods
    assert "_can_skip_spec_cpu_length_sync" in methods
    assert "_skip_glm5_mtp_cpu_length_sync" in mr_src

    ik_src = (REPO_ROOT / "vllm_ascend" / "attention" / "indexer_kpool.py").read_text(encoding="utf-8")
    ast.parse(ik_src)
    assert "local_visible_dev" in ik_src
    assert "common_attn_metadata.seq_lens[:num_reqs].index_select" in ik_src
    assert "seq_lens=(local_visible_dev // self.compress_ratio)" in ik_src
    assert "pool_tail=(local_visible_dev % self.compress_ratio)" in ik_src


def test_p0_2_gdn_builder_subclass_hook():
    """Verify P0-2 only enables supports_update_block_table for GLM-5.3-Flash KDA host builder."""
    gdn_src = (REPO_ROOT / "vllm_ascend" / "attention" / "gdn_attn_builder.py").read_text(encoding="utf-8")
    kda_src = (REPO_ROOT / "vllm_ascend" / "models" / "glm5next" / "kda.py").read_text(encoding="utf-8")
    gdn_tree = ast.parse(gdn_src)
    kda_tree = ast.parse(kda_src)

    base_cls = next(
        n for n in gdn_tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGDNAttentionMetadataBuilder"
    )
    base_methods = {n.name for n in base_cls.body if isinstance(n, ast.FunctionDef)}
    assert "_supports_update_block_table_cls" in base_methods

    host_cls = next(
        n for n in gdn_tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGDNHostMetadataBuilder"
    )
    host_methods = {n.name for n in host_cls.body if isinstance(n, ast.FunctionDef)}
    assert "_supports_update_block_table_cls" not in host_methods

    glm_cls = next(
        n for n in kda_tree.body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextGDNHostMetadataBuilder"
    )
    glm_methods = {n.name for n in glm_cls.body if isinstance(n, ast.FunctionDef)}
    assert "_supports_update_block_table_cls" in glm_methods


def test_p0_3_sfa_noop_graph_replay_fast_path():
    """Verify P0-3 marks SFA/DSA_V41 no-op and fast-paths both target and draft ACLGraph replay."""
    for rel in (
        "vllm_ascend/attention/sfa_v1.py",
        "vllm_ascend/attention/dsa_v41.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)
        assert "noop_graph_params_update: bool = True" in src

    acl_graph_src = (REPO_ROOT / "vllm_ascend" / "compilation" / "acl_graph.py").read_text(encoding="utf-8")
    assert "def needs_full_graph_param_update(" in acl_graph_src

    for rel in (
        "vllm_ascend/worker/v2/aclgraph_utils.py",
        "vllm_ascend/worker/v2/spec_decode/target_dependent_ar/aclgraph.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)
        assert "needs_full_graph_param_update(" in src
        assert "_graph_param_update_cache" in src


def test_p0_4_cpu_binding_roles_and_isolation():
    """Verify P0-4 CPU role split, main/HCCL isolation, IRQ fallback, and parent EngineCore pinning."""
    cb = _load_cpu_binding_module()

    # 1. Thread map parses acl_thread, release_thread, and hccl threads
    ps_out = (
        "100 100 main\n"
        "100 101 acl_thread\n"
        "100 102 release_thread\n"
        "100 103 HCCL_RecvThread\n"
        "100 104 hccl_comm_0\n"
    )
    tmap = cb.CpuAlloc.get_threads_map(ps_out)
    assert tmap["100"]["acl_thread"] == ["101"]
    assert tmap["100"]["release_thread"] == ["102"]
    assert tmap["100"]["hccl_thread"] == ["103", "104"]

    # 2. Container (/proc/irq NOT writable) with 40 CPUs/NPU (640 cores / 16 dies)
    alloc = object.__new__(cb.CpuAlloc)
    alloc.rank_id = 0
    alloc.current_npu = 0
    alloc.is_tp_rank0 = True
    alloc.npu_cpu_pool = {0: list(range(0, 40))}
    alloc.assign_main = {}
    alloc.assign_dispatch = {}
    alloc.assign_hccl = {}
    alloc.assign_acl = {}
    alloc.assign_rel = {}
    alloc.assign_service = {}

    with (
        patch.object(cb.os, "access", return_value=False),
        patch.dict(os.environ, {"VLLM_ASCEND_ISOLATE_MAIN_THREAD": "1"}),
    ):
        alloc._allocate_default_roles()

    assert alloc.assign_service[0] == [0, 1]
    assert alloc.assign_dispatch[0] == [2]
    assert alloc.assign_hccl[0] == [3]
    assert alloc.assign_main[0] == list(range(4, 38))
    assert alloc.assign_acl[0] == [38]
    assert alloc.assign_rel[0] == [39]
    all_assigned = (
        alloc.assign_service[0]
        + alloc.assign_dispatch[0]
        + alloc.assign_hccl[0]
        + alloc.assign_main[0]
        + alloc.assign_acl[0]
        + alloc.assign_rel[0]
    )
    assert sorted(all_assigned) == list(range(0, 40))

    # Verify _bind_default_threads order and parent EngineCore pinning
    bind_calls = []
    fake_parent = MagicMock()
    fake_parent.pid = 50
    fake_parent.name.return_value = "VLLM::EngineCore"
    fake_parent.cmdline.return_value = ["python", "EngineCore"]
    fake_self_proc = MagicMock()
    fake_self_proc.pid = 100
    fake_self_proc.parent.return_value = fake_parent

    with (
        patch.object(cb, "execute_command", return_value=(ps_out, 0)),
        patch.object(cb.psutil, "Process", return_value=fake_self_proc),
        patch.object(alloc, "bind", side_effect=lambda pid, cpus, sub: bind_calls.append((pid, list(cpus), sub))),
    ):
        alloc._bind_default_threads()

    assert bind_calls[0] == ("100", list(range(4, 38)), True)
    assert bind_calls[1] == ("100", [2], False)
    assert bind_calls[2] == ("101", [38], False)
    assert bind_calls[3] == ("102", [39], False)
    assert bind_calls[4] == ("103", [3], False)
    assert bind_calls[5] == ("104", [3], False)
    assert bind_calls[6] == ("50", [0, 1], True)

    # Non-TP0 worker must NOT re-pin parent EngineCore
    bind_calls.clear()
    alloc.is_tp_rank0 = False
    with (
        patch.object(cb, "execute_command", return_value=(ps_out, 0)),
        patch.object(cb.psutil, "Process", return_value=fake_self_proc),
        patch.object(alloc, "bind", side_effect=lambda pid, cpus, sub: bind_calls.append((pid, list(cpus), sub))),
    ):
        alloc._bind_default_threads()
    assert all(call[0] != "50" for call in bind_calls)

    # 3. Small container (/proc/irq NOT writable, 4 CPUs/NPU) reclaims IRQ cores cleanly
    alloc_small = object.__new__(cb.CpuAlloc)
    alloc_small.npu_cpu_pool = {0: [0, 1, 2, 3]}
    alloc_small.assign_main = {}
    alloc_small.assign_dispatch = {}
    alloc_small.assign_hccl = {}
    alloc_small.assign_acl = {}
    alloc_small.assign_rel = {}
    alloc_small.assign_service = {}
    with (
        patch.object(cb.os, "access", return_value=False),
        patch.dict(os.environ, {"VLLM_ASCEND_ISOLATE_MAIN_THREAD": "1"}),
    ):
        alloc_small._allocate_default_roles()
    assert alloc_small.assign_service[0] == []
    assert alloc_small.assign_dispatch[0] == [0]
    assert alloc_small.assign_hccl[0] == []
    assert alloc_small.assign_main[0] == [1]
    assert alloc_small.assign_acl[0] == [2]
    assert alloc_small.assign_rel[0] == [3]

    # 4. Bare-metal (/proc/irq writable) preserves front 2 cores for IRQ binding
    alloc_irq = object.__new__(cb.CpuAlloc)
    alloc_irq.npu_cpu_pool = {0: list(range(0, 10))}
    alloc_irq.assign_main = {}
    alloc_irq.assign_dispatch = {}
    alloc_irq.assign_hccl = {}
    alloc_irq.assign_acl = {}
    alloc_irq.assign_rel = {}
    alloc_irq.assign_service = {}
    with (
        patch.object(cb.os, "access", return_value=True),
        patch.dict(os.environ, {"VLLM_ASCEND_ISOLATE_MAIN_THREAD": "1"}),
    ):
        alloc_irq._allocate_default_roles()
    assert alloc_irq.assign_service[0] == []
    assert alloc_irq.assign_dispatch[0] == [2]
    assert alloc_irq.assign_hccl[0] == [3]
    assert alloc_irq.assign_main[0] == [4, 5, 6, 7]
    assert alloc_irq.assign_acl[0] == [8]
    assert alloc_irq.assign_rel[0] == [9]


if __name__ == "__main__":
    test_p0_1_ast_and_indexer_device_seq_lens()
    test_p0_2_gdn_builder_subclass_hook()
    test_p0_3_sfa_noop_graph_replay_fast_path()
    test_p0_4_cpu_binding_roles_and_isolation()
    print("ALL_GLM53_P0_TESTS_PASSED")
