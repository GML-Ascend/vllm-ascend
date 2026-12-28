# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.glm5next.ops.kda import recurrent_kda


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [1, 2, 3])
@torch.inference_mode()
def test_mtp3_short_middle_row_matches_full_verification(state_dtype, accepted, length):
    """A shorter query must preserve its causal prefix and every following request."""
    generator = torch.Generator().manual_seed(711)
    heads, dim = 16, 128

    def random_input(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, generator=generator).to("npu")

    def indices(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    projections = [random_input(1, 12, heads, dim) for _ in range(4)]
    projections.append(random_input(1, 12, heads))
    a_log = random_input(heads, dtype=torch.float32)
    bias = random_input(heads * dim, dtype=torch.float32)
    slots = indices([[2, 4, 6, 8], [1, 3, 5, 7], [9, 10, 12, 11]])
    previous = indices([3, accepted, 4])
    # Leave a gap between state pages to expose incorrect contiguous copies.
    initial = random_input(13, heads + 1, dim, dim, dtype=state_dtype)
    reference = initial.clone()
    actual = initial.clone()
    full = recurrent_kda(*projections, reference[:, :heads], indices([0, 4, 8, 12]), slots, a_log, bias, -5.0, previous)
    keep = torch.tensor([*range(4 + length), *range(8, 12)], device="npu")
    output = recurrent_kda(
        *(t.index_select(1, keep) for t in projections),
        actual[:, :heads],
        indices([0, 4, 4 + length, 8 + length]),
        slots,
        a_log,
        bias,
        -5.0,
        previous,
        short_rows=torch.tensor([1], device="npu"),
    )
    # The reference wrote all four slots. Short verification must leave its
    # unscheduled slots, all page gaps and the null block untouched.
    for slot in [1, 3, 5, 7][length:]:
        reference[slot].copy_(initial[slot])
    assert previous.tolist() == [3, accepted, 4]
    torch.testing.assert_close(output.cpu(), full.index_select(1, keep).cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)
