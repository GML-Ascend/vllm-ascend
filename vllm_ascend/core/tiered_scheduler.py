# SPDX-License-Identifier: Apache-2.0
"""Bound admission of new requests without deferring in-flight prefill chunks."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.distributed.expert_transfer.pressure import Admission


class AdmissionMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.admission = Admission(self.vllm_config.instance_id)

    def schedule(self, throttle_prefills: bool = False):
        limit = self.max_num_active_reqs
        try:
            if self.admission.defer(self.kv_cache_manager.usage, len(self.running), len(self.waiting)):
                self.max_num_active_reqs = min(limit, len(self.running))
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = limit


class TieredScheduler(AdmissionMixin, Scheduler):
    pass


class TieredAsyncScheduler(AdmissionMixin, AsyncScheduler):
    pass
