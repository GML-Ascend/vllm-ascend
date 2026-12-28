# SPDX-License-Identifier: Apache-2.0
"""Loss-tolerant rank-zero feedback for a colocated Linux scheduler."""

import socket
import time
from contextlib import suppress


def endpoint(instance_id):
    return f"\0vllm-tiered-{instance_id}"


class MissReporter:
    def __init__(self, instance_id):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.address = endpoint(instance_id)
        self.last = (0, 0)

    def report(self, bindings):
        total = misses = 0
        for binding in bindings:
            total += binding.policy.demand
            misses += binding.policy.misses
        delta = total - self.last[0]
        if delta:
            rate = (misses - self.last[1]) / delta
            self.last = total, misses
            # Drop feedback instead of blocking model execution on admission.
            with suppress(BlockingIOError, ConnectionRefusedError, FileNotFoundError):
                self.sock.sendto(bytes([round(255 * rate)]), self.address)


class Admission:
    def __init__(self, instance_id):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sock.bind(endpoint(instance_id))
        self.last_update = self.rate = self.held = 0

    def defer(self, kv_usage, running, waiting):
        now = time.monotonic()
        for _ in range(16):
            try:
                msg = self.sock.recv(1)
            except BlockingIOError:
                break
            if msg:
                self.last_update, self.rate = now, msg[0] / 255
        pressure = kv_usage >= 0.9 or (now - self.last_update < 1 and self.rate >= 0.25)
        # Allow one normal scheduling pass every eight steps, even during sustained churn.
        if running and waiting and pressure and self.held < 7:
            self.held += 1
            return True
        self.held = 0
        return False
