# mypy: allow-untyped-defs

import torch
import torch.distributed as dist

# The fake backend lives in torch.distributed._backends.fake and is registered
# through the "torch.distributed.backends" entry point. Importing this module
# still registers it, as it did before the move.
from torch.distributed._backends.fake import (
    _create_fake_pg,
    FakeProcessGroup,
    FakeStore,
)


__all__ = ["FakeProcessGroup", "FakeStore"]

# Register here, with the PrivateUse1 device, rather than through
# _register_fake_backend(). Out-of-tree test runs overlay only
# torch/testing/_internal onto a released torch, whose _backends/fake.py
# registers cpu, cuda, hpu and xpu only, so the fork's PrivateUse1 device in
# that file never takes effect there.
_fake_pg_devices = ["cpu", "cuda", "hpu", "xpu"]
_pu1_backend = torch._C._get_privateuse1_backend_name()
if _pu1_backend != "privateuseone":
    _fake_pg_devices.append(_pu1_backend)

dist.Backend.register_backend(
    dist.Backend.FAKE,
    _create_fake_pg,
    extended_api=True,
    devices=_fake_pg_devices,
)
