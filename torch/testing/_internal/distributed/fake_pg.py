# mypy: allow-untyped-defs

import torch
import torch.distributed as dist

# The fake backend lives in torch.distributed._backends.fake and is registered
# through the "torch.distributed.backends" entry point. Importing this module
# still registers it, as it did before the move.
from torch.distributed._backends.fake import (
    _create_fake_pg,
    _register_fake_backend,
    FakeProcessGroup,
    FakeStore,
)


__all__ = ["FakeProcessGroup", "FakeStore"]

_register_fake_backend()

# Out-of-tree test runs overlay only torch/testing/_internal onto a released
# torch. Its _register_fake_backend() registers cpu, cuda, hpu and xpu only.
# Add the PrivateUse1 device, and keep the devices that the installed torch
# registers.
_fake_pg_devices = dist.Backend.backend_capability[dist.Backend.FAKE]
_pu1_backend = torch._C._get_privateuse1_backend_name()
if _pu1_backend != "privateuseone" and _pu1_backend not in _fake_pg_devices:
    dist.Backend.register_backend(
        dist.Backend.FAKE,
        _create_fake_pg,
        extended_api=True,
        devices=[*_fake_pg_devices, _pu1_backend],
    )
