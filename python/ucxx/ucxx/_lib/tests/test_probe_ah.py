# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import errno
import os
import pathlib

import pytest

import ucxx._lib.libucxx as ucx_api

_SYS_IB = pathlib.Path("/sys/class/infiniband")
_ZERO_GID = bytes(16)


def _first_roce_v2_ipv4_gid():
    """(device, port, gid) of the first RoCE v2 IPv4-mapped GID, or None."""
    if not _SYS_IB.is_dir():
        return None
    for port_dir in sorted(_SYS_IB.glob("*/ports/*")):
        # A container sees every device in sysfs but only some of their uverbs nodes.
        uverbs = list(
            (port_dir.parent.parent / "device" / "infiniband_verbs").glob("uverbs*")
        )
        if (
            not uverbs
            or not (pathlib.Path("/dev/infiniband") / uverbs[0].name).exists()
        ):
            continue
        types_dir = port_dir / "gid_attrs" / "types"
        for gid_file in sorted(
            (port_dir / "gids").iterdir(), key=lambda p: int(p.name)
        ):
            try:
                gid = bytes.fromhex(gid_file.read_text().strip().replace(":", ""))
                gid_type = (types_dir / gid_file.name).read_text().strip()
            except OSError:
                continue
            if (
                gid != _ZERO_GID
                and gid_type == "RoCE v2"
                and gid[:12] == bytes(10) + b"\xff\xff"
            ):
                return port_dir.parent.parent.name, int(port_dir.name), gid
    return None


_ROCE = _first_roce_v2_ipv4_gid()


@pytest.mark.parametrize(
    "port,local_gid,remote_gid",
    [
        (0, _ZERO_GID, _ZERO_GID),
        (256, _ZERO_GID, _ZERO_GID),
        (1, b"\0" * 15, _ZERO_GID),
    ],
)
def test_invalid_arguments(port, local_gid, remote_gid):
    err, elapsed_ms = ucx_api.probe_ah("mlx5_0", port, local_gid, remote_gid)
    assert (err, elapsed_ms) == (errno.EINVAL, 0.0)


def test_unknown_device():
    err, _ = ucx_api.probe_ah("no_such_device", 1, _ZERO_GID, _ZERO_GID)
    assert err in (errno.ENODEV, errno.ENOSYS)


@pytest.mark.skipif(_ROCE is None, reason="no RoCE v2 IPv4 GID")
def test_self_loop_resolves():
    device, port, gid = _ROCE
    err, elapsed_ms = ucx_api.probe_ah(device, port, gid, gid)
    assert err == 0, os.strerror(err)
    assert elapsed_ms >= 0.0


@pytest.mark.skipif(_ROCE is None, reason="no RoCE v2 IPv4 GID")
def test_gid_not_in_table():
    device, port, _ = _ROCE
    err, _ = ucx_api.probe_ah(device, port, b"\xfe" * 16, b"\xfe" * 16)
    assert err == errno.ENOENT
