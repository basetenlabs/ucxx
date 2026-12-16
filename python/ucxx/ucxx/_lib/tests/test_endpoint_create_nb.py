# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import ucxx._lib.libucxx as ucx_api
from ucxx.exceptions import UCXError


@pytest.fixture
def worker():
    ctx = ucx_api.UCXContext(feature_flags=(ucx_api.Feature.TAG,))
    # A delayed submission runs only on a progress thread.
    worker = ucx_api.UCXWorker(ctx, enable_delayed_submission=True)
    worker.start_progress_thread(polling_mode=True)
    yield worker
    worker.stop_progress_thread()


def _complete(request):
    while not request.completed:
        pass


def test_creates_on_the_progress_thread(worker):
    request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
        worker, worker.address, True
    )

    _complete(request)
    assert ucx_api.UCXEndpoint.from_create_request(worker, request).handle != 0


def test_local_device(worker):
    device = next(d["name"] for d in worker.query_devices() if d["name"] != "memory")
    request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
        worker, worker.address, True, local_device=device
    )

    _complete(request)
    assert ucx_api.UCXEndpoint.from_create_request(worker, request).transports


def test_path(worker):
    address = worker.address
    created = 0
    for device in worker.query_devices():
        for entry in worker.query_address_devices(address):
            request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
                worker,
                address,
                True,
                local_device_index=device["index"],
                remote_device_index=entry["index"],
            )
            _complete(request)
            try:
                ep = ucx_api.UCXEndpoint.from_create_request(worker, request)
            except UCXError:
                continue
            assert ep.transports
            created += 1

    assert created > 0


def test_an_unusable_path_fails_the_request(worker):
    address = worker.address
    unknown = max(e["index"] for e in worker.query_address_devices(address)) + 1
    request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
        worker,
        address,
        True,
        local_device_index=worker.query_devices()[0]["index"],
        remote_device_index=unknown,
    )

    _complete(request)
    with pytest.raises(UCXError):
        ucx_api.UCXEndpoint.from_create_request(worker, request)


def test_cancel_after_completion_keeps_the_endpoint(worker):
    request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
        worker, worker.address, True
    )
    _complete(request)

    request.cancel()

    assert ucx_api.UCXEndpoint.from_create_request(worker, request).handle != 0
