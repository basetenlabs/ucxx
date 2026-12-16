# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import threading
from unittest.mock import patch

import pytest

import ucxx
from ucxx._lib import libucxx as ucx_api
from ucxx._lib_async.endpoint import Endpoint
from ucxx.core import _get_ctx


@pytest.mark.asyncio
async def test_close_abandoned_endpoint_aborts_off_the_event_loop():
    ctx = _get_ctx()
    ctx.continuous_ucx_progress()
    request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
        ctx.worker, ucxx.get_worker_address(), True
    )
    abort_threads = []
    real_abort = Endpoint.abort

    def recording_abort(self, *args, **kwargs):
        abort_threads.append(threading.get_ident())
        real_abort(self, *args, **kwargs)

    with patch.object(Endpoint, "abort", recording_abort):
        await ctx._close_abandoned_endpoint(request)

    assert len(abort_threads) == 1
    assert abort_threads[0] != threading.get_ident()
