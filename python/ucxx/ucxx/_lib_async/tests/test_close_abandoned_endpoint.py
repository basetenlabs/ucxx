# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import asyncio
import threading
import time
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
        await ctx._close_abandoned_endpoint(
            request, asyncio.ensure_future(request.wait())
        )

    assert len(abort_threads) == 1
    assert abort_threads[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_python_future", [True, False])
async def test_cancel_after_native_completion_still_aborts_off_the_event_loop(
    enable_python_future,
):
    """The awaiter is cancelled after `ucp_ep_create` finished but before its
    completion reached the event loop: the endpoint must still be aborted on an
    executor thread, not left to a blocking close on the loop. With Python
    futures, cancelling the awaiter must not cancel the request's future."""
    ucxx.init(enable_python_future=enable_python_future)
    ctx = _get_ctx()
    ctx.continuous_ucx_progress()
    abort_threads = []
    real_abort = Endpoint.abort

    def recording_abort(self, *args, **kwargs):
        abort_threads.append(threading.get_ident())
        real_abort(self, *args, **kwargs)

    with patch.object(Endpoint, "abort", recording_abort):
        creation = asyncio.ensure_future(
            ctx._create_endpoint_from_worker_address(ucxx.get_worker_address(), True)
        )
        await asyncio.sleep(0)
        # Hold the loop while the progress thread creates the endpoint, so its
        # completion is queued behind the cancel below.
        time.sleep(1)
        creation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creation
        await asyncio.gather(*list(ctx._abandoned_creations))

    assert len(abort_threads) == 1
    assert abort_threads[0] != threading.get_ident()
