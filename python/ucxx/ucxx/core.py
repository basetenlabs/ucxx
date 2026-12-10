# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import gc
import logging
import os
import re
import weakref

from ._lib import libucxx as ucx_api
from ._lib.libucxx import UCXError
from ._lib_async import ApplicationContext

logger = logging.getLogger("ucx")

# The module should only instantiate one instance of the application context
# However, the init of CUDA must happen after all process forks thus we delay
# the instantiation of the application context to the first use of the API.
_ctx = None


def _get_ctx():
    global _ctx
    if _ctx is None:
        _ctx = ApplicationContext()
    return _ctx


# The following functions initialize and use a single ApplicationContext instance


def init(
    options={},
    env_takes_precedence=False,
    progress_mode=None,
    enable_delayed_submission=None,
    enable_python_future=None,
    connect_timeout=None,
):
    """Initiate UCX.

    Usually this is done automatically at the first API call
    but this function makes it possible to set UCX options programmable.
    Alternatively, UCX options can be specified through environment variables.

    Parameters
    ----------
    options: dict, optional
        UCX options send to the underlying UCX library
    env_takes_precedence: bool, optional
        Whether environment variables takes precedence over the `options`
        specified here.
    progress_mode: string, optional
        If None, thread UCX progress mode is used unless the environment variable
        `UCXPY_PROGRESS_MODE` is defined. Otherwise the options are 'blocking',
        'polling', 'thread'.
    enable_delayed_submission: boolean, optional
        If None, delayed submission is disabled unless
        `UCXPY_ENABLE_DELAYED_SUBMISSION` is defined with a value other than `0`.
    enable_python_future: boolean, optional
        If None, request notification via Python futures is disabled unless
        `UCXPY_ENABLE_PYTHON_FUTURE` is defined with a value other than `0`.
    connect_timeout: float, optional
        The timeout in seconds for exchanging endpoint information upon endpoint
        establishment. If None, use the value from `UCXPY_CONNECT_TIMEOUT` if defined,
        otherwise fallback to the default of 5 seconds.

    """
    global _ctx
    if _ctx is not None:
        raise RuntimeError(
            "UCX is already initiated. Call reset() and init() "
            "in order to re-initate UCX with new options."
        )
    options = options.copy()
    for k, v in options.items():
        env_k = f"UCX_{k}"
        env_v = os.environ.get(env_k)
        if env_v is not None:
            if env_takes_precedence:
                options[k] = env_v
                logger.debug(
                    f"Ignoring option {k}={v}; using environment {env_k}={env_v}"
                )
            else:
                logger.debug(
                    f"Ignoring environment {env_k}={env_v}; using option {k}={v}"
                )

    _ctx = ApplicationContext(
        options,
        progress_mode=progress_mode,
        enable_delayed_submission=enable_delayed_submission,
        enable_python_future=enable_python_future,
        connect_timeout=connect_timeout,
    )


def reset():
    """Resets the UCX library by shutting down all of UCX.

    The library is initiated at next API call.
    """
    stop_notifier_thread()
    global _ctx
    if _ctx is not None:
        weakref_ctx = weakref.ref(_ctx)
        _ctx = None
        gc.collect()
        if weakref_ctx() is not None:
            msg = (
                "Trying to reset UCX but not all Endpoints and/or Listeners "
                "are closed(). The following objects are still referencing "
                "ApplicationContext: "
            )
            for o in gc.get_referrers(weakref_ctx()):
                msg += "\n  %s" % str(o)
            raise UCXError(msg)


def stop_notifier_thread():
    global _ctx
    if _ctx:
        _ctx.stop_notifier_thread()
    else:
        logger.debug("UCX is not initialized.")


def get_ucx_version():
    """Return the version of the underlying UCX installation

    Notice, this function doesn't initialize UCX.

    Returns
    -------
    tuple
        The version as a tuple e.g. (1, 7, 0)
    """
    return ucx_api.get_ucx_version()


def probe_ah(device, port, local_gid, remote_gid):
    """Build and destroy one RoCE address handle, without touching UCX.

    Sources from the GID-table entry of ``device``:``port`` whose raw bytes are
    ``local_gid`` and aims at ``remote_gid``. The kernel resolves the peer in the
    netns of that entry's netdev, so success is the pair's reachability as the
    fabric routes it. Releases the GIL; a peer that does not answer blocks the
    calling thread for the kernel's resolution timeout, about one second.

    Parameters
    ----------
    device: str
        RDMA device name, e.g. ``"mlx5_0"``.
    port: int
        Port number on that device.
    local_gid: bytes
        16 raw bytes of the source GID.
    remote_gid: bytes
        16 raw bytes of the peer's GID.

    Returns
    -------
    tuple
        ``(errno, elapsed_ms)``. ``errno`` 0: the handle was built.
        ``ETIMEDOUT``: the peer did not answer. ``ENOSYS``: libibverbs is not
        loadable. ``ENOENT``: ``local_gid`` is not in the port's GID table.
        Anything else is a failure on this side.
    """
    return ucx_api.probe_ah(device, port, local_gid, remote_gid)


def progress():
    """Try to progress the communication layer

    Warning, it is illegal to call this from a call-back function such as
    the call-back function given to create_listener.
    """
    return _get_ctx().worker.progress()


def get_config():
    """Returns all UCX configuration options as a dict.

    If UCX is uninitialized, the options returned are the
    options used if UCX were to be initialized now.
    Notice, this function doesn't initialize UCX.

    Returns
    -------
    dict
        The current UCX configuration options
    """

    if _ctx is None:
        return ucx_api.get_current_options()
    else:
        return _get_ctx().config


def create_listener(
    callback_func,
    port=None,
    endpoint_error_handling=True,
    connect_timeout=5.0,
):
    return _get_ctx().create_listener(
        callback_func,
        port,
        endpoint_error_handling=endpoint_error_handling,
        connect_timeout=connect_timeout,
    )


async def create_endpoint(
    ip_address, port, endpoint_error_handling=True, connect_timeout=5.0
):
    return await _get_ctx().create_endpoint(
        ip_address,
        port,
        endpoint_error_handling=endpoint_error_handling,
        connect_timeout=connect_timeout,
    )


async def create_endpoint_from_worker_address(
    address,
    endpoint_error_handling=True,
):
    return await _get_ctx().create_endpoint_from_worker_address(
        address,
        endpoint_error_handling=endpoint_error_handling,
    )


async def create_endpoint_from_worker_address_with_device(
    address,
    *,
    endpoint_error_handling=True,
    local_device=None,
):
    """Create an endpoint pinned to one local device, this end only.

    `local_device` is a name from `get_worker_devices()`. The peer's device is
    left to lane selection; name both ends with
    `create_endpoint_from_worker_address_on_path` instead.

    Keyword-only past `address` on purpose: a caller passing the device as the
    second positional argument bound it to `endpoint_error_handling`, which is
    truthy, so the endpoint was created unpinned and no error was raised.
    """
    return await _get_ctx().create_endpoint_from_worker_address_with_device(
        address,
        endpoint_error_handling=endpoint_error_handling,
        local_device=local_device,
    )


async def create_endpoint_from_worker_address_on_path(
    address,
    local_device_index,
    remote_device_index,
    *,
    endpoint_error_handling=True,
):
    """Create an endpoint on one path: both ends, neither optional.

    `local_device_index` is an `index` from `get_worker_devices()`;
    `remote_device_index` one from `get_address_devices(address)` over this same
    address, valid for that address alone. Every lane is selected on that pair,
    and creation fails where the pair affords none.
    """
    return await _get_ctx().create_endpoint_from_worker_address_on_path(
        address,
        local_device_index,
        remote_device_index,
        endpoint_error_handling=endpoint_error_handling,
    )


def get_ucp_context_info():
    """Gets information on the current UCX context, obtained from
    `ucp_context_print_info`.
    """
    return _get_ctx().ucp_context_info


def get_ucp_worker_info():
    """Gets information on the current UCX worker, obtained from
    `ucp_worker_print_info`.
    """
    return _get_ctx().ucp_worker_info


def get_active_transports():
    """Returns a list of all transports that are available and are currently
    active in UCX, meaning UCX **may** use them depending on the type of
    transfers and how it is configured but is not required to do so.
    """
    info = get_ucp_context_info()
    resources = re.findall("^#.*resource.*md.*dev.*flags.*$", info, re.MULTILINE)
    return set([r.split()[-1].split("/")[0] for r in resources])


def continuous_ucx_progress(event_loop=None):
    _get_ctx().continuous_ucx_progress(event_loop=event_loop)


def get_ucp_worker():
    return _get_ctx().ucp_worker


def get_ucxx_worker():
    return _get_ctx().ucxx_worker


def get_worker_address():
    return _get_ctx().worker_address


def get_worker_address_with_devices(device_names):
    return _get_ctx().worker_address_with_devices(device_names)


def exclude_device(device_name):
    return _get_ctx().exclude_device(device_name)


def get_worker_devices():
    """Transport resources this process's worker can select lanes from.

    One dict per transport resource, so a device carrying several transports
    appears once per transport with the same ``index``. ``name`` is the spelling
    `create_endpoint_from_worker_address_with_device`'s `local_device` takes.
    """
    return _get_ctx().query_devices()


def get_address_devices(address):
    """Devices a peer's worker address advertises, in advertised order.

    ``index`` is what `remote_device_index` takes for this same address and means
    nothing for any other; ``reachable_from_local`` is a bitmap over this
    worker's `get_worker_devices()` indices.
    """
    return _get_ctx().query_address_devices(address)


def get_endpoint_transports(ucp_endpoint):
    """``(transport, device)`` for each lane of an endpoint on this worker.

    Takes a raw ``ucp_ep_h`` as a Python integer, which is the only form the
    endpoint a peer's wireup built is held in: ucxx never created it, so it has
    no `Endpoint` object. That endpoint carries the peer's replies and anything
    it pulls, so this is how the port a request was answered on is observed.
    """
    return _get_ctx().query_endpoint_transports(ucp_endpoint)


def close_endpoint_handle(ucp_endpoint):
    """Force-close a raw ``ucp_ep_h`` if this worker still has it.

    Return whether this call closed it.

    For the endpoint a peer's wireup built, whose lanes the peer's RMA lands
    through. UCX destroys that endpoint on its own once the peer fails, so a
    handle the worker no longer has is reported, never dereferenced; either way,
    once this returns no put from the peer reaches this worker's memory on it.
    Never pass the handle of an endpoint ucxx created.
    """
    return _get_ctx().close_endpoint_handle(ucp_endpoint)


def register_am_receiver_callback(owner, identifier, cb_func):
    return _get_ctx().register_am_receiver_callback(owner, identifier, cb_func)


def register_am_host_allocator(cb_func, with_endpoint=False):
    return _get_ctx().register_am_host_allocator(cb_func, with_endpoint=with_endpoint)


def get_ucx_address_from_buffer(buffer):
    return ucx_api.UCXAddress.create_from_buffer(buffer)


async def recv(buffer, tag):
    return await _get_ctx().recv(buffer, tag=tag)


# Setting the __doc__
register_am_receiver_callback.__doc__ = (
    ApplicationContext.register_am_receiver_callback.__doc__
)
register_am_host_allocator.__doc__ = (
    ApplicationContext.register_am_host_allocator.__doc__
)
create_listener.__doc__ = ApplicationContext.create_listener.__doc__
create_endpoint.__doc__ = ApplicationContext.create_endpoint.__doc__
continuous_ucx_progress.__doc__ = ApplicationContext.continuous_ucx_progress.__doc__
get_ucp_worker.__doc__ = ApplicationContext.ucp_worker.__doc__
stop_notifier_thread.__doc__ = ApplicationContext.stop_notifier_thread.__doc__

__all__ = [
    "init",
    "reset",
    "stop_notifier_thread",
    "get_ucx_version",
    "probe_ah",
    "progress",
    "get_config",
    "create_listener",
    "create_endpoint",
    "create_endpoint_from_worker_address",
    "create_endpoint_from_worker_address_with_device",
    "create_endpoint_from_worker_address_on_path",
    "get_ucp_context_info",
    "get_ucp_worker_info",
    "get_active_transports",
    "continuous_ucx_progress",
    "get_ucp_worker",
    "get_ucxx_worker",
    "get_worker_address",
    "get_worker_address_with_devices",
    "get_worker_devices",
    "get_address_devices",
    "get_endpoint_transports",
    "close_endpoint_handle",
    "exclude_device",
    "get_ucx_address_from_buffer",
    "recv",
    "register_am_receiver_callback",
    "register_am_host_allocator",
]
