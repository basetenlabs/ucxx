# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause

import asyncio
import logging
import os
import threading
import weakref
from queue import Queue

import ucxx._lib.libucxx as ucx_api
from ucxx._lib.arr import Array
from ucxx.exceptions import UCXError, UCXMessageTruncatedError
from ucxx.types import Tag

from .continuous_ucx_progress import BlockingMode, PollingMode, ThreadMode
from .endpoint import Endpoint
from .exchange_peer_info import exchange_peer_info
from .listener import ActiveClients, Listener, _listener_handler
from .notifier_thread import _notifierThread
from .utils import get_event_loop, hash64bits

logger = logging.getLogger("ucx")


ProgressTasks = dict()


def clear_progress_tasks():
    global ProgressTasks
    ProgressTasks.clear()


class ApplicationContext:
    """
    The context of the Asyncio interface of UCX.
    """

    _progress_mode = None
    _enable_delayed_submission = None
    _enable_python_future = None

    def __init__(
        self,
        config_dict={},
        progress_mode=None,
        enable_delayed_submission=None,
        enable_python_future=None,
        connect_timeout=None,
    ):
        self.notifier_thread_q = None
        self.notifier_thread = None
        self._listener_active_clients = ActiveClients()
        self._abandoned_creations = set()
        self._next_listener_id = 0

        self.progress_mode = progress_mode
        self.enable_delayed_submission = enable_delayed_submission
        self.enable_python_future = enable_python_future

        if connect_timeout is None:
            self.connect_timeout = float(os.environ.get("UCXPY_CONNECT_TIMEOUT", 5))
        else:
            self.connect_timeout = connect_timeout

        # For now, a application context only has one worker
        self.context = ucx_api.UCXContext(config_dict)
        self.worker = ucx_api.UCXWorker(
            self.context,
            enable_delayed_submission=self.enable_delayed_submission,
            enable_python_future=self.enable_python_future,
        )

        self.start_notifier_thread()

        weakref.finalize(self, clear_progress_tasks)

        # Ensure progress even before Endpoints get created, for example to
        # receive messages directly on a worker after a remote endpoint
        # connected with `create_endpoint_from_worker_address`.
        self.continuous_ucx_progress()

    @property
    def progress_mode(self):
        return self._progress_mode

    @progress_mode.setter
    def progress_mode(self, progress_mode):
        if self._progress_mode is None:
            if progress_mode is None:
                if "UCXPY_PROGRESS_MODE" in os.environ:
                    progress_mode = os.environ["UCXPY_PROGRESS_MODE"]
                else:
                    progress_mode = "thread"

            valid_progress_modes = ["blocking", "polling", "thread", "thread-polling"]
            if not isinstance(progress_mode, str) or not any(
                progress_mode == m for m in valid_progress_modes
            ):
                raise ValueError(
                    f"Unknown progress mode '{progress_mode}', valid modes are: "
                    "'blocking', 'polling', 'thread' or 'thread-polling'"
                )

            self._progress_mode = progress_mode
        else:
            raise RuntimeError("Progress mode already set, modifying not allowed")

    @property
    def enable_delayed_submission(self):
        return self._enable_delayed_submission

    @enable_delayed_submission.setter
    def enable_delayed_submission(self, enable_delayed_submission):
        if self._enable_delayed_submission is None:
            if enable_delayed_submission is None:
                if "UCXPY_ENABLE_DELAYED_SUBMISSION" in os.environ:
                    explicit_enable_delayed_submission = (
                        False
                        if os.environ["UCXPY_ENABLE_DELAYED_SUBMISSION"] == "0"
                        else True
                    )
                else:
                    explicit_enable_delayed_submission = self.progress_mode.startswith(
                        "thread"
                    )
            else:
                explicit_enable_delayed_submission = enable_delayed_submission

            if (
                not self.progress_mode.startswith("thread")
                and explicit_enable_delayed_submission
            ):
                raise ValueError(
                    f"Delayed submission requested, but '{self.progress_mode}' does "
                    "not support it, 'thread' or 'thread-polling' progress mode "
                    "required."
                )

            self._enable_delayed_submission = explicit_enable_delayed_submission
        else:
            raise RuntimeError(
                "Enable delayed submission already set, modifying not allowed"
            )

    @property
    def enable_python_future(self):
        return self._enable_python_future

    @enable_python_future.setter
    def enable_python_future(self, enable_python_future):
        if self._enable_python_future is None:
            if enable_python_future is None:
                if "UCXPY_ENABLE_PYTHON_FUTURE" in os.environ:
                    explicit_enable_python_future = (
                        os.environ["UCXPY_ENABLE_PYTHON_FUTURE"] != "0"
                    )
                else:
                    explicit_enable_python_future = False
            else:
                explicit_enable_python_future = enable_python_future

            if (
                not self.progress_mode.startswith("thread")
                and explicit_enable_python_future
            ):
                logger.warning(
                    f"Notifier thread requested, but '{self.progress_mode}' does not "
                    "support it, using Python wait_yield()."
                )
                explicit_enable_python_future = False

            self._enable_python_future = explicit_enable_python_future
        else:
            raise RuntimeError(
                "Enable Python future already set, modifying not allowed"
            )

    @property
    def config(self):
        """UCX configuration options as a dict."""
        return self.context.config

    @property
    def ucp_context_info(self):
        """Low-level UCX info about this endpoint as a string."""
        return self.context.info

    @property
    def ucp_worker(self):
        """The underlying UCP worker handle (ucp_worker_h) as a Python integer."""
        return self.worker.handle

    @property
    def ucxx_worker(self):
        """The underlying UCXX worker pointer (ucxx::Worker*) as a Python integer."""
        return self.worker.ucxx_ptr

    @property
    def ucp_worker_info(self):
        """Return low-level UCX info about this endpoint as a string."""
        return self.worker.info

    @property
    def worker_address(self):
        return self.worker.address

    def exclude_device(self, device_name):
        """Retire a local NIC from future lane selection on this worker."""
        return self.worker.exclude_device(device_name)

    def query_devices(self):
        """Transport resources this worker can select lanes from.

        One dict per transport resource; ``name`` is what ``local_device`` takes.
        """
        return self.worker.query_devices()

    def query_address_devices(self, address):
        """Devices a peer's worker address advertises.

        One dict per address entry. ``index`` is what ``remote_device_index`` takes for
        this same address, and ``reachable_from_local`` is a bitmap over this
        worker's ``query_devices()`` indices.
        """
        return self.worker.query_address_devices(address)

    def query_endpoint_transports(self, ucp_endpoint):
        """``(transport, device)`` for each lane of an endpoint on this worker.

        Takes a raw ``ucp_ep_h``, so it reaches the endpoint a peer's wireup
        built, which ucxx never created and has no ``Endpoint`` object for.
        """
        return self.worker.query_endpoint_transports(ucp_endpoint)

    def close_endpoint_handle(self, ucp_endpoint):
        """Force-close a raw ``ucp_ep_h`` on this worker if it still has it.

        Return whether this call closed it.

        Either way, once this returns no put from that peer lands here through it.
        """
        return self.worker.close_endpoint_handle(ucp_endpoint)

    def worker_address_with_devices(self, device_names):
        """Worker address listing only ``device_names``.

        Used to withdraw a NIC from what peers may write to: they select the
        destination device from the address entries alone, so an address that
        still lists a dead NIC keeps drawing traffic to it.
        """
        return self.worker.address_with_devices(device_names)

    def register_am_receiver_callback(self, owner, identifier, cb_func):
        """Register a worker-scoped active message receiver callback.

        Fires for every incoming active message sent with a matching
        `receiver_callback_info=(owner, identifier)` (see
        `Endpoint.am_send`), and auto-re-arms. `cb_func(request, ep_handle)`
        executes on the UCXX progress thread and must not block — hand off
        to an event loop for real work; the message payload is available
        via `request.recv_buffer`.
        """
        self.worker.register_am_receiver_callback(owner, identifier, cb_func)

    def register_am_host_allocator(self, cb_func, with_endpoint=False):
        """Register an allocator for host-memory active message receives.

        Every eager host-memory active message received on the worker is
        delivered into a buffer obtained from `cb_func(size)` instead of an
        internal allocation. `cb_func` must return an object exposing at
        least `size` writable contiguous bytes via the buffer protocol, or
        `None` to fall back to an internal allocation for that message; the
        returned object is handed back as-is by `request.recv_buffer`.
        Executes on the UCXX progress thread and must not block. With
        `with_endpoint`, `cb_func(size, ep_handle)` is also given the raw
        `ucp_ep_h` the message arrives on.
        """
        self.worker.register_am_host_allocator(cb_func, with_endpoint=with_endpoint)

    def clear_progress_tasks(self) -> None:
        global ProgressTasks
        ProgressTasks.clear()

    def start_notifier_thread(self):
        if self.worker.enable_python_future and self.notifier_thread is None:
            logger.debug("UCXX_ENABLE_PYTHON available, enabling notifier thread")
            loop = get_event_loop()
            self.notifier_thread_q = Queue()
            self.notifier_thread = threading.Thread(
                target=_notifierThread,
                args=(loop, self.worker, self.notifier_thread_q),
                name="UCX-Py Async Notifier Thread",
            )
            self.notifier_thread.start()
        else:
            logger.debug(
                "UCXX not compiled with UCXX_ENABLE_PYTHON, disabling notifier thread"
            )

    def stop_notifier_thread(self):
        """
        Stop Python future notifier thread

        Stop the notifier thread if context is running with Python future
        notification enabled via `UCXPY_ENABLE_PYTHON_FUTURE=1` or
        `ucxx.init(..., enable_python_future=True)`.

        .. warning:: When the notifier thread is enabled it may be necessary to
                     explicitly call this method before shutting down the process or
                     or application, otherwise it may block indefinitely waiting for
                     the thread to terminate. Executing `ucxx.reset()` will also run
                     this method, so it's not necessary to have both.
        """
        if self.notifier_thread_q and self.notifier_thread:
            self.notifier_thread_q.put("shutdown")
            while True:
                # Having a timeout is required. During the notifier thread shutdown
                # it may require the GIL, which will cause a deadlock with the `join()`
                # call otherwise.
                self.notifier_thread.join(timeout=0.01)
                if not self.notifier_thread.is_alive():
                    self.notifier_thread = None
                    break
            logger.debug("Notifier thread stopped")
        else:
            logger.debug("Notifier thread not running")

    def create_listener(
        self,
        callback_func,
        port=0,
        endpoint_error_handling=True,
        connect_timeout=5.0,
    ):
        """Create and start a listener to accept incoming connections

        callback_func is the function or coroutine that takes one
        argument -- the Endpoint connected to the client.

        Notice, the listening is closed when the returned Listener
        goes out of scope thus remember to keep a reference to the object.

        Parameters
        ----------
        callback_func: function or coroutine
            A callback function that gets invoked when an incoming
            connection is accepted
        port: int, optional
            An unused port number for listening, or `0` to let UCX assign
            an unused port.
        endpoint_error_handling: boolean, optional
            If `True` (default) enable endpoint error handling raising
            exceptions when an error occurs, may incur in performance penalties
            but prevents a process from terminating unexpectedly that may
            happen when disabled. If `False` endpoint endpoint error handling
            is disabled.
        connect_timeout: float
            Timeout in seconds for exchanging peer info. In some cases, exchanging
            peer information may hang indefinitely, a timeout prevents that. If the
            chosen value is too high it may cause the operation to be stuck for too
            long rather than quickly raising a `TimeoutError` that may be recovered
            from by the application, but under high-load a higher timeout may
            be helpful to prevent exchanging peer info from failing too fast.

        Returns
        -------
        Listener
            The new listener. When this object is deleted, the listening stops
        """
        self.continuous_ucx_progress()
        if port is None:
            port = 0

        loop = get_event_loop()

        logger.info("create_listener() - Start listening on port %d" % port)
        listener_id = self._next_listener_id
        self._next_listener_id += 1
        ret = Listener(
            ucx_api.UCXListener.create(
                worker=self.worker,
                port=port,
                cb_func=_listener_handler,
                cb_args=(
                    loop,
                    callback_func,
                    self,
                    endpoint_error_handling,
                    connect_timeout,
                    listener_id,
                    self._listener_active_clients,
                ),
                deliver_endpoint=True,
            ),
            listener_id,
            self._listener_active_clients,
        )
        return ret

    async def create_endpoint(
        self,
        ip_address,
        port,
        endpoint_error_handling=True,
        connect_timeout=5.0,
    ):
        """Create a new endpoint to a server

        Parameters
        ----------
        ip_address: str
            IP address of the server the endpoint should connect to
        port: int
            IP address of the server the endpoint should connect to
        endpoint_error_handling: boolean, optional
            If `True` (default) enable endpoint error handling raising
            exceptions when an error occurs, may incur in performance penalties
            but prevents a process from terminating unexpectedly that may
            happen when disabled. If `False` endpoint endpoint error handling
            is disabled.
        connect_timeout: float
            Timeout in seconds for exchanging peer info. In some cases, exchanging
            peer information may hang indefinitely, a timeout prevents that. If the
            chosen value is too high it may cause the operation to be stuck for too
            long rather than quickly raising a `TimeoutError` that may be recovered
            from by the application, but under high-load a higher timeout may
            be helpful to prevent exchanging peer info from failing too fast.

        Returns
        -------
        Endpoint
            The new endpoint
        """
        self.continuous_ucx_progress()

        ucx_ep = ucx_api.UCXEndpoint.create(
            self.worker, ip_address, port, endpoint_error_handling
        )
        if not self.progress_mode.startswith("thread"):
            self.worker.progress()

        # We create the Endpoint in three steps:
        #  1) Generate unique IDs to use as tags
        #  2) Exchange endpoint info such as tags
        #  3) Use the info to create an endpoint
        seed = os.urandom(16)
        msg_tag = hash64bits("msg_tag", seed, ucx_ep.handle)
        try:
            peer_info = await exchange_peer_info(
                endpoint=ucx_ep,
                msg_tag=msg_tag,
                listener=False,
                connect_timeout=connect_timeout,
            )
        except UCXMessageTruncatedError as e:
            # A truncated message occurs if the remote endpoint closed before
            # exchanging peer info, in that case we should raise the endpoint
            # error, if available.
            ucx_ep.raise_on_error()
            # If no endpoint error is available, re-raise exception.
            raise e

        tags = {
            "msg_send": peer_info["msg_tag"],
            "msg_recv": msg_tag,
        }
        ep = Endpoint(endpoint=ucx_ep, ctx=self, tags=tags)

        logger.debug(
            "create_endpoint() client: %s, error handling: %s, msg-tag-send: %s, "
            "msg-tag-recv: %s"
            % (
                hex(ep._ep.handle),
                endpoint_error_handling,
                hex(ep._tags["msg_send"]),
                hex(ep._tags["msg_recv"]),
            )
        )

        return ep

    async def create_endpoint_from_worker_address(
        self,
        address,
        endpoint_error_handling=True,
    ):
        """Create a new endpoint to a server

        Parameters
        ----------
        address: UCXAddress
        endpoint_error_handling: boolean, optional
            If `True` (default) enable endpoint error handling raising
            exceptions when an error occurs, may incur in performance penalties
            but prevents a process from terminating unexpectedly that may
            happen when disabled. If `False` endpoint endpoint error handling
            is disabled.

        Returns
        -------
        Endpoint
            The new endpoint
        """
        ep = await self._create_endpoint_from_worker_address(
            address, endpoint_error_handling
        )

        logger.debug(
            "create_endpoint() client: %s, error handling: %s"
            % (hex(ep._ep.handle), endpoint_error_handling)
        )

        return ep

    async def create_endpoint_from_worker_address_with_device(
        self,
        address,
        *,
        endpoint_error_handling=True,
        local_device=None,
    ):
        """Create an endpoint pinned to one local device, this end only.

        Keyword-only past `address`: the device used to be the second positional
        parameter in callers' minds, which silently bound it to
        `endpoint_error_handling` and left the endpoint unpinned.

        Parameters
        ----------
        address: UCXAddress
        endpoint_error_handling: boolean, optional
            As in `create_endpoint_from_worker_address`.
        local_device: str, optional
            Name of the local device to restrict this endpoint's lanes to, e.g.
            "mlx5_bond_0:1". Unlike UCX_NET_DEVICES, which is fixed at context
            creation and applies to every endpoint on the worker, this affects
            only this endpoint. Intended for application-level NIC failover: a
            pinned endpoint makes a transport failure attributable to one
            device, so a replacement can be built on another. An unknown device
            name fails endpoint creation rather than silently falling back.

        Returns
        -------
        Endpoint
            The new endpoint
        """
        ep = await self._create_endpoint_from_worker_address(
            address, endpoint_error_handling, local_device=local_device
        )

        logger.debug(
            "create_endpoint_with_device() client: %s, error handling: %s, "
            "local device: %s"
            % (hex(ep._ep.handle), endpoint_error_handling, local_device)
        )

        return ep

    async def create_endpoint_from_worker_address_on_path(
        self,
        address,
        local_device_index,
        remote_device_index,
        *,
        endpoint_error_handling=True,
    ):
        """Create an endpoint on one path: both ends, neither optional.

        Every lane of the endpoint is selected on that pair of devices, and
        creation fails where the pair affords none rather than selecting
        elsewhere.

        Parameters
        ----------
        address: UCXAddress
        local_device_index: int
            `index` of a local device, from `get_worker_devices()`.
        remote_device_index: int
            `index` of a peer device, from `query_address_devices(address)` over
            this same address, and valid for that address alone.
        endpoint_error_handling: boolean, optional
            As in `create_endpoint_from_worker_address`.

        Returns
        -------
        Endpoint
            The new endpoint
        """
        ep = await self._create_endpoint_from_worker_address(
            address,
            endpoint_error_handling,
            local_device_index=local_device_index,
            remote_device_index=remote_device_index,
        )

        logger.debug(
            "create_endpoint_on_path() client: %s, error handling: %s, "
            "path: local device[%s] -> remote device[%s]"
            % (
                hex(ep._ep.handle),
                endpoint_error_handling,
                local_device_index,
                remote_device_index,
            )
        )

        return ep

    async def _create_endpoint_from_worker_address(
        self, address, endpoint_error_handling, **devices
    ):
        """Create an endpoint without holding the event loop.

        `ucp_ep_create` runs on the worker's progress thread when delayed
        submission is enabled; otherwise inline here, as every other request
        does. Cancelling the await before the progress thread starts the
        creation means it never runs.
        """
        self.continuous_ucx_progress()

        request = ucx_api.UCXEndpoint.create_from_worker_address_nb(
            self.worker, address, endpoint_error_handling, **devices
        )
        # Shielded: cancelling this await must not cancel the request's future,
        # which `_close_abandoned_endpoint` still needs to learn the outcome.
        completion = asyncio.ensure_future(request.wait())
        try:
            await asyncio.shield(completion)
        except asyncio.CancelledError:
            request.cancel()
            task = asyncio.ensure_future(
                self._close_abandoned_endpoint(request, completion)
            )
            self._abandoned_creations.add(task)
            task.add_done_callback(self._abandoned_creations.discard)
            raise

        ucx_ep = ucx_api.UCXEndpoint.from_create_request(self.worker, request)
        return Endpoint(endpoint=ucx_ep, ctx=self, tags=None)

    async def _close_abandoned_endpoint(self, request, completion):
        """Close the endpoint a creation made after its awaiter was cancelled.

        The close runs on an executor thread: off the progress thread, which
        cannot progress its own close, and off the event loop, because a
        blocking close waits until the progress thread has run every creation
        queued ahead of it.
        """
        try:
            await completion
            ucx_ep = ucx_api.UCXEndpoint.from_create_request(self.worker, request)
        except UCXError:
            return
        endpoint = Endpoint(endpoint=ucx_ep, ctx=self, tags=None)
        await asyncio.get_running_loop().run_in_executor(None, endpoint.abort)

    def continuous_ucx_progress(self, event_loop=None):
        """Guarantees continuous UCX progress

        Use this function to associate UCX progress with an event loop.
        Notice, multiple event loops can be associate with UCX progress.

        This function is automatically called when calling
        `create_listener()` or `create_endpoint()`.

        Parameters
        ----------
        event_loop: asyncio.event_loop, optional
            The event loop to evoke UCX progress. If None,
            `asyncio.get_event_loop()` (`asyncio.new_event_loop()` in
            Python 3.10+) is used.
        """
        loop = event_loop if event_loop is not None else get_event_loop()
        global ProgressTasks
        if loop in ProgressTasks:
            return  # Progress has already been guaranteed for the current event loop

        logger.info(f"Starting progress in '{self.progress_mode}' mode")

        if self.progress_mode == "thread":
            task = ThreadMode(self.worker, loop, polling_mode=False)
        elif self.progress_mode == "thread-polling":
            task = ThreadMode(self.worker, loop, polling_mode=True)
        elif self.progress_mode == "polling":
            task = PollingMode(self.worker, loop)
        elif self.progress_mode == "blocking":
            task = BlockingMode(self.worker, loop)

        ProgressTasks[loop] = task

    def tag_probe(self, tag, remove=False):
        """Probe for tag messages directly on worker without a local Endpoint.

        This method checks if a message with the specified tag is available
        without actually receiving it. This is useful for non-blocking
        message checking.

        Parameters
        ----------
        tag: hashable
            Set a tag that must match the received message.
        remove: bool
            If true, remove the message from the queue and return a
            message handle for efficient reception. If false, leave
            the message in the queue.

        Returns
        -------
        TagProbeResult
            A result object containing:
            - matched: bool indicating if a message was found
            - sender_tag: int sender tag (when matched=True)
            - length: int message length in bytes (when matched=True)
            - handle: int message handle for efficient reception (when matched=True and
                      remove=True)
        """
        if not isinstance(tag, Tag):
            tag = Tag(tag)

        return self.worker.tag_probe(tag, remove=remove)

    # @ucx_api.nvtx_annotate("UCXPY_WORKER_RECV", color="red", domain="ucxpy")
    async def recv(self, buffer, tag):
        """Receive directly on worker without a local Endpoint into `buffer`.

        Parameters
        ----------
        buffer: exposing the buffer protocol or array/cuda interface
            The buffer to receive into. Raise ValueError if buffer
            is smaller than nbytes or read-only.
        tag: hashable, optional
            Set a tag that must match the received message.
        """
        if not isinstance(buffer, Array):
            buffer = Array(buffer)
        if not isinstance(tag, Tag):
            tag = Tag(tag)
        nbytes = buffer.nbytes
        log = "[Worker Recv] worker: %s, tag: %s, nbytes: %d, type: %s" % (
            hex(self.worker.handle),
            hex(tag.value),
            nbytes,
            type(buffer.obj),
        )
        logger.debug(log)

        req = self.worker.tag_recv(buffer, tag)
        return await req.wait()

    async def recv_with_handle(self, buffer, probe_result):
        """Receive tag message using message handle obtained from tag_probe.

        This is more efficient than regular recv as it doesn't need to go through
        the message matching queue again.

        Parameters
        ----------
        buffer: exposing the buffer protocol or array/cuda interface
            The buffer to receive into. Raise ValueError if buffer
            is smaller than nbytes or read-only.
        probe_result: TagProbeResult
            The probe result obtained from tag_probe with remove=True.

        Returns
        -------
        The received data
        """
        if not isinstance(buffer, Array):
            buffer = Array(buffer)

        nbytes = buffer.nbytes
        log = "[Worker Recv With Handle] worker: %s, nbytes: %d, type: %s" % (
            hex(self.worker.handle),
            nbytes,
            type(buffer.obj),
        )
        logger.debug(log)

        req = self.worker.tag_recv_with_handle(buffer, probe_result)
        return await req.wait()
