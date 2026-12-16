# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause


import asyncio
import enum
import functools
from pickle import PickleBuffer
import logging
import weakref
from typing import Optional

from cpython.buffer cimport PyBuffer_FillInfo
from cpython.ref cimport PyObject
from cython.operator cimport dereference as deref
from libc.stdint cimport uint8_t, uintptr_t
from libc.stdlib cimport free
from libcpp cimport nullptr
from libcpp.functional cimport function
from libcpp.memory cimport (
    dynamic_pointer_cast,
    make_shared,
    make_unique,
    shared_ptr,
    static_pointer_cast,
)
from libcpp.optional cimport nullopt
from libcpp.string cimport string
from libcpp.string_view cimport string_view
from libcpp.utility cimport move
from libcpp.vector cimport vector

cdef extern from "cuda_runtime.h" nogil:
    enum cudaMemcpyKind:
        cudaMemcpyDeviceToHost
    int cudaMemcpy(void* dst, const void* src, size_t count,
                   cudaMemcpyKind kind)

cdef extern from *:
    """
    #include <ucxx/api.h>

    /* Bridge a Cython trampoline (raw C function pointer + opaque argument)
     * into the `std::function`-typed `ucxx::AmReceiverCallbackType`. Cython
     * cannot express `std::function<void(std::shared_ptr<Request>, ucp_ep_h)>`
     * directly (see the AmAllocatorType workaround in ucxx_api.pxd), so the
     * lambda capture happens in this verbatim C++ helper instead.
     */
    using _ucxx_py_am_receiver_cb_t =
        void (*)(std::shared_ptr<ucxx::Request>, ucp_ep_h, void*);

    static ucxx::AmReceiverCallbackType _ucxx_make_am_receiver_callback(
        _ucxx_py_am_receiver_cb_t trampoline, void* arg)
    {
        return [trampoline, arg](std::shared_ptr<ucxx::Request> req,
                                 ucp_ep_h ep) { trampoline(req, ep, arg); };
    }

    /* Same bridge for the `std::function`-typed `ucxx::AmAllocatorType`, so a
     * Python callable can serve eager AM receive allocations. */
    using _ucxx_py_am_alloc_t =
        std::shared_ptr<ucxx::Buffer> (*)(size_t, void*);

    static ucxx::AmAllocatorType _ucxx_make_py_am_allocator(
        _ucxx_py_am_alloc_t trampoline, void* arg)
    {
        return [trampoline, arg](size_t size) { return trampoline(size, arg); };
    }

    /* As above, for an allocator that is also given the receiving endpoint. */
    using _ucxx_py_am_alloc_ep_t =
        std::shared_ptr<ucxx::Buffer> (*)(size_t, ucp_ep_h, void*);

    static ucxx::AmAllocatorWithEndpointType _ucxx_make_py_am_allocator_with_endpoint(
        _ucxx_py_am_alloc_ep_t trampoline, void* arg)
    {
        return [trampoline, arg](size_t size, ucp_ep_h ep) { return trampoline(size, ep, arg); };
    }

    /* Wrap application-owned memory in an `ExternalBuffer`. Holds a strong
     * reference to `owner` (the Python object exposing the memory) and drops
     * it from the buffer's releaser, which may run on the progress thread
     * without the GIL held. */
    static std::shared_ptr<ucxx::Buffer> _ucxx_make_external_buffer(
        void* ptr, size_t size, PyObject* owner)
    {
        Py_INCREF(owner);
        return std::make_shared<ucxx::ExternalBuffer>(
            ptr,
            size,
            [owner]() {
                PyGILState_STATE state = PyGILState_Ensure();
                Py_DECREF(owner);
                PyGILState_Release(state);
            },
            static_cast<void*>(owner));
    }

    static std::shared_ptr<ucxx::Buffer> _ucxx_make_default_host_buffer(
        size_t size)
    {
        return std::make_shared<ucxx::HostBuffer>(size);
    }

    /* Borrowed pointer to the Python owner of an `ExternalBuffer`, or null
     * for any other buffer type. */
    static PyObject* _ucxx_external_buffer_owner(ucxx::Buffer* buffer)
    {
        auto* ext = dynamic_cast<ucxx::ExternalBuffer*>(buffer);
        return ext == nullptr ? nullptr
                              : static_cast<PyObject*>(ext->getUserData());
    }
    """
    ctypedef void (*_ucxx_py_am_receiver_cb_t)(
        shared_ptr[Request], ucp_ep_h, void*
    )
    AmReceiverCallbackType _ucxx_make_am_receiver_callback(
        _ucxx_py_am_receiver_cb_t trampoline, void* arg
    )
    ctypedef shared_ptr[Buffer] (*_ucxx_py_am_alloc_t)(size_t, void*)
    AmAllocatorFunction _ucxx_make_py_am_allocator(
        _ucxx_py_am_alloc_t trampoline, void* arg
    )
    ctypedef shared_ptr[Buffer] (*_ucxx_py_am_alloc_ep_t)(size_t, ucp_ep_h, void*)
    AmAllocatorWithEndpointFunction _ucxx_make_py_am_allocator_with_endpoint(
        _ucxx_py_am_alloc_ep_t trampoline, void* arg
    )
    shared_ptr[Buffer] _ucxx_make_external_buffer(
        void* ptr, size_t size, PyObject* owner
    )
    shared_ptr[Buffer] _ucxx_make_default_host_buffer(size_t size)
    PyObject* _ucxx_external_buffer_owner(Buffer* buffer)

import numpy as np

from .arr cimport Array
from .ucxx_api cimport *

include "tag.pyx"

logger = logging.getLogger("ucx")


cdef class TagProbeResult:
    """Result of a tag probe operation.

    This class provides a clean, typed interface for accessing tag probe results.
    It wraps the C++ TagProbeInfo structure and provides Python-friendly access
    to the probe information.
    """

    cdef shared_ptr[TagProbeInfo] _probe_info_ptr

    @property
    def matched(self) -> bool:
        """Whether a message was matched.

        Returns:
            True if a message was matched, False otherwise.
        """
        return self._probe_info_ptr.get().isMatched()

    @property
    def sender_tag(self) -> UCXXTag:
        """The sender tag of the matched message.

        Returns:
            The sender tag value.

        Raises:
            AttributeError: If no message was matched.
        """
        if not self.matched:
            raise AttributeError("No message was matched")
        return UCXXTag(self._probe_info_ptr.get().getInfo().senderTag)

    @property
    def length(self) -> int:
        """The length of the matched message.

        Returns:
            The message length in bytes.

        Raises:
            AttributeError: If no message was matched.
        """
        if not self.matched:
            raise AttributeError("No message was matched")
        return self._probe_info_ptr.get().getInfo().length

    @property
    def handle(self) -> Optional[int]:
        """The message handle for efficient reception.

        Returns:
            The message handle as an integer, or None if no handle is available.

        Raises:
            AttributeError: If no message was matched.
        """
        if not self.matched:
            raise AttributeError("No message was matched")

        cdef ucp_tag_message_h handle
        cdef uintptr_t handle_ptr

        try:
            handle = self._probe_info_ptr.get().getHandle()
            if handle == NULL:
                return None
            handle_ptr = <uintptr_t>handle
        except RuntimeError:
            return None
        return int(handle_ptr)

    def __bool__(self) -> bool:
        """Return whether a message was matched.

        Returns:
            True if a message was matched, False otherwise.
        """
        return self.matched

    def __repr__(self) -> str:
        """String representation of the probe result.

        Returns:
            A string representation showing the probe result state.
        """
        if self.matched:
            handle_val = self.handle
            result = (
                "TagProbeResult("
                f"matched=True, sender_tag={self.sender_tag}, length={self.length}"
                + (f", handle={handle_val}" if handle_val is not None else "")
                + ")"
            )
            return result
        else:
            return "TagProbeResult(matched=False)"


cdef class HostBufferAdapter:
    """A simple adapter around HostBuffer implementing the buffer protocol"""

    @staticmethod
    cdef _from_host_buffer(HostBuffer* host_buffer):
        """Construct a new HostBufferAdapter from a HostBuffer.

        This factory takes ownership of the input host_buffer's data, so
        attempting to use the input after this function is called will result
        in undefined behavior.
        """
        cdef HostBufferAdapter obj = HostBufferAdapter.__new__(HostBufferAdapter)
        obj._size = host_buffer.getSize()
        obj._ptr = host_buffer.release()
        obj._shape = [obj._size]
        obj._itemsize = sizeof(uint8_t)
        obj._strides = [obj._itemsize]
        return obj

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        buffer.buf = self._ptr
        buffer.format = 'B'
        buffer.internal = NULL
        buffer.itemsize = self._itemsize
        buffer.len = self._size * self._itemsize
        buffer.ndim = 1
        buffer.readonly = 0
        buffer.shape = self._shape
        buffer.strides = self._strides
        buffer.suboffsets = NULL
        buffer.obj = self

    def __releasebuffer__(self, Py_buffer *buffer):
        pass

    def __dealloc__(self):
        free(self._ptr)


def _get_host_buffer(uintptr_t recv_buffer_ptr):
    cdef HostBuffer* host_buffer = <HostBuffer*>recv_buffer_ptr
    return np.asarray(HostBufferAdapter._from_host_buffer(host_buffer))


# CCCL has no Python buffer equivalent. This wrapper provides __cuda_array_interface__
# for interoperability with CuPy/cuDF without requiring an external CCCL Python package.
cdef class CCCLBufferWrapper:
    """Wraps a CCCLBuffer device pointer as cuda_array_interface object.

    Retains a shared_ptr to the underlying Buffer to prevent the CUDA
    allocation from being freed while this wrapper is alive.
    """
    cdef shared_ptr[Buffer] _buf
    cdef uintptr_t _ptr
    cdef size_t _size

    @staticmethod
    cdef CCCLBufferWrapper _from_buffer(shared_ptr[Buffer] buf):
        cdef CCCLBufferWrapper wrapper = CCCLBufferWrapper.__new__(CCCLBufferWrapper)
        wrapper._buf = buf
        wrapper._ptr = <uintptr_t>buf.get().data()
        wrapper._size = buf.get().getSize()
        return wrapper

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": (self._size,),
            "typestr": "|u1",
            "data": (self._ptr, False),
            "version": 2,
        }

    @property
    def nbytes(self):
        return self._size

    def copy_to_host(self, ary=None):
        """Copy device buffer content to host.

        Parameters
        ----------
        ary : optional
            A bytes-like buffer to write into. If None, a new numpy
            array is allocated.

        Returns
        -------
        numpy.ndarray
            Host array with dtype uint8.
        """
        cdef size_t s = self._size
        cdef unsigned char[::1] hb
        if ary is None:
            ary = np.empty((s,), dtype="u1")
        hb = ary
        if <size_t>len(hb) < s:
            raise ValueError(
                f"Argument `ary` is too small. Need space for {s} bytes."
            )
        with nogil:
            cudaMemcpy(<void*>&hb[0], <const void*>self._ptr, s,
                       cudaMemcpyDeviceToHost)
        return ary

cdef _get_cccl_buffer(shared_ptr[Buffer] buf):
    return CCCLBufferWrapper._from_buffer(buf)


cdef shared_ptr[Buffer] _cccl_am_allocator(size_t length) noexcept nogil:
    cdef shared_ptr[CCCLBuffer] cccl_buffer = make_shared[CCCLBuffer](length)
    return dynamic_pointer_cast[Buffer, CCCLBuffer](cccl_buffer)

###############################################################################
#                               Exceptions                                    #
###############################################################################

UCXError = None

UCXNoMessageError = None
UCXNoResourceError = None
UCXIOError = None
UCXNoMemoryError = None
UCXInvalidParamError = None
UCXUnreachableError = None
UCXInvalidAddrError = None
UCXNotImplementedError = None
UCXMessageTruncatedError = None
UCXNoProgressError = None
UCXBufferTooSmallError = None
UCXNoElemError = None
UCXSomeConnectsFailedError = None
UCXNoDeviceError = None
UCXBusyError = None
UCXCanceledError = None
UCXShmemSegmentError = None
UCXAlreadyExistsError = None
UCXOutOfRangeError = None
UCXTimedOutError = None
UCXExceedsLimitError = None
UCXUnsupportedError = None
UCXRejectedError = None
UCXNotConnectedError = None
UCXConnectionResetError = None
UCXFirstLinkFailureError = None
UCXLastLinkFailureError = None
UCXFirstEndpointFailureError = None
UCXEndpointTimeoutError = None
UCXLastEndpointFailureError = None

UCXCloseError = None
UCXConfigError = None

# Legacy names
UCXCanceled = None
UCXMsgTruncated = None


def _create_exceptions():
    global UCXError

    global UCXNoMessageError
    global UCXNoResourceError
    global UCXIOError
    global UCXNoMemoryError
    global UCXInvalidParamError
    global UCXUnreachableError
    global UCXInvalidAddrError
    global UCXNotImplementedError
    global UCXMessageTruncatedError
    global UCXNoProgressError
    global UCXBufferTooSmallError
    global UCXNoElemError
    global UCXSomeConnectsFailedError
    global UCXNoDeviceError
    global UCXBusyError
    global UCXCanceledError
    global UCXShmemSegmentError
    global UCXAlreadyExistsError
    global UCXOutOfRangeError
    global UCXTimedOutError
    global UCXExceedsLimitError
    global UCXUnsupportedError
    global UCXRejectedError
    global UCXNotConnectedError
    global UCXConnectionResetError
    global UCXFirstLinkFailureError
    global UCXLastLinkFailureError
    global UCXFirstEndpointFailureError
    global UCXEndpointTimeoutError
    global UCXLastEndpointFailureError

    global UCXCloseError
    global UCXConfigError

    # Legacy names
    global UCXCanceled
    global UCXMsgTruncated

    create_exceptions()

    UCXError = <object>UCXXError

    UCXNoMessageError = <object>UCXXNoMessageError
    UCXNoResourceError = <object>UCXXNoResourceError
    UCXIOError = <object>UCXXIOError
    UCXNoMemoryError = <object>UCXXNoMemoryError
    UCXInvalidParamError = <object>UCXXInvalidParamError
    UCXUnreachableError = <object>UCXXUnreachableError
    UCXInvalidAddrError = <object>UCXXInvalidAddrError
    UCXNotImplementedError = <object>UCXXNotImplementedError
    UCXMessageTruncatedError = <object>UCXXMessageTruncatedError
    UCXNoProgressError = <object>UCXXNoProgressError
    UCXBufferTooSmallError = <object>UCXXBufferTooSmallError
    UCXNoElemError = <object>UCXXNoElemError
    UCXSomeConnectsFailedError = <object>UCXXSomeConnectsFailedError
    UCXNoDeviceError = <object>UCXXNoDeviceError
    UCXBusyError = <object>UCXXBusyError
    UCXCanceledError = <object>UCXXCanceledError
    UCXShmemSegmentError = <object>UCXXShmemSegmentError
    UCXAlreadyExistsError = <object>UCXXAlreadyExistsError
    UCXOutOfRangeError = <object>UCXXOutOfRangeError
    UCXTimedOutError = <object>UCXXTimedOutError
    UCXExceedsLimitError = <object>UCXXExceedsLimitError
    UCXUnsupportedError = <object>UCXXUnsupportedError
    UCXRejectedError = <object>UCXXRejectedError
    UCXNotConnectedError = <object>UCXXNotConnectedError
    UCXConnectionResetError = <object>UCXXConnectionResetError
    UCXFirstLinkFailureError = <object>UCXXFirstLinkFailureError
    UCXLastLinkFailureError = <object>UCXXLastLinkFailureError
    UCXFirstEndpointFailureError = <object>UCXXFirstEndpointFailureError
    UCXEndpointTimeoutError = <object>UCXXEndpointTimeoutError
    UCXLastEndpointFailureError = <object>UCXXLastEndpointFailureError

    UCXCloseError = <object>UCXXCloseError
    UCXConfigError = <object>UCXXConfigError

    # Define legacy names
    # TODO: Deprecate and remove
    UCXCanceled = UCXCanceledError
    UCXMsgTruncated = UCXMessageTruncatedError


###############################################################################
#                                   Types                                     #
###############################################################################

class MemoryType(enum.Enum):
    HOST = UCS_MEMORY_TYPE_HOST
    CUDA = UCS_MEMORY_TYPE_CUDA


class Feature(enum.Enum):
    TAG = UCP_FEATURE_TAG
    RMA = UCP_FEATURE_RMA
    AMO32 = UCP_FEATURE_AMO32
    AMO64 = UCP_FEATURE_AMO64
    WAKEUP = UCP_FEATURE_WAKEUP
    STREAM = UCP_FEATURE_STREAM
    AM = UCP_FEATURE_AM


class PythonRequestNotifierWaitState(enum.Enum):
    Ready = RequestNotifierWaitState.Ready
    Timeout = RequestNotifierWaitState.Timeout
    Shutdown = RequestNotifierWaitState.Shutdown


###############################################################################
#                                   Classes                                   #
###############################################################################

cdef class UCXConfig():
    def __init__(self, ConfigMap user_options=ConfigMap()) -> None:
        # TODO: Replace unique_ptr by stack object. Rule-of-five is not allowed
        # by Config, and Cython seems not to handle constructors without moving
        # in `__init__`.
        self._config = move(make_unique[Config](user_options))

    def __dealloc__(self) -> None:
        with nogil:
            self._config.reset()

    @property
    def config(self) -> dict:
        cdef ConfigMap config_map = self._config.get().get()
        return {
            item.first.decode("utf-8"): item.second.decode("utf-8")
            for item in config_map
        }


cdef class UCXContext():
    """Python representation of `ucp_context_h`

    Parameters
    ----------
    config_dict: Mapping[str, str]
        UCX options such as "MEMTYPE_CACHE=n" and "SEG_SIZE=3M"
    feature_flags: Iterable[Feature]
        Tuple of UCX feature flags
    """
    def __init__(
        self,
        dict config_dict=None,
        tuple feature_flags=(
            Feature.TAG,
            Feature.WAKEUP,
            Feature.STREAM,
            Feature.AM,
            Feature.RMA
        )
    ) -> None:
        cdef unique_ptr[ContextBuilder] builder
        cdef ConfigMap cpp_config_in, cpp_config_out
        cdef dict context_config

        if config_dict is None:
            config_dict = {}

        for k, v in config_dict.items():
            cpp_config_in[k.encode("utf-8")] = v.encode("utf-8")
        cdef uint64_t feature_flags_uint = functools.reduce(
            lambda x, y: x | y.value, feature_flags, 0
        )

        with nogil:
            # Use unique_ptr for heap allocation to avoid requiring a default
            # constructor, Cython requires stack-allocated C++ objects to have nullary
            # constructors
            builder = make_unique[ContextBuilder](feature_flags_uint)
            builder.get().configMap(cpp_config_in)
            self._context = builder.get().build()
            cpp_config_out = self._context.get().getConfig()

        context_config = cpp_config_out

        self._config = {
            k.decode("utf-8"): v.decode("utf-8") for k, v in context_config.items()
        }

        logger.info("UCP initiated using config: ")
        for k, v in self._config.items():
            logger.info(f"  {k}, {v}")

    def __dealloc__(self) -> None:
        with nogil:
            self._context.reset()

    @property
    def config(self) -> dict:
        return self._config

    @property
    def feature_flags(self) -> int:
        return int(self._context.get().getFeatureFlags())

    @property
    def cuda_support(self) -> bool:
        return bool(self._context.get().hasCudaSupport())

    @property
    def handle(self) -> int:
        cdef ucp_context_h handle

        with nogil:
            handle = self._context.get().getHandle()

        return int(<uintptr_t>handle)

    @property
    def ucxx_ptr(self) -> int:
        cdef Context* context

        with nogil:
            context = self._context.get()

        return int(<uintptr_t>context)

    cdef shared_ptr[Context] get_ucxx_shared_ptr(self) nogil:
        return self._context

    @property
    def info(self) -> str:
        cdef Context* ucxx_context
        cdef string info

        with nogil:
            ucxx_context = self._context.get()
            info = ucxx_context.getInfo()

        return info.decode("utf-8")


cdef class UCXAddress():
    def __init__(self) -> None:
        raise TypeError("UCXAddress cannot be instantiated directly.")

    def __dealloc__(self) -> None:
        with nogil:
            self._handle = NULL
            self._address.reset()

    @classmethod
    def create_from_worker(cls, UCXWorker worker) -> UCXAddress:
        cdef UCXAddress address = UCXAddress.__new__(UCXAddress)

        address._bytes = None
        with nogil:
            address._address = worker._worker.get().getAddress()
            address._handle = address._address.get().getHandle()
            address._length = address._address.get().getLength()
            address._string = address._address.get().getStringView()

        return address

    @classmethod
    def create_from_worker_with_devices(
        cls, UCXWorker worker, object device_names
    ) -> UCXAddress:
        """Worker address advertising only ``device_names``.

        A peer chooses which of this worker's NICs to write to from the address
        entries alone, so withdrawing a dead device means publishing an address
        without it. Separate classmethod rather than an argument on
        ``create_from_worker`` so existing callers are untouched.
        """
        cdef UCXAddress address = UCXAddress.__new__(UCXAddress)
        cdef vector[string] names

        for name in device_names:
            names.push_back(name.encode("utf-8") if isinstance(name, str) else name)
        if names.empty():
            raise ValueError("At least one device name must be given")

        address._bytes = None
        with nogil:
            address._address = worker._worker.get().getAddressWithDevices(names)
            address._handle = address._address.get().getHandle()
            address._length = address._address.get().getLength()
            address._string = address._address.get().getStringView()

        return address

    @classmethod
    def create_from_buffer(cls, const uint8_t[::1] buf) -> UCXAddress:
        cdef UCXAddress address = UCXAddress.__new__(UCXAddress)
        cdef string_view address_strv = string_view(<const char*>&buf[0], len(buf))

        address._bytes = None
        with nogil:
            address._address = createAddressFromString(address_strv)
            address._handle = address._address.get().getHandle()
            address._length = address._address.get().getLength()
            address._string = address._address.get().getStringView()

        return address

    @property
    def address(self) -> int:
        return int(<uintptr_t>self._handle)

    @property
    def ucxx_ptr(self) -> int:
        cdef Address* address

        with nogil:
            address = self._address.get()

        return int(<uintptr_t>address)

    cdef shared_ptr[Address] get_ucxx_shared_ptr(self) nogil:
        return self._address

    cpdef bytes tobytes(self):
        if self._bytes is None:
            self._bytes = bytes(self._string)
        return self._bytes

    @property
    def length(self) -> int:
        return int(self._length)

    def __bytes__(self) -> bytes:
        return self.tobytes()

    def __getbuffer__(self, Py_buffer *buffer, int flags) -> None:
        PyBuffer_FillInfo(buffer, self, self._handle, self._length, True, flags)

    def __releasebuffer__(self, Py_buffer *buffer) -> None:
        pass

    def __reduce_ex__(self, Py_ssize_t protocol) -> tuple:
        if protocol >= 5:
            return (UCXAddress.create_from_buffer, (PickleBuffer(self),))
        else:
            return (UCXAddress.create_from_buffer, (self.tobytes(),))

    def __hash__(self) -> Py_hash_t:
        return hash(self.tobytes())


cdef void _generic_callback(void *args) with gil:
    """Callback function called when UCXEndpoint closes or errors"""
    cdef dict cb_data = <dict> args

    try:
        cb_data['cb_func'](
            *cb_data['cb_args'],
            **cb_data['cb_kwargs']
        )
    except Exception as e:
        pass


cdef extern from *:
    """
    #include <ucxx/api.h>
    static bool ucxx_run_on_progress_thread(ucxx::Worker* worker, void (*trampoline)(void*), void* arg)
    {
      return worker->registerGenericPre([trampoline, arg]() { trampoline(arg); });
    }
    """
    bint ucxx_run_on_progress_thread(Worker* worker, void (*trampoline)(void*) noexcept, void* arg) nogil


cdef extern from *:
    """
    #include <ucxx/api.h>
    #include <ucp/api/ucp.h>
    // Force-close a raw ucp_ep_h on `worker` if the worker still has it, on its progress thread when one runs.
    // Returns the close's status: UCS_ERR_NO_ELEM or UCS_ERR_NOT_CONNECTED where UCX destroyed or closed it
    // already, UCS_ERR_TIMED_OUT when the progress thread never ran it.
    static ucs_status_t ucxx_close_endpoint_handle(ucxx::Worker* worker, uintptr_t handle)
    {
      ucs_status_t status = UCS_OK;
      ucp_worker_h ucp_worker = worker->getHandle();
      auto close = [ucp_worker, handle, &status]() {
        ucp_request_param_t param{};
        void* request = ucp_worker_ep_close_if_alive_nbx(ucp_worker, reinterpret_cast<ucp_ep_h>(handle), &param);
        if (request == nullptr) return;
        if (UCS_PTR_IS_ERR(request)) {
          status = UCS_PTR_STATUS(request);
          return;
        }
        // A forced close waits on nothing remote, so this loop ends on local progress alone.
        while ((status = ucp_request_check_status(request)) == UCS_INPROGRESS)
          ucp_worker_progress(ucp_worker);
        ucp_request_free(request);
      };
      // registerGenericPre waits for the progress thread to run it, which never happens without one.
      if (!worker->isProgressThreadRunning())
        close();
      else if (!worker->registerGenericPre(close))
        return UCS_ERR_TIMED_OUT;
      return status;
    }
    """
    ucs_status_t ucxx_close_endpoint_handle(Worker* worker, uintptr_t handle) nogil


cdef void _run_callable(void *arg) noexcept with gil:
    """Run the callable a `run_on_progress_thread` call boxed, keeping what it raised."""
    cdef list box = <list> arg
    try:
        box[0]()
    except BaseException as e:
        box[1] = e


cdef class UCXWorker():
    """Python representation of `ucp_worker_h`"""
    def __init__(
            self,
            UCXContext context,
            bint enable_delayed_submission=False,
            bint enable_python_future=False,
    ) -> None:
        cdef bint ucxx_enable_delayed_submission = enable_delayed_submission
        cdef bint ucxx_enable_python_future = enable_python_future
        cdef AmAllocatorType cccl_am_allocator

        self._context_feature_flags = <uint64_t>(context.feature_flags)
        self._am_receiver_callbacks = {}

        with nogil:
            self._worker = createPythonWorker(
                context._context,
                ucxx_enable_delayed_submission,
                ucxx_enable_python_future,
            )
            self._enable_delayed_submission = (
                self._worker.get().isDelayedRequestSubmissionEnabled()
            )
            self._enable_python_future = self._worker.get().isFutureEnabled()

            if self._context_feature_flags & UCP_FEATURE_AM:
                if self._worker.get().getCudaBufferType() == BufferType.CCCL:
                    cccl_am_allocator = <AmAllocatorType>(&_cccl_am_allocator)
                    self._worker.get().registerAmAllocator(
                        UCS_MEMORY_TYPE_CUDA, cccl_am_allocator
                    )

    def __dealloc__(self) -> None:
        with nogil:
            self._worker.reset()

    @property
    def handle(self) -> int:
        cdef ucp_worker_h handle

        with nogil:
            handle = self._worker.get().getHandle()

        return int(<uintptr_t>handle)

    @property
    def ucxx_ptr(self) -> int:
        cdef Worker* worker

        with nogil:
            worker = self._worker.get()

        return int(<uintptr_t>worker)

    cdef shared_ptr[Worker] get_ucxx_shared_ptr(self) nogil:
        return self._worker

    @property
    def info(self) -> str:
        cdef Worker* ucxx_worker
        cdef string info

        with nogil:
            ucxx_worker = self._worker.get()
            info = ucxx_worker.getInfo()

        return info.decode("utf-8")

    @property
    def address(self) -> UCXAddress:
        return UCXAddress.create_from_worker(self)

    def address_with_devices(self, object device_names) -> UCXAddress:
        """Address advertising only ``device_names`` of this worker's NICs."""
        return UCXAddress.create_from_worker_with_devices(self, device_names)

    def exclude_device(self, object device_name) -> None:
        """Retire a local NIC from all future UCX lane selection."""
        cdef string name = (
            device_name.encode("utf-8") if isinstance(device_name, str) else device_name
        )
        with nogil:
            self._worker.get().excludeDevice(name)

    def query_devices(self) -> list:
        """Transport resources this worker can select lanes from.

        One dict per transport resource, so a device carrying several transports
        appears once per transport with the same ``index``. ``name`` is the
        spelling ``local_device`` takes; a device retired by ``exclude_device``
        is absent.
        """
        cdef vector[DeviceAttr] devices

        with nogil:
            devices = self._worker.get().queryDevices()

        result = []
        for i in range(devices.size()):
            result.append({
                "name": devices[i].name.decode("utf-8"),
                "transport": devices[i].transport.decode("utf-8"),
                "index": devices[i].index,
                "sys_device": devices[i].sysDevice,
                "bandwidth": devices[i].bandwidth,
                "latency": devices[i].latency,
                "overhead": devices[i].overhead,
                "num_paths": devices[i].numPaths,
                "seg_size": devices[i].segSize,
                "cap_flags": devices[i].capFlags,
            })
        return result

    def query_address_devices(self, UCXAddress address) -> list:
        """Devices a peer's worker address advertises.

        One dict per address entry, in advertised order. ``index`` is what
        ``remote_device_index`` takes when creating an endpoint to *this* address, and
        means nothing for any other. ``reachable_from_local`` is a bitmap over
        ``query_devices()`` indices, so it is a fact about this worker.
        """
        cdef shared_ptr[Address] ucxx_address = address._address
        cdef vector[RemoteDeviceAttr] entries

        with nogil:
            entries = self._worker.get().queryAddressDevices(ucxx_address)

        result = []
        for i in range(entries.size()):
            result.append({
                "index": entries[i].index,
                "sys_device": entries[i].sysDevice,
                "num_paths": entries[i].numPaths,
                "bandwidth": entries[i].bandwidth,
                "latency": entries[i].latency,
                "overhead": entries[i].overhead,
                "seg_size": entries[i].segSize,
                "flags": entries[i].flags,
                "reachable_from_local": entries[i].reachableFromLocal,
                "device_address": bytes(entries[i].deviceAddress),
            })
        return result

    def query_endpoint_transports(self, uintptr_t ucp_endpoint) -> list:
        """``(transport, device)`` for each lane of any endpoint on this worker.

        Takes a raw ``ucp_ep_h``, so it reaches the endpoint a peer's wireup
        built, which ucxx never created and therefore has no ``UCXEndpoint``
        for. That endpoint carries the peer's replies and anything it pulls, so
        reading it back is how the port a request was answered on is observed
        rather than assumed.
        """
        cdef vector[TransportEntry] entries

        with nogil:
            entries = self._worker.get().queryEndpointTransports(ucp_endpoint)

        return [
            (
                entries[i].transport.decode("utf-8"),
                entries[i].device.decode("utf-8"),
            )
            for i in range(entries.size())
        ]

    def close_endpoint_handle(self, uintptr_t ucp_endpoint) -> bool:
        """Force-close a raw ``ucp_ep_h`` on this worker if it still has it; return whether this call closed it.

        For the endpoint a peer's wireup built, which ucxx has no
        ``UCXEndpoint`` for, and which UCX destroys on its own once the peer
        fails: a handle the worker no longer has is never dereferenced. Either
        way, once this returns no put from that peer lands here through it.
        Never pass the handle of an endpoint ucxx created.
        """
        cdef ucs_status_t status
        if ucp_endpoint == 0:
            raise UCXError("Endpoint handle not initialized")
        with nogil:
            status = ucxx_close_endpoint_handle(self._worker.get(), ucp_endpoint)
        if status == UCS_ERR_NO_ELEM or status == UCS_ERR_NOT_CONNECTED:
            return False
        if status != UCS_OK:
            raise UCXError(
                f"close of endpoint 0x{ucp_endpoint:x}: {ucs_status_string(status).decode()}"
            )
        return True

    @property
    def enable_delayed_submission(self) -> bool:
        return self._enable_delayed_submission

    @property
    def enable_python_future(self) -> bool:
        return self._enable_python_future

    @property
    def cuda_buffer_type(self) -> str:
        """Return the preferred CUDA buffer type ('cccl', or 'none')."""
        cdef BufferType bt
        with nogil:
            bt = self._worker.get().getCudaBufferType()
        if bt == BufferType.CCCL:
            return "cccl"
        else:
            return "none"

    def create_endpoint_from_hostname(
            self,
            str ip_address,
            uint16_t port,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        return UCXEndpoint.create(self, ip_address, port, endpoint_error_handling)

    def create_endpoint_from_worker_address(
            self,
            UCXAddress address,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        return UCXEndpoint.create_from_worker_address(
            self, address, endpoint_error_handling
        )

    def create_endpoint_from_worker_address_with_device(
            self,
            UCXAddress address,
            bint endpoint_error_handling,
            local_device,
            remote_device_index=None,
            local_device_index=None
    ) -> UCXEndpoint:
        return UCXEndpoint.create_from_worker_address_with_device(
            self, address, endpoint_error_handling, local_device,
            remote_device_index, local_device_index
        )

    def init_blocking_progress_mode(self) -> None:
        with nogil:
            self._worker.get().initBlockingProgressMode()

    def arm(self) -> bool:
        cdef bint armed

        with nogil:
            armed = self._worker.get().arm()

        return armed

    @property
    def epoll_file_descriptor(self) -> int:
        cdef int epoll_file_descriptor = 0

        with nogil:
            epoll_file_descriptor = self._worker.get().getEpollFileDescriptor()

        return epoll_file_descriptor

    def progress(self) -> None:
        with nogil:
            self._worker.get().progress()

    def progress_once(self) -> bool:
        cdef bint progress_made

        with nogil:
            progress_made = self._worker.get().progressOnce()

        return progress_made

    def progress_worker_event(self, int epoll_timeout=-1) -> None:
        cdef int ucxx_epoll_timeout = epoll_timeout

        with nogil:
            self._worker.get().progressWorkerEvent(ucxx_epoll_timeout)

    def start_progress_thread(
        self,
        bint polling_mode=False,
        int epoll_timeout=-1
    ) -> None:
        cdef int ucxx_epoll_timeout = epoll_timeout

        with nogil:
            self._worker.get().startProgressThread(
                polling_mode, epoll_timeout=ucxx_epoll_timeout
            )

    def stop_progress_thread(self) -> None:
        with nogil:
            self._worker.get().stopProgressThread()

    def cancel_inflight_requests(
        self,
        uint64_t period=0,
        uint64_t max_attempts=1
    ) -> int:
        cdef uint64_t c_period = period
        cdef uint64_t c_max_attempts = max_attempts
        cdef size_t num_canceled

        with nogil:
            num_canceled = self._worker.get().cancelInflightRequests(
                c_period, c_max_attempts
            )

        return num_canceled

    def tag_probe(
        self,
        UCXXTag tag,
        UCXXTagMask tag_mask = UCXXTagMaskFull,
        bint remove = False
    ) -> TagProbeResult:
        """Probe for tag messages.

        Returns
        -------
        TagProbeResult object containing:
        - matched: bool indicating if a message was matched
        - sender_tag: int sender tag (when matched=True)
        - length: int message length in bytes (when matched=True)
        - handle: int message handle for efficient reception (when matched=True and
                  remove=True)
        """
        cdef Tag cpp_tag = <Tag><size_t>tag.value
        cdef TagMask cpp_tag_mask = <TagMask><size_t>tag_mask.value
        cdef shared_ptr[TagProbeInfo] probe_info_ptr

        with nogil:
            probe_info_ptr = self._worker.get().tagProbe(cpp_tag, cpp_tag_mask, remove)

        cdef TagProbeResult result = TagProbeResult.__new__(TagProbeResult)
        result._probe_info_ptr = probe_info_ptr
        return result

    def set_progress_thread_start_callback(
            self, cb_func, tuple cb_args=None, dict cb_kwargs=None
    ) -> None:
        if cb_args is None:
            cb_args = ()
        if cb_kwargs is None:
            cb_kwargs = {}

        self._progress_thread_start_cb_data = {
            "cb_func": cb_func,
            "cb_args": cb_args,
            "cb_kwargs": cb_kwargs,
        }

        cdef function[void(void*)]* func_generic_callback = (
            new function[void(void*)](_generic_callback)
        )
        with nogil:
            self._worker.get().setProgressThreadStartCallback(
                deref(func_generic_callback), <void*>self._progress_thread_start_cb_data
            )
        del func_generic_callback

    def register_am_receiver_callback(
            self, str owner, uint64_t identifier, cb_func
    ) -> None:
        """Register a worker-scoped active message receiver callback.

        The callback fires for every incoming active message whose sender
        tagged it with the same `(owner, identifier)` pair (see the
        `receiver_callback_info` argument of `UCXEndpoint.am_send`), and
        auto-re-arms — unlike `am_recv()`, no receive needs to be posted per
        message. Messages routed to a receiver callback are consumed by it
        exclusively; they will never match an `am_recv()`.

        The registration is worker-scoped and lives for the worker's
        lifetime; there is no unregister. The owner name "ucxx" is reserved.

        Parameters
        ----------
        owner: str
            Name identifying the callback's owner, e.g. the application name.
        identifier: int
            Callback identifier, unique within `owner`.
        cb_func: callable
            Called as `cb_func(request: UCXRequest, ep_handle: int)` for each
            delivered message, where `request` is the completed receive
            request (payload available via `request.recv_buffer`) and
            `ep_handle` is the `ucp_ep_h` of the sender's reply endpoint.

            **Executes on the UCXX progress thread** with the GIL acquired:
            it must be quick and non-blocking (e.g. hand off to an event
            loop); blocking stalls all UCX progress for the worker.
        """
        if not self._context_feature_flags & Feature.AM.value:
            raise ValueError("UCXContext must be created with `Feature.AM`")

        key = (owner, identifier)
        if key in self._am_receiver_callbacks:
            raise ValueError(
                f"AM receiver callback already registered for {key}"
            )

        # Keeps the trampoline's `void*` argument alive: the C++ side holds a
        # borrowed pointer to this dict for the worker's lifetime.
        cdef dict cb_data = {
            "cb_func": cb_func,
            "enable_python_future": self._enable_python_future,
        }
        self._am_receiver_callbacks[key] = cb_data

        cdef bytes owner_bytes = owner.encode("utf-8")
        cdef const char* owner_c_str = owner_bytes
        cdef uint64_t cb_id = identifier
        cdef AmReceiverCallbackType wrapped_callback = (
            _ucxx_make_am_receiver_callback(
                <_ucxx_py_am_receiver_cb_t>&_am_receiver_callback,
                <void*>cb_data,
            )
        )
        # Heap-construct: AmReceiverCallbackInfo has no default constructor,
        # which Cython requires for stack temporaries of C++ classes.
        cdef AmReceiverCallbackInfo* cb_info = (
            new AmReceiverCallbackInfo(owner_c_str, cb_id)
        )
        try:
            with nogil:
                self._worker.get().registerAmReceiverCallback(
                    deref(cb_info), wrapped_callback
                )
        except Exception:
            del self._am_receiver_callbacks[key]
            raise
        finally:
            del cb_info

    def register_am_host_allocator(self, cb_func, with_endpoint: bool = False) -> None:
        """Register a Python allocator for host-memory active message receives.

        Once registered, every eager host-memory active message received on
        this worker is delivered into a buffer obtained from `cb_func` instead
        of an internally `malloc`ed one, eliminating one host copy when the
        application would otherwise immediately copy the payload into its own
        staging memory.

        Registering again replaces the previous allocator. There is no
        unregister; the registration lives for the worker's lifetime.

        Parameters
        ----------
        cb_func: callable
            Called as `cb_func(size: int)` for each allocation. It must
            return either an object exposing at least `size` writable
            contiguous bytes via the buffer protocol (e.g. a NumPy array) or
            `None` to decline, in which case UCXX falls back to an internal
            host allocation for that message. The returned object is kept
            alive until UCXX drops the receive buffer, and is handed back
            as-is by `UCXRequest.recv_buffer`.

            **Executes on the UCXX progress thread** with the GIL acquired:
            it must be quick and non-blocking; blocking stalls all UCX
            progress for the worker.
        with_endpoint: bool
            Call `cb_func(size, ep_handle)` instead, with the raw `ucp_ep_h`
            the message arrives on, so a buffer lent to a rendezvous receive
            can be traced to its peer before the receive completes.
        """
        if not self._context_feature_flags & Feature.AM.value:
            raise ValueError("UCXContext must be created with `Feature.AM`")

        # Keeps the trampoline's `void*` argument alive: the C++ side holds a
        # borrowed pointer to this dict for the worker's lifetime.
        cdef dict cb_data = {"cb_func": cb_func}
        self._am_host_allocator_data = cb_data

        cdef AmAllocatorFunction wrapped_allocator
        cdef AmAllocatorWithEndpointFunction wrapped_allocator_with_endpoint
        if with_endpoint:
            wrapped_allocator_with_endpoint = _ucxx_make_py_am_allocator_with_endpoint(
                <_ucxx_py_am_alloc_ep_t>&_am_host_allocator_with_endpoint,
                <void*>cb_data,
            )
            with nogil:
                self._worker.get().registerAmAllocatorWithEndpoint(
                    UCS_MEMORY_TYPE_HOST, wrapped_allocator_with_endpoint
                )
        else:
            wrapped_allocator = _ucxx_make_py_am_allocator(
                <_ucxx_py_am_alloc_t>&_am_host_allocator,
                <void*>cb_data,
            )
            with nogil:
                self._worker.get().registerAmAllocator(
                    UCS_MEMORY_TYPE_HOST, wrapped_allocator
                )

    def run_on_progress_thread(self, fn) -> None:
        """Run `fn` on the progress thread before its next worker progress and return once it ran.

        Called from the progress thread itself, `fn` runs at once. The GIL is
        released while waiting. An exception `fn` raises is re-raised here.
        """
        cdef list box = [fn, None]
        with nogil:
            ucxx_run_on_progress_thread(self._worker.get(), _run_callable, <void*>box)
        if box[1] is not None:
            raise box[1]

    def stop_request_notifier_thread(self) -> None:
        with nogil:
            self._worker.get().stopRequestNotifierThread()

    def wait_request_notifier(
            self,
            uint64_t
            period_ns=0
    ) -> PythonRequestNotifierWaitState:
        cdef RequestNotifierWaitState state
        cdef uint64_t p = period_ns

        with nogil:
            state = self._worker.get().waitRequestNotifier(p)

        return PythonRequestNotifierWaitState(state)

    def run_request_notifier(self) -> None:
        with nogil:
            self._worker.get().runRequestNotifier()

    def populate_python_futures_pool(self) -> None:
        with nogil:
            self._worker.get().populateFuturesPool()

    def clear_python_futures_pool(self) -> None:
        with nogil:
            self._worker.get().clearFuturesPool()

    def tag_recv(
        self,
        Array arr,
        UCXXTag tag,
        UCXXTagMask tag_mask = UCXXTagMaskFull
    ) -> UCXRequest:
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef shared_ptr[Request] req
        cdef Tag cpp_tag = <Tag><size_t>tag.value
        cdef TagMask cpp_tag_mask = <TagMask><size_t>tag_mask.value

        if not self._context_feature_flags & Feature.TAG.value:
            raise ValueError("UCXContext must be created with `Feature.TAG`")

        with nogil:
            req = self._worker.get().tagRecv(
                buf,
                nbytes,
                cpp_tag,
                cpp_tag_mask,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def tag_recv_with_handle(
        self,
        Array arr,
        TagProbeResult probe_result
    ) -> UCXRequest:
        """Receive tag message using message handle obtained from tag_probe_with_handle.

        This is more efficient than regular tag_recv as it doesn't need to go through
        the message matching queue again.
        """
        cdef void* buf = <void*>arr.ptr
        cdef shared_ptr[Request] req

        if not self._context_feature_flags & Feature.TAG.value:
            raise ValueError("UCXContext must be created with `Feature.TAG`")

        if not probe_result.matched:
            raise ValueError("TagProbeResult must be matched")

        with nogil:
            req = self._worker.get().tagRecvWithHandle(
                buf,
                probe_result._probe_info_ptr,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)


cdef class UCXRequest():
    def __init__(self, uintptr_t shared_ptr_request, bint enable_python_future) -> None:
        self._request = deref(<shared_ptr[Request] *> shared_ptr_request)
        self._enable_python_future = enable_python_future
        self._completed = False

    def __dealloc__(self) -> None:
        with nogil:
            self._request.get().cancel()
            self._request.reset()

    def cancel(self) -> None:
        """Call the C++ `cancel()` of this request's type."""
        with nogil:
            self._request.get().cancel()

    @property
    def ucxx_ptr(self) -> int:
        cdef Request* request

        with nogil:
            request = self._request.get()

        return int(<uintptr_t>request)

    cdef shared_ptr[Request] get_ucxx_shared_ptr(self) nogil:
        return self._request

    @property
    def completed(self) -> bool:
        cdef bint completed

        if self._completed is True:
            return True

        with nogil:
            completed = self._request.get().isCompleted()

        return completed

    @property
    def status(self) -> ucs_status_t:
        cdef ucs_status_t status

        with nogil:
            status = self._request.get().getStatus()

        return status

    @property
    def future(self) -> object:
        cdef PyObject* future_ptr

        with nogil:
            future_ptr = <PyObject*>self._request.get().getFuture()

        return <object>future_ptr

    @property
    def recv_buffer(self) -> object:
        cdef shared_ptr[Buffer] buf
        cdef BufferType bufType
        cdef PyObject* owner_ptr

        with nogil:
            buf = self._request.get().getRecvBuffer()
            bufType = buf.get().getType() if buf != nullptr else BufferType.Invalid

        # If buf == NULL, it's not allocated by the request but rather the user
        if buf == NULL:
            return None
        elif bufType == BufferType.CCCL:
            return _get_cccl_buffer(buf)
        elif bufType == BufferType.Host:
            return _get_host_buffer(<uintptr_t><void*>buf.get())
        elif bufType == BufferType.External:
            # Buffer allocated by an application allocator (see
            # `UCXWorker.register_am_host_allocator`): hand the application's
            # own object back. The borrowed pointer is kept alive by the
            # `ExternalBuffer`'s strong reference until the request drops it;
            # the cast below takes a new reference for the caller.
            owner_ptr = _ucxx_external_buffer_owner(buf.get())
            if owner_ptr == NULL:
                return None
            return <object>owner_ptr

    def check_error(self) -> None:
        with nogil:
            self._request.get().checkError()

    async def wait_yield(self) -> None:
        while True:
            if self.completed:
                return self.check_error()
            await asyncio.sleep(0)

    async def wait(self) -> None:
        if self._enable_python_future:
            await self.future
        else:
            await self.wait_yield()


cdef class UCXBufferRequest:
    def __init__(
            self,
            uintptr_t shared_ptr_buffer_request,
            bint enable_python_future
    ) -> None:
        self._buffer_request = deref(<BufferRequestPtr *> shared_ptr_buffer_request)
        self._enable_python_future = enable_python_future

    def __dealloc__(self) -> None:
        with nogil:
            self._buffer_request.reset()

    @property
    def request(self) -> UCXRequest:
        return UCXRequest(
            <uintptr_t><void*>&self._buffer_request.get().request,
            self._enable_python_future,
        )

    @property
    def py_buffer(self) -> object:
        cdef shared_ptr[Buffer] buf
        cdef BufferType bufType

        with nogil:
            buf = self._buffer_request.get().buffer
            bufType = buf.get().getType() if buf != nullptr else BufferType.Invalid

        # If buf == NULL, it holds a header
        if buf == NULL:
            return None
        elif bufType == BufferType.CCCL:
            return _get_cccl_buffer(buf)
        elif bufType == BufferType.Host:
            return _get_host_buffer(<uintptr_t><void*>buf.get())
        elif bufType == BufferType.External:
            # Buffer allocated by an application allocator (see
            # `UCXWorker.register_am_host_allocator`): hand the application's
            # own object back. The borrowed pointer is kept alive by the
            # `ExternalBuffer`'s strong reference until the request drops it;
            # the cast below takes a new reference for the caller.
            owner_ptr = _ucxx_external_buffer_owner(buf.get())
            if owner_ptr == NULL:
                return None
            return <object>owner_ptr


cdef class UCXBufferRequests:
    def __init__(
        self,
        uintptr_t unique_ptr_buffer_requests,
        bint enable_python_future
    ) -> None:
        self._enable_python_future = enable_python_future
        self._completed = False
        self._requests = tuple()

        self._ucxx_request_tag_multi = (
            deref(<RequestTagMultiPtr *> unique_ptr_buffer_requests)
        )

    def __dealloc__(self) -> None:
        with nogil:
            self._ucxx_request_tag_multi.reset()

    def _populate_requests(self) -> None:
        cdef vector[BufferRequestPtr] requests
        if len(self._requests) == 0:
            requests = deref(self._ucxx_request_tag_multi)._bufferRequests
            total_requests = requests.size()
            self._buffer_requests = tuple([
                UCXBufferRequest(
                    <uintptr_t><void*>&(requests[i]),
                    self._enable_python_future
                )
                for i in range(total_requests)
            ])

            self._requests = tuple([br.request for br in self._buffer_requests])

    @property
    def completed(self) -> bool:
        cdef bint completed

        if self._completed is False:
            with nogil:
                completed = self._ucxx_request_tag_multi.get().isCompleted()
            self._completed = completed

        return self._completed

    @property
    def all_completed(self) -> bool:
        if self._completed is False:
            if self._ucxx_request_tag_multi.get()._isFilled is False:
                return False

            self._populate_requests()

            self._completed = all(
                [r.completed for r in self._requests]
            )

        return self._completed

    @property
    def status(self) -> ucx_status_t:
        cdef ucs_status_t status

        with nogil:
            status = self._ucxx_request_tag_multi.get().getStatus()

        return status

    @property
    def future(self) -> object:
        cdef PyObject* future_ptr

        with nogil:
            future_ptr = <PyObject*>self._ucxx_request_tag_multi.get().getFuture()

        return <object>future_ptr

    @property
    def py_buffers(self) -> tuple[object, ...]:
        if not self.completed:
            raise RuntimeError("Some requests are not completed yet")

        self._populate_requests()

        py_buffers = [br.py_buffer for br in self._buffer_requests]
        # PyBuffers that are None are headers
        return [b for b in py_buffers if b is not None]

    @property
    def requests(self) -> tuple[UCXRequest, ...]:
        self._populate_requests()
        return self._requests

    def check_error(self) -> None:
        with nogil:
            self._ucxx_request_tag_multi.get().checkError()

    async def wait_yield(self) -> None:
        while True:
            if self.completed:
                for r in self._requests:
                    r.check_error()
                return
            await asyncio.sleep(0)

    async def wait(self) -> None:
        if self._enable_python_future:
            await self.future
        else:
            await self.wait_yield()


cdef void _am_receiver_callback(
    shared_ptr[Request] req, ucp_ep_h ep, void* args
) with gil:
    """Trampoline for AM receiver callbacks registered from Python.

    Runs on the UCXX progress thread with the GIL acquired; the Python
    callback must not block. `args` is a borrowed reference to the
    per-registration data dict kept alive by
    `UCXWorker._am_receiver_callbacks`.
    """
    cdef dict cb_data = <dict>args
    cdef UCXRequest request = UCXRequest(
        <uintptr_t><void*>&req, cb_data["enable_python_future"]
    )

    try:
        cb_data["cb_func"](request, int(<uintptr_t>ep))
    except Exception as e:
        logger.error(f"{type(e)} when calling AM receiver callback: {e}")


cdef shared_ptr[Buffer] _am_host_allocate(size_t size, ucp_ep_h ep, void* args) with gil:
    """Trampoline for the AM host allocator registered from Python.

    Runs on the UCXX progress thread with the GIL acquired; the Python
    callback must not block. `args` is a borrowed reference to the data dict
    kept alive by `UCXWorker._am_host_allocator_data`. Never propagates an
    exception and never returns null: any failure or a `None` from the
    callback falls back to a default internal host allocation, since the
    eager receive path treats a null buffer as a fatal `UCS_ERR_NO_MEMORY`.
    """
    cdef dict cb_data = <dict>args
    cdef Array arr

    try:
        obj = cb_data["cb_func"](size) if ep == NULL else cb_data["cb_func"](size, int(<uintptr_t>ep))
        if obj is not None:
            arr = Array(obj)
            if arr.cuda or arr.readonly or not arr._contiguous():
                raise ValueError(
                    "AM host allocator must return writable contiguous "
                    "host memory"
                )
            if arr.nbytes < size:
                raise ValueError(
                    f"AM host allocator returned {arr.nbytes} bytes, "
                    f"need {size}"
                )
            return _ucxx_make_external_buffer(
                <void*>arr.ptr, size, <PyObject*>obj
            )
    except Exception as e:
        logger.error(f"{type(e)} when calling AM host allocator: {e}")

    return _ucxx_make_default_host_buffer(size)


cdef shared_ptr[Buffer] _am_host_allocator(size_t size, void* args) with gil:
    """Trampoline for the AM host allocator registered without the endpoint."""
    return _am_host_allocate(size, NULL, args)


cdef shared_ptr[Buffer] _am_host_allocator_with_endpoint(
    size_t size, ucp_ep_h ep, void* args
) with gil:
    """Trampoline for the AM host allocator registered with the endpoint."""
    return _am_host_allocate(size, ep, args)


cdef void _endpoint_close_callback(ucs_status_t status, shared_ptr[void] args) with gil:
    """Callback function called when UCXEndpoint closes or errors"""
    cdef shared_ptr[uintptr_t] cb_data_ptr = static_pointer_cast[uintptr_t, void](args)
    cdef dict cb_data = <dict><void*>cb_data_ptr.get()[0]

    try:
        cb_data['cb_func'](
            *cb_data['cb_args'],
            **cb_data['cb_kwargs']
        )
    except Exception as e:
        logger.error(f"{type(e)} when calling endpoint close callback: {e}")


cdef class UCXEndpoint():
    def __init__(self) -> None:
        raise TypeError("UCXEndpoint cannot be instantiated directly.")

    def __dealloc__(self) -> None:
        self.remove_close_callback()

        with nogil:
            self._endpoint.reset()

    @classmethod
    def create(
            cls,
            UCXWorker worker,
            str ip_address,
            uint16_t port,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        cdef UCXEndpoint endpoint = UCXEndpoint.__new__(UCXEndpoint)
        cdef shared_ptr[Context] ucxx_context
        cdef string addr = ip_address.encode("utf-8")

        endpoint._enable_python_future = worker.enable_python_future

        with nogil:
            ucxx_context = dynamic_pointer_cast[Context, Component](
                worker._worker.get().getParent()
            )

            endpoint._context_feature_flags = ucxx_context.get().getFeatureFlags()
            endpoint._cuda_support = ucxx_context.get().hasCudaSupport()
            endpoint._endpoint = worker._worker.get().createEndpointFromHostname(
                addr, port, endpoint_error_handling
            )

        return endpoint

    @classmethod
    def create_from_conn_request(
            cls,
            UCXListener listener,
            uintptr_t conn_request,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        cdef UCXEndpoint endpoint = UCXEndpoint.__new__(UCXEndpoint)
        cdef shared_ptr[Context] ucxx_context
        cdef shared_ptr[Worker] ucxx_worker

        endpoint._enable_python_future = listener.enable_python_future

        with nogil:
            ucxx_worker = dynamic_pointer_cast[Worker, Component](
                listener._listener.get().getParent()
            )
            ucxx_context = dynamic_pointer_cast[Context, Component](
                ucxx_worker.get().getParent()
            )

            endpoint._context_feature_flags = ucxx_context.get().getFeatureFlags()
            endpoint._cuda_support = ucxx_context.get().hasCudaSupport()
            endpoint._endpoint = listener._listener.get().createEndpointFromConnRequest(
                <ucp_conn_request_h>conn_request, endpoint_error_handling
            )

        return endpoint

    @classmethod
    def create_from_worker_address_with_device(
            cls,
            UCXWorker worker,
            UCXAddress address,
            bint endpoint_error_handling,
            local_device,
            remote_device_index=None,
            local_device_index=None
    ) -> UCXEndpoint:
        """Create an endpoint pinned to one local device, or to one whole path.

        Separate from create_from_worker_address so the existing entry point,
        and the C++ symbol behind it, are left untouched. Passing both
        ``local_device_index`` and ``remote_device_index`` names the whole path
        and every lane is selected on that pair; passing neither names this end
        alone, by ``local_device``, and lane selection picks the peer's device
        as it always did. The remote index comes from
        ``UCXWorker.query_address_devices(address)`` over this same address and
        is valid for it alone.
        """
        cdef UCXEndpoint endpoint = UCXEndpoint.__new__(UCXEndpoint)
        cdef shared_ptr[Context] ucxx_context
        cdef shared_ptr[Address] ucxx_address = address._address
        # Encode before the nogil block, which must touch no Python objects.
        cdef string ucxx_local_device = (
            local_device.encode("utf-8") if local_device else b""
        )
        cdef bint on_path = (
            remote_device_index is not None and local_device_index is not None
        )
        cdef unsigned int ucxx_remote_index = (
            remote_device_index if remote_device_index is not None else 0
        )
        cdef unsigned int ucxx_local_index = (
            local_device_index if local_device_index is not None else 0
        )

        endpoint._enable_python_future = worker.enable_python_future

        with nogil:
            ucxx_context = dynamic_pointer_cast[Context, Component](
                worker._worker.get().getParent()
            )

            endpoint._context_feature_flags = ucxx_context.get().getFeatureFlags()
            endpoint._cuda_support = ucxx_context.get().hasCudaSupport()
            # Two C++ entry points, one per shape: a whole path, or this end
            # alone. There is none that takes half a path.
            if on_path:
                endpoint._endpoint = (
                    worker._worker.get().createEndpointFromWorkerAddressOnPath(
                        ucxx_address, endpoint_error_handling, ucxx_local_index,
                        ucxx_remote_index
                    )
                )
            else:
                endpoint._endpoint = (
                    worker._worker.get().createEndpointFromWorkerAddressWithDevice(
                        ucxx_address, endpoint_error_handling, ucxx_local_device
                    )
                )

        return endpoint

    @classmethod
    def create_from_worker_address_nb(
            cls,
            UCXWorker worker,
            UCXAddress address,
            bint endpoint_error_handling,
            local_device=None,
            local_device_index=None,
            remote_device_index=None
    ) -> UCXRequest:
        """Submit an endpoint creation to the worker without waiting for it.

        The non-blocking form of ``create_from_worker_address`` and
        ``create_from_worker_address_with_device``, with the same device arguments.
        Once the request completes without error, ``from_create_request`` returns
        the endpoint. Canceling it before the worker starts the creation completes
        it with ``UCXCanceledError`` and ``ucp_ep_create`` is never called.
        """
        cdef shared_ptr[RequestEndpointCreate] create_req
        cdef shared_ptr[Request] req
        cdef shared_ptr[Address] ucxx_address = address._address
        cdef bint enable_python_future = worker.enable_python_future
        # Encode before the nogil block, which must touch no Python objects.
        cdef string ucxx_local_device = (
            local_device.encode("utf-8") if local_device else b""
        )
        cdef bint on_path = (
            remote_device_index is not None and local_device_index is not None
        )
        cdef EndpointPath path
        if on_path:
            path.localDeviceIndex = local_device_index
            path.remoteDeviceIndex = remote_device_index

        with nogil:
            if on_path:
                create_req = createRequestEndpointCreate(
                    worker._worker, ucxx_address, endpoint_error_handling,
                    ucxx_local_device, path, enable_python_future
                )
            else:
                create_req = createRequestEndpointCreate(
                    worker._worker, ucxx_address, endpoint_error_handling,
                    ucxx_local_device, nullopt, enable_python_future
                )
            req = static_pointer_cast[Request, RequestEndpointCreate](create_req)

        return UCXRequest(<uintptr_t><void*>&req, enable_python_future)

    @classmethod
    def from_create_request(
            cls,
            UCXWorker worker,
            UCXRequest request
    ) -> UCXEndpoint:
        """The endpoint a ``create_from_worker_address_nb`` request created.

        Raises the request's error if it failed, and ``ValueError`` while it has
        not completed. ``request`` must come from ``create_from_worker_address_nb``
        on ``worker``.
        """
        cdef UCXEndpoint endpoint = UCXEndpoint.__new__(UCXEndpoint)
        cdef shared_ptr[Context] ucxx_context
        cdef shared_ptr[Endpoint] created

        if not request.completed:
            raise ValueError("The endpoint creation has not completed")
        request.check_error()

        endpoint._enable_python_future = worker.enable_python_future

        with nogil:
            created = static_pointer_cast[RequestEndpointCreate, Request](
                request._request
            ).get().getEndpoint()
            ucxx_context = dynamic_pointer_cast[Context, Component](
                worker._worker.get().getParent()
            )
            endpoint._context_feature_flags = ucxx_context.get().getFeatureFlags()
            endpoint._cuda_support = ucxx_context.get().hasCudaSupport()
            endpoint._endpoint = created

        return endpoint

    @classmethod
    def create_from_worker_address(
            cls,
            UCXWorker worker,
            UCXAddress address,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        cdef UCXEndpoint endpoint = UCXEndpoint.__new__(UCXEndpoint)
        cdef shared_ptr[Context] ucxx_context
        cdef shared_ptr[Address] ucxx_address = address._address

        endpoint._enable_python_future = worker.enable_python_future

        with nogil:
            ucxx_context = dynamic_pointer_cast[Context, Component](
                worker._worker.get().getParent()
            )

            endpoint._context_feature_flags = ucxx_context.get().getFeatureFlags()
            endpoint._cuda_support = ucxx_context.get().hasCudaSupport()
            endpoint._endpoint = worker._worker.get().createEndpointFromWorkerAddress(
                ucxx_address, endpoint_error_handling
            )

        return endpoint

    @property
    def handle(self) -> int:
        cdef ucp_ep_h handle

        with nogil:
            handle = self._endpoint.get().getHandle()

        return int(<uintptr_t>handle)

    @property
    def transports(self) -> list:
        """``(transport, device)`` for each lane this endpoint selected.

        What UCX chose, not what was asked for: an endpoint created with a
        a ``local_device`` or a path is only known to have honoured it
        by reading it back from here.
        """
        cdef vector[TransportEntry] entries

        with nogil:
            entries = self._endpoint.get().getTransports()

        return [
            (
                entries[i].transport.decode("utf-8"),
                entries[i].device.decode("utf-8"),
            )
            for i in range(entries.size())
        ]

    @property
    def ucxx_ptr(self) -> int:
        cdef Endpoint* endpoint

        with nogil:
            endpoint = self._endpoint.get()

        return int(<uintptr_t>endpoint)

    cdef shared_ptr[Endpoint] get_ucxx_shared_ptr(self) nogil:
        return self._endpoint

    @property
    def worker_handle(self) -> int:
        cdef ucp_worker_h handle

        with nogil:
            handle = self._endpoint.get().getWorker().get().getHandle()

        return int(<uintptr_t>handle)

    @property
    def ucxx_worker_ptr(self) -> int:
        cdef Worker* worker

        with nogil:
            worker = self._endpoint.get().getWorker().get()

        return int(<uintptr_t>worker)

    @property
    def alive(self) -> bool:
        cdef bint alive

        with nogil:
            alive = self._endpoint.get().isAlive()

        return alive

    def close(self) -> None:
        cdef shared_ptr[Request] req

        with nogil:
            req = self._endpoint.get().close(
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def close_blocking(self, uint64_t period=0, uint64_t max_attempts=1) -> None:
        cdef uint64_t c_period = period
        cdef uint64_t c_max_attempts = max_attempts

        with nogil:
            self._endpoint.get().closeBlocking(c_period, c_max_attempts)

    def am_probe(self) -> bool:
        cdef ucp_ep_h handle
        cdef shared_ptr[Worker] worker
        cdef bint ep_matched

        with nogil:
            handle = self._endpoint.get().getHandle()
            worker = self._endpoint.get().getWorker()
            ep_matched = worker.get().amProbe(handle)

        return ep_matched

    def am_send(self, Array arr, tuple receiver_callback_info=None) -> UCXRequest:
        """Send `arr` to the connected peer via an active message.

        Parameters
        ----------
        arr: Array
            The buffer to send.
        receiver_callback_info: tuple(str, int), optional
            `(owner, identifier)` of a receiver callback registered on the
            peer's worker via `UCXWorker.register_am_receiver_callback`. When
            given, the message is delivered to that callback (and only that
            callback — the peer's `am_recv()` will not match it). When
            `None`, the message matches the peer's `am_recv()` as before.
        """
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef bint cuda_array = arr.cuda
        cdef shared_ptr[Request] req
        cdef bytes owner_bytes
        cdef const char* owner_c_str
        cdef uint64_t cb_id
        cdef AmReceiverCallbackInfo* cb_info

        if not self._context_feature_flags & Feature.AM.value:
            raise ValueError("UCXContext must be created with `Feature.AM`")

        if receiver_callback_info is not None:
            owner, identifier = receiver_callback_info
            owner_bytes = owner.encode("utf-8")
            owner_c_str = owner_bytes
            cb_id = identifier
            # Heap-construct: no default constructor (see
            # register_am_receiver_callback).
            cb_info = new AmReceiverCallbackInfo(owner_c_str, cb_id)
            try:
                with nogil:
                    req = self._endpoint.get().amSend(
                        buf,
                        nbytes,
                        UCS_MEMORY_TYPE_CUDA if cuda_array else UCS_MEMORY_TYPE_HOST,
                        deref(cb_info),
                        self._enable_python_future
                    )
            finally:
                del cb_info
        else:
            with nogil:
                req = self._endpoint.get().amSend(
                    buf,
                    nbytes,
                    UCS_MEMORY_TYPE_CUDA if cuda_array else UCS_MEMORY_TYPE_HOST,
                    nullopt,
                    self._enable_python_future
                )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def mem_putv(
        self,
        buffers,
        lengths,
        remote_addrs,
        remote_keys,
        memory_type,
        memory_handles,
    ) -> UCXRequest:
        """Put span `i` from `buffers[i]` to `remote_addrs[i]` on the peer; one request for all.

        `remote_keys` is one `UCXRemoteKey` for every span, or a sequence with one per span.
        The request completes once every put and the endpoint flush after them have
        completed, so its future is set once. Every span needs its memory handle
        (`UCXMemoryHandle.handle`): UCX is never asked to detect the memory type.
        """
        cdef vector[const void*] c_buffers
        cdef vector[size_t] c_lengths
        cdef vector[uint64_t] c_remote_addrs
        cdef vector[shared_ptr[RemoteKey]] c_remote_keys
        cdef UCXRemoteKey remote_key
        cdef vector[ucp_mem_h] c_memory_handles
        cdef shared_ptr[Request] req
        cdef int memory_type_value = MemoryType(memory_type).value
        cdef ucs_memory_type_t c_memory_type = <ucs_memory_type_t>memory_type_value

        if not self._context_feature_flags & Feature.RMA.value:
            raise ValueError("UCXContext must be created with `Feature.RMA`")

        for buffer in buffers:
            c_buffers.push_back(<const void*><uintptr_t>buffer)
        for length in lengths:
            c_lengths.push_back(length)
        for remote_addr in remote_addrs:
            c_remote_addrs.push_back(remote_addr)
        if isinstance(remote_keys, UCXRemoteKey):
            remote_keys = [remote_keys] * c_remote_addrs.size()
        for remote_key in remote_keys:
            c_remote_keys.push_back(remote_key._remote_key)
        for memory_handle in memory_handles:
            c_memory_handles.push_back(<ucp_mem_h><uintptr_t>memory_handle)

        with nogil:
            req = static_pointer_cast[Request, RequestMemPutv](
                createRequestMemPutv(
                    self._endpoint,
                    move(c_buffers),
                    move(c_lengths),
                    move(c_remote_addrs),
                    move(c_remote_keys),
                    c_memory_type,
                    move(c_memory_handles),
                    self._enable_python_future,
                )
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def am_recv(self) -> UCXRequest:
        cdef shared_ptr[Request] req

        if not self._context_feature_flags & Feature.AM.value:
            raise ValueError("UCXContext must be created with `Feature.AM`")

        with nogil:
            req = self._endpoint.get().amRecv(self._enable_python_future)

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def stream_send(self, Array arr) -> UCXRequest:
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef shared_ptr[Request] req

        if not self._context_feature_flags & Feature.STREAM.value:
            raise ValueError("UCXContext must be created with `Feature.STREAM`")
        if arr.cuda and not self._cuda_support:
            raise ValueError(
                "UCX is not configured with CUDA support, please ensure that the "
                "available UCX on your environment is built against CUDA and that "
                "`cuda` or `cuda_copy` are present in `UCX_TLS` or that it is using "
                "the default `UCX_TLS=all`."
            )

        with nogil:
            req = self._endpoint.get().streamSend(
                buf,
                nbytes,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def stream_recv(self, Array arr) -> UCXRequest:
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef shared_ptr[Request] req

        if not self._context_feature_flags & Feature.STREAM.value:
            raise ValueError("UCXContext must be created with `Feature.STREAM`")
        if arr.cuda and not self._cuda_support:
            raise ValueError(
                "UCX is not configured with CUDA support, please ensure that the "
                "available UCX on your environment is built against CUDA and that "
                "`cuda` or `cuda_copy` are present in `UCX_TLS` or that it is using "
                "the default `UCX_TLS=all`."
            )

        with nogil:
            req = self._endpoint.get().streamRecv(
                buf,
                nbytes,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def tag_send(self, Array arr, UCXXTag tag) -> UCXRequest:
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef shared_ptr[Request] req
        cdef Tag cpp_tag = <Tag><size_t>tag.value

        if not self._context_feature_flags & Feature.TAG.value:
            raise ValueError("UCXContext must be created with `Feature.TAG`")
        if arr.cuda and not self._cuda_support:
            raise ValueError(
                "UCX is not configured with CUDA support, please ensure that the "
                "available UCX on your environment is built against CUDA and that "
                "`cuda` or `cuda_copy` are present in `UCX_TLS` or that it is using "
                "the default `UCX_TLS=all`."
            )

        with nogil:
            req = self._endpoint.get().tagSend(
                buf,
                nbytes,
                cpp_tag,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def tag_recv(
        self,
        Array arr,
        UCXXTag tag,
        UCXXTagMask tag_mask=UCXXTagMaskFull
    ) -> UCXRequest:
        cdef void* buf = <void*>arr.ptr
        cdef size_t nbytes = arr.nbytes
        cdef shared_ptr[Request] req
        cdef Tag cpp_tag = <Tag><size_t>tag.value
        cdef TagMask cpp_tag_mask = <TagMask><size_t>tag_mask.value

        if not self._context_feature_flags & Feature.TAG.value:
            raise ValueError("UCXContext must be created with `Feature.TAG`")
        if arr.cuda and not self._cuda_support:
            raise ValueError(
                "UCX is not configured with CUDA support, please ensure that the "
                "available UCX on your environment is built against CUDA and that "
                "`cuda` or `cuda_copy` are present in `UCX_TLS` or that it is using "
                "the default `UCX_TLS=all`."
            )

        with nogil:
            req = self._endpoint.get().tagRecv(
                buf,
                nbytes,
                cpp_tag,
                cpp_tag_mask,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def tag_recv_with_handle(
        self,
        Array arr,
        TagProbeResult probe_result
    ) -> UCXRequest:
        """Receive tag message using message handle obtained from tag_probe_with_handle.

        This is more efficient than regular tag_recv as it doesn't need to go through
        the message matching queue again.
        """
        cdef void* buf = <void*>arr.ptr
        cdef shared_ptr[Request] req
        cdef shared_ptr[Worker] worker

        if not self._context_feature_flags & Feature.TAG.value:
            raise ValueError("UCXContext must be created with `Feature.TAG`")

        if not probe_result.matched:
            raise ValueError("TagProbeResult must be matched")

        with nogil:
            worker = self._endpoint.get().getWorker()
            req = worker.get().tagRecvWithHandle(
                buf,
                probe_result._probe_info_ptr,
                self._enable_python_future
            )

        return UCXRequest(<uintptr_t><void*>&req, self._enable_python_future)

    def tag_send_multi(self, tuple arrays, UCXXTag tag) -> UCXBufferRequests:
        cdef vector[const void*] v_buffer
        cdef vector[size_t] v_size
        cdef vector[int] v_is_cuda
        cdef shared_ptr[Request] ucxx_buffer_requests
        cdef Tag cpp_tag = <Tag><size_t>tag.value

        for arr in arrays:
            if not isinstance(arr, Array):
                raise ValueError(
                    "All elements of the `arrays` should be of `Array` type"
                )
            if arr.cuda and not self._cuda_support:
                raise ValueError(
                    "UCX is not configured with CUDA support, please ensure that the "
                    "available UCX on your environment is built against CUDA and that "
                    "`cuda` or `cuda_copy` are present in `UCX_TLS` or that it is "
                    "using the default `UCX_TLS=all`."
                )

        for arr in arrays:
            v_buffer.push_back(<const void*><uintptr_t>arr.ptr)
            v_size.push_back(arr.nbytes)
            v_is_cuda.push_back(arr.cuda)

        with nogil:
            ucxx_buffer_requests = self._endpoint.get().tagMultiSend(
                v_buffer,
                v_size,
                v_is_cuda,
                cpp_tag,
                self._enable_python_future,
            )

        return UCXBufferRequests(
            <uintptr_t><void*>&ucxx_buffer_requests, self._enable_python_future,
        )

    def tag_recv_multi(
        self,
        UCXXTag tag,
        UCXXTagMask tag_mask = UCXXTagMaskFull,
    ) -> UCXBufferRequests:
        cdef shared_ptr[Request] ucxx_buffer_requests
        cdef Tag cpp_tag = <Tag><size_t>tag.value
        cdef TagMask cpp_tag_mask = <TagMask><size_t>tag_mask.value

        with nogil:
            ucxx_buffer_requests = self._endpoint.get().tagMultiRecv(
                cpp_tag, cpp_tag_mask, self._enable_python_future
            )

        return UCXBufferRequests(
            <uintptr_t><void*>&ucxx_buffer_requests, self._enable_python_future,
        )

    def raise_on_error(self) -> None:
        with nogil:
            self._endpoint.get().raiseOnError()

    def set_close_callback(
            self,
            cb_func,
            tuple cb_args=None,
            dict cb_kwargs=None
    ) -> None:
        if cb_args is None:
            cb_args = ()
        if cb_kwargs is None:
            cb_kwargs = {}

        self._close_cb_data = {
            "cb_func": cb_func,
            "cb_args": cb_args,
            "cb_kwargs": cb_kwargs,
        }
        self._close_cb_data_ptr = make_shared[uintptr_t](
            <uintptr_t><void*>self._close_cb_data
        )

        cdef function[void(ucs_status_t, shared_ptr[void])]* func_close_callback = (
            new function[void(ucs_status_t, shared_ptr[void])](_endpoint_close_callback)
        )
        with nogil:
            self._endpoint.get().setCloseCallback(
                deref(func_close_callback),
                static_pointer_cast[void, uintptr_t](self._close_cb_data_ptr)
            )
        del func_close_callback

    def remove_close_callback(self) -> None:
        cdef Endpoint* endpoint

        with nogil:
            # Unset close callback, in case the Endpoint error callback runs
            # after the Python object has been destroyed.
            # Cast explicitly to prevent Cython `Cannot assign type ...` errors.
            endpoint = self._endpoint.get()
            if endpoint != nullptr:
                endpoint.setCloseCallback(
                    <function[void (ucs_status_t, shared_ptr[void]) except *]>nullptr,
                    <shared_ptr[void]>nullptr,
                )


cdef void _listener_callback(ucp_conn_request_h conn_request, void *args) with gil:
    """Callback function used by UCXListener"""
    cdef dict cb_data = <dict> args

    try:
        cb_data['cb_func'](
            (
                cb_data['listener']().create_endpoint_from_conn_request(
                    int(<uintptr_t>conn_request), True
                ) if 'listener' in cb_data else
                int(<uintptr_t>conn_request)
            ),
            *cb_data['cb_args'],
            **cb_data['cb_kwargs']
        )
    except Exception as e:
        logger.error(f"{type(e)} when calling listener callback: {e}")


cdef class UCXMemoryHandle():
    """A UCP memory mapping (`ucp_mem_h`) of a buffer this process owns.

    Create it with `create`; the mapping is released when the last reference goes. Both
    call UCP, so where the context is not thread-safe, do both on the progress thread
    (`UCXWorker.run_on_progress_thread`).
    """
    def __init__(self) -> None:
        raise TypeError("UCXMemoryHandle cannot be instantiated directly; use `create`.")

    def __dealloc__(self) -> None:
        with nogil:
            self._memory_handle.reset()

    @staticmethod
    def create(UCXContext context, uintptr_t address, size_t length, memory_type):
        cdef UCXMemoryHandle memory_handle = UCXMemoryHandle.__new__(UCXMemoryHandle)
        cdef int memory_type_value = MemoryType(memory_type).value
        cdef ucs_memory_type_t c_memory_type = <ucs_memory_type_t>memory_type_value
        with nogil:
            memory_handle._memory_handle = createMemoryHandle(
                context._context, length, <void*>address, c_memory_type
            )
        return memory_handle

    @property
    def handle(self) -> int:
        """The `ucp_mem_h`, as `UCXEndpoint.mem_putv` takes it."""
        return <uintptr_t>self._memory_handle.get().getHandle()

    def remote_key(self) -> UCXRemoteKey:
        """The remote key a peer needs to write into this mapping."""
        cdef UCXRemoteKey remote_key = UCXRemoteKey.__new__(UCXRemoteKey)
        with nogil:
            remote_key._remote_key = createRemoteKeyFromMemoryHandle(self._memory_handle)
        return remote_key


cdef class UCXRemoteKey():
    """A remote key: packed on the side that mapped the memory, unpacked on an endpoint to it."""
    def __init__(self) -> None:
        raise TypeError("UCXRemoteKey cannot be instantiated directly.")

    def __dealloc__(self) -> None:
        with nogil:
            self._remote_key.reset()

    @staticmethod
    def from_serialized(UCXEndpoint endpoint, bytes data):
        """Unpack `data`, made by `serialize` on the peer, for puts on `endpoint`.

        Unpacking and the destruction on the last reference call UCP: where the context is
        not thread-safe, do both on the progress thread (`UCXWorker.run_on_progress_thread`).
        """
        cdef UCXRemoteKey remote_key = UCXRemoteKey.__new__(UCXRemoteKey)
        cdef string c_data = data
        with nogil:
            remote_key._remote_key = createRemoteKeyFromSerialized(endpoint._endpoint, c_data)
        return remote_key

    def serialize(self) -> bytes:
        cdef string data
        with nogil:
            data = self._remote_key.get().serialize()
        return data


cdef class UCXListener():
    def __init__(self) -> None:
        raise TypeError("UCXListener cannot be instantiated directly.")

    def __dealloc__(self) -> None:
        with nogil:
            self._listener.reset()

    @classmethod
    def create(
            cls,
            UCXWorker worker,
            uint16_t port,
            cb_func,
            tuple cb_args=None,
            dict cb_kwargs=None,
            bint deliver_endpoint=False,
    ) -> UCXListener:
        if cb_args is None:
            cb_args = ()
        if cb_kwargs is None:
            cb_kwargs = {}

        cdef UCXListener listener = UCXListener.__new__(UCXListener)
        cdef ucp_listener_conn_callback_t listener_cb = (
            <ucp_listener_conn_callback_t>_listener_callback
        )
        cdef dict cb_data = {
            "cb_func": cb_func,
            "cb_args": cb_args,
            "cb_kwargs": cb_kwargs,
        }
        if deliver_endpoint is True:
            cb_data["listener"] = weakref.ref(listener)

        listener._cb_data = cb_data
        listener._enable_python_future = worker.enable_python_future

        with nogil:
            listener._listener = worker._worker.get().createListener(
                port, listener_cb, <void*>listener._cb_data
            )

        return listener

    @property
    def ucxx_ptr(self) -> int:
        cdef Listener* listener

        with nogil:
            listener = self._listener.get()

        return int(<uintptr_t>listener)

    cdef shared_ptr[Listener] get_ucxx_shared_ptr(self) nogil:
        return self._listener

    @property
    def port(self) -> int:
        cdef uint16_t port

        with nogil:
            port = self._listener.get().getPort()

        return port

    @property
    def ip(self) -> str:
        cdef string ip

        with nogil:
            ip = self._listener.get().getIp()

        return ip.decode("utf-8")

    @property
    def enable_python_future(self) -> bool:
        return self._enable_python_future

    def create_endpoint_from_conn_request(
            self,
            uintptr_t conn_request,
            bint endpoint_error_handling
    ) -> UCXEndpoint:
        return UCXEndpoint.create_from_conn_request(
            self, conn_request, endpoint_error_handling,
        )


def get_current_options() -> dict:
    """
    Returns the current UCX options
    if UCX were to be initialized now.
    """
    return UCXConfig().config


def probe_ah(
    str device, int port, bytes local_gid, bytes remote_gid
) -> tuple[int, float]:
    cdef string c_device = device.encode()
    cdef string c_local_gid = local_gid
    cdef string c_remote_gid = remote_gid
    cdef AhProbeResult result
    with nogil:
        result = probeAddressHandle(c_device, port, c_local_gid, c_remote_gid)
    return (result.errnum, result.elapsedMs)


def get_ucx_version() -> tuple[int, int, int]:
    cdef unsigned int a, b, c
    ucp_get_version(&a, &b, &c)
    return (a, b, c)
