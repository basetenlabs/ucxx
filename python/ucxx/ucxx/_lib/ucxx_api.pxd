# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: BSD-3-Clause


from posix cimport fcntl

from libc.stdint cimport int64_t, uint8_t, uint16_t, uint64_t, uintptr_t
from libcpp cimport bool as cpp_bool
from libcpp.functional cimport function
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.optional cimport nullopt_t, optional
from libcpp.pair cimport pair
from libcpp.string cimport string
from libcpp.string_view cimport string_view
from libcpp.unordered_map cimport unordered_map as cpp_unordered_map
from libcpp.vector cimport vector


cdef extern from "Python.h" nogil:
    ctypedef struct PyObject


cdef extern from "ucp/api/ucp.h" nogil:
    # Typedefs
    ctypedef uint8_t ucs_sys_device_t

    ctypedef struct ucp_config_t:
        pass

    ctypedef struct ucp_context:
        pass

    ctypedef ucp_context* ucp_context_h

    ctypedef struct ucp_worker:
        pass

    ctypedef ucp_worker* ucp_worker_h

    ctypedef struct ucp_ep:
        pass

    ctypedef ucp_ep* ucp_ep_h

    ctypedef struct ucp_mem:
        pass

    ctypedef ucp_mem* ucp_mem_h

    ctypedef ucp_conn_request* ucp_conn_request_h

    ctypedef struct ucp_conn_request:
        pass

    ctypedef void(*ucp_listener_conn_callback_t)(ucp_conn_request_h request, void *arg)

    ctypedef struct ucp_listener_conn_handler_t:
        ucp_listener_conn_callback_t cb
        void *arg

    ctypedef struct ucp_address_t:
        pass

    ctypedef uint64_t ucp_tag_t

    ctypedef struct ucp_tag_recv_info_t:
        pass

    ctypedef struct ucp_tag_message:
        pass

    ctypedef ucp_tag_message* ucp_tag_message_h

    ctypedef enum ucs_status_t:
        pass

    ctypedef enum ucs_memory_type_t:
        pass

    # Constants
    ucs_status_t UCS_OK
    ucs_status_t UCS_ERR_NO_ELEM
    ucs_status_t UCS_ERR_NOT_CONNECTED

    ucs_memory_type_t UCS_MEMORY_TYPE_HOST
    ucs_memory_type_t UCS_MEMORY_TYPE_CUDA

    int UCP_FEATURE_TAG
    int UCP_FEATURE_WAKEUP
    int UCP_FEATURE_STREAM
    int UCP_FEATURE_RMA
    int UCP_FEATURE_AMO32
    int UCP_FEATURE_AMO64
    int UCP_FEATURE_AM

    # Functions
    const char *ucs_status_string(ucs_status_t status)

    void ucp_get_version(unsigned * major_version,
                         unsigned *minor_version,
                         unsigned *release_number)


cdef extern from "<ucxx/python/exception.h>" namespace "ucxx::python" nogil:
    cdef PyObject* UCXXError

    cdef PyObject* UCXXNoMessageError
    cdef PyObject* UCXXNoResourceError
    cdef PyObject* UCXXIOError
    cdef PyObject* UCXXNoMemoryError
    cdef PyObject* UCXXInvalidParamError
    cdef PyObject* UCXXUnreachableError
    cdef PyObject* UCXXInvalidAddrError
    cdef PyObject* UCXXNotImplementedError
    cdef PyObject* UCXXMessageTruncatedError
    cdef PyObject* UCXXNoProgressError
    cdef PyObject* UCXXBufferTooSmallError
    cdef PyObject* UCXXNoElemError
    cdef PyObject* UCXXSomeConnectsFailedError
    cdef PyObject* UCXXNoDeviceError
    cdef PyObject* UCXXBusyError
    cdef PyObject* UCXXCanceledError
    cdef PyObject* UCXXShmemSegmentError
    cdef PyObject* UCXXAlreadyExistsError
    cdef PyObject* UCXXOutOfRangeError
    cdef PyObject* UCXXTimedOutError
    cdef PyObject* UCXXExceedsLimitError
    cdef PyObject* UCXXUnsupportedError
    cdef PyObject* UCXXRejectedError
    cdef PyObject* UCXXNotConnectedError
    cdef PyObject* UCXXConnectionResetError
    cdef PyObject* UCXXFirstLinkFailureError
    cdef PyObject* UCXXLastLinkFailureError
    cdef PyObject* UCXXFirstEndpointFailureError
    cdef PyObject* UCXXEndpointTimeoutError
    cdef PyObject* UCXXLastEndpointFailureError

    cdef PyObject* UCXXCloseError
    cdef PyObject* UCXXConfigError

    cdef void create_exceptions()
    cdef void raise_py_error()


cdef extern from "<ucxx/python/api.h>" namespace "ucxx::python" nogil:
    shared_ptr[Worker] createPythonWorker "ucxx::python::createWorker"(
        shared_ptr[Context] context,
        bint enableDelayedSubmission,
        bint enableFuture
    ) except +raise_py_error


cdef extern from "<ucxx/buffer.h>" namespace "ucxx" nogil:
    cdef enum class BufferType:
        Host
        CCCL
        External
        Invalid

    cdef cppclass Buffer:
        Buffer(const BufferType bufferType, const size_t size_t)
        BufferType getType()
        size_t getSize()
        void* data()

    cdef cppclass HostBuffer:
        HostBuffer(const size_t size_t)
        BufferType getType()
        size_t getSize()
        void* release() except +raise_py_error
        void* data() except +raise_py_error

cdef extern from "<ucxx/buffer.h>" namespace "ucxx" nogil:
    cdef cppclass CCCLBuffer:
        CCCLBuffer(const size_t size) except +raise_py_error
        BufferType getType()
        size_t getSize()
        void* data() except +raise_py_error

cdef extern from "<ucxx/notifier.h>" namespace "ucxx" nogil:
    cdef enum class RequestNotifierWaitState:
        Ready
        Timeout
        Shutdown


cdef extern from "<ucxx/api.h>" namespace "ucxx" nogil:
    cdef enum Tag:
        pass
    cdef enum TagMask:
        pass
    cdef cppclass TagRecvInfo:
        TagRecvInfo(const ucp_tag_recv_info_t&)
        const Tag senderTag
        const size_t length

    cdef cppclass TagProbeInfo:
        cpp_bool isMatched()
        TagRecvInfo& getInfo() except +
        ucp_tag_message_h getHandle() except +

    cdef cppclass AmReceiverCallbackInfo:
        # The C++ constructor takes (AmReceiverCallbackOwnerType, AmReceiverCallbackIdType);
        # `const char*` converts implicitly to the owner type (which validates length and
        # may throw), and the id type is a uint64_t typedef.
        AmReceiverCallbackInfo(const char* owner, uint64_t id) except +

    # `std::function<void(std::shared_ptr<Request>, ucp_ep_h)>`. Left opaque: Cython
    # cannot express the template arguments (same limitation as AmAllocatorType below);
    # instances are produced by the verbatim C++ helper in libucxx.pyx.
    cdef cppclass AmReceiverCallbackType:
        pass

    # Using function[Buffer] here doesn't seem possible due to Cython bugs/limitations.
    # The workaround is to use a raw C function pointer and let it be parsed by the
    # compiler.
    # See https://github.com/cython/cython/issues/2041 and
    # https://github.com/cython/cython/issues/3193
    ctypedef shared_ptr[Buffer] (*AmAllocatorType)(size_t)

    # The same C++ `ucxx::AmAllocatorType` (a std::function), left opaque so a
    # capturing allocator built by the verbatim helper in libucxx.pyx can be
    # passed where the raw-pointer typedef above cannot carry state.
    cdef cppclass AmAllocatorFunction "ucxx::AmAllocatorType":
        pass

    # `ucxx::AmAllocatorWithEndpointType`, opaque for the same reason.
    cdef cppclass AmAllocatorWithEndpointFunction "ucxx::AmAllocatorWithEndpointType":
        pass

    ctypedef cpp_unordered_map[string, string] ConfigMap

    cdef cppclass ContextBuilder "ucxx::experimental::ContextBuilder":
        ContextBuilder(uint64_t featureFlags) except +raise_py_error
        ContextBuilder& configMap(ConfigMap configMap) except +raise_py_error
        shared_ptr[Context] build() except +raise_py_error

    ContextBuilder createContext "ucxx::experimental::createContext"(
        uint64_t featureFlags
    ) except +raise_py_error

    shared_ptr[Address] createAddressFromWorker(shared_ptr[Worker] worker)
    shared_ptr[Address] createAddressFromString(string_view address_string)

    cdef cppclass Config:
        Config()
        Config(ConfigMap user_options) except +raise_py_error
        ConfigMap get() except +raise_py_error
        ucp_config_t* getHandle()

    cdef cppclass Component:
        shared_ptr[Component] getParent()

    cdef cppclass Context(Component):
        shared_ptr[Worker] createWorker(
            bint enableDelayedSubmission,
            bint enableFuture,
        ) except +raise_py_error
        ConfigMap getConfig() except +raise_py_error
        ucp_context_h getHandle()
        string getInfo() except +raise_py_error
        uint64_t getFeatureFlags()
        bint hasCudaSupport()

    cdef cppclass DeviceAttr:
        string name
        string transport
        unsigned int index
        ucs_sys_device_t sysDevice
        double bandwidth
        double latency
        double overhead
        unsigned int numPaths
        size_t segSize
        uint64_t capFlags

    cdef cppclass RemoteDeviceAttr:
        unsigned int index
        ucs_sys_device_t sysDevice
        unsigned int numPaths
        double bandwidth
        double latency
        double overhead
        size_t segSize
        uint64_t flags
        uint64_t reachableFromLocal
        vector[uint8_t] deviceAddress

    cdef cppclass TransportEntry:
        string transport
        string device

    cdef cppclass Worker(Component):
        ucp_worker_h getHandle()
        string getInfo() except +raise_py_error
        shared_ptr[Address] getAddress() except +raise_py_error
        shared_ptr[Address] getAddressWithDevices(
            const vector[string]& device_names
        ) except +raise_py_error
        vector[DeviceAttr] queryDevices() except +raise_py_error
        vector[RemoteDeviceAttr] queryAddressDevices(
            shared_ptr[Address] address
        ) except +raise_py_error
        vector[TransportEntry] queryEndpointTransports(
            uintptr_t ucp_endpoint_handle
        ) except +raise_py_error
        void excludeDevice(const string& device_name) except +raise_py_error
        shared_ptr[Endpoint] createEndpointFromHostname(
            string ip_address, uint16_t port, bint endpoint_error_handling
        ) except +raise_py_error
        shared_ptr[Endpoint] createEndpointFromWorkerAddress(
            shared_ptr[Address] address, bint endpoint_error_handling
        ) except +raise_py_error
        shared_ptr[Endpoint] createEndpointFromWorkerAddressWithDevice(
            shared_ptr[Address] address, bint endpoint_error_handling,
            const string& local_device
        ) except +raise_py_error
        shared_ptr[Endpoint] createEndpointFromWorkerAddressOnPath(
            shared_ptr[Address] address, bint endpoint_error_handling,
            unsigned int local_device_index, unsigned int remote_device_index
        ) except +raise_py_error
        shared_ptr[Listener] createListener(
            uint16_t port, ucp_listener_conn_callback_t callback, void *callback_args
        ) except +raise_py_error
        void initBlockingProgressMode() except +raise_py_error
        int getEpollFileDescriptor()
        bint arm() except +raise_py_error
        void progress()
        bint progressOnce()
        void progressWorkerEvent(int epoll_timeout)
        void startProgressThread(
            bint pollingMode, int epoll_timeout
        ) except +raise_py_error
        void stopProgressThread() except +raise_py_error
        size_t cancelInflightRequests(
            uint64_t period, uint64_t maxAttempts
        ) except +raise_py_error
        shared_ptr[TagProbeInfo] tagProbe(const Tag, const TagMask, bint remove) const
        void setProgressThreadStartCallback(
            function[void(void*)] callback, void* callbackArg
        )
        void stopRequestNotifierThread() except +raise_py_error
        RequestNotifierWaitState waitRequestNotifier(
            uint64_t periodNs
        ) except +raise_py_error
        void runRequestNotifier() except +raise_py_error
        void populateFuturesPool() except +raise_py_error
        void clearFuturesPool()
        shared_ptr[Request] tagRecv(
            void* buffer,
            size_t length,
            Tag tag,
            TagMask tag_mask,
            bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] tagRecvWithHandle(
            void* buffer,
            shared_ptr[TagProbeInfo] probe_info,
            bint enable_python_future
        ) except +raise_py_error
        bint isDelayedRequestSubmissionEnabled() const
        bint isFutureEnabled() const
        bint amProbe(ucp_ep_h) const
        void registerAmAllocator(
            ucs_memory_type_t memoryType, AmAllocatorType allocator
        )
        void registerAmAllocator(
            ucs_memory_type_t memoryType, AmAllocatorFunction allocator
        ) except +raise_py_error
        void registerAmAllocatorWithEndpoint(
            ucs_memory_type_t memoryType, AmAllocatorWithEndpointFunction allocator
        ) except +raise_py_error
        void registerAmReceiverCallback(
            AmReceiverCallbackInfo info, AmReceiverCallbackType callback
        ) except +raise_py_error
        BufferType getCudaBufferType() const

    cdef cppclass Endpoint(Component):
        ucp_ep_h getHandle()
        vector[TransportEntry] getTransports() except +raise_py_error
        shared_ptr[Request] close(
            bint enable_python_future
        ) except +raise_py_error
        void closeBlocking(uint64_t period, uint64_t maxAttempts)
        shared_ptr[Request] amSend(
            const void* const buffer,
            size_t length,
            ucs_memory_type_t memory_type,
            # Using `nullopt_t` is a workaround for Cython error
            # "Cannot assign type 'nullopt_t' to 'optional[AmReceiverCallbackInfo]'"
            nullopt_t receiver_callback_info,
            bint enable_python_future
        ) except +raise_py_error
        # Same C++ method as above: both `nullopt_t` and a bare
        # `AmReceiverCallbackInfo` convert implicitly to the
        # `optional[AmReceiverCallbackInfo]` parameter that Cython cannot spell.
        shared_ptr[Request] amSend(
            const void* const buffer,
            size_t length,
            ucs_memory_type_t memory_type,
            AmReceiverCallbackInfo receiver_callback_info,
            bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] amRecv(
            bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] streamSend(
            const void* const buffer, size_t length, bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] streamRecv(
            void* buffer, size_t length, bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] tagSend(
            const void* const buffer, size_t length, Tag tag, bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] tagRecv(
            void* buffer,
            size_t length,
            Tag tag,
            TagMask tag_mask,
            bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] tagMultiSend(
            const vector[const void*]& buffer,
            const vector[size_t]& length,
            const vector[int]& isCUDA,
            Tag tag,
            bint enable_python_future
        ) except +raise_py_error
        shared_ptr[Request] tagMultiRecv(
            Tag tag, TagMask tagMask, bint enable_python_future
        ) except +raise_py_error
        bint isAlive()
        void raiseOnError() except +raise_py_error
        void setCloseCallback(
            function[void(ucs_status_t, shared_ptr[void])] close_callback,
            shared_ptr[void] close_callback_arg
        ) except +raise_py_error
        shared_ptr[Worker] getWorker()

    cdef cppclass Listener(Component):
        shared_ptr[Endpoint] createEndpointFromConnRequest(
            ucp_conn_request_h conn_request, bint endpoint_error_handling
        ) except +raise_py_error
        uint16_t getPort()
        string getIp()

    cdef cppclass Address(Component):
        ucp_address_t* getHandle()
        size_t getLength()
        string_view getStringView()

    cdef cppclass Request(Component):
        cpp_bool isCompleted()
        ucs_status_t getStatus()
        void checkError() except +raise_py_error
        void* getFuture() except +raise_py_error
        shared_ptr[Buffer] getRecvBuffer() except +raise_py_error
        void cancel()


cdef extern from "<ucxx/memory_handle.h>" namespace "ucxx" nogil:
    cdef cppclass MemoryHandle(Component):
        ucp_mem_h getHandle()
        size_t getSize() const
        uint64_t getBaseAddress()


cdef extern from "<ucxx/remote_key.h>" namespace "ucxx" nogil:
    cdef cppclass RemoteKey(Component):
        string serialize() except +raise_py_error


cdef extern from "<ucxx/request_mem_putv.h>" namespace "ucxx" nogil:
    cdef cppclass RequestMemPutv(Request):
        pass

    shared_ptr[RequestMemPutv] createRequestMemPutv(
        shared_ptr[Endpoint] endpoint,
        vector[const void*] buffers,
        vector[size_t] lengths,
        vector[uint64_t] remote_addrs,
        vector[shared_ptr[RemoteKey]] remote_keys,
        ucs_memory_type_t memory_type,
        vector[ucp_mem_h] memory_handles,
        bint enable_python_future,
    ) except +raise_py_error


cdef extern from "<ucxx/request_endpoint_create.h>" namespace "ucxx" nogil:
    cdef cppclass EndpointPath:
        unsigned localDeviceIndex
        unsigned remoteDeviceIndex

    cdef cppclass RequestEndpointCreate(Request):
        shared_ptr[Endpoint] getEndpoint()

    # Two spellings of one C++ function: both `nullopt_t` and a bare
    # `EndpointPath` convert implicitly to its `optional[EndpointPath]`.
    shared_ptr[RequestEndpointCreate] createRequestEndpointCreate(
        shared_ptr[Worker] worker,
        shared_ptr[Address] address,
        bint endpoint_error_handling,
        string local_device,
        nullopt_t path,
        bint enable_python_future,
    ) except +raise_py_error
    shared_ptr[RequestEndpointCreate] createRequestEndpointCreate(
        shared_ptr[Worker] worker,
        shared_ptr[Address] address,
        bint endpoint_error_handling,
        string local_device,
        EndpointPath path,
        bint enable_python_future,
    ) except +raise_py_error


cdef extern from "<ucxx/constructors.h>" namespace "ucxx" nogil:
    shared_ptr[MemoryHandle] createMemoryHandle(
        shared_ptr[Context] context, size_t size, void* buffer, ucs_memory_type_t memory_type
    ) except +raise_py_error
    shared_ptr[RemoteKey] createRemoteKeyFromMemoryHandle(
        shared_ptr[MemoryHandle] memory_handle
    ) except +raise_py_error
    shared_ptr[RemoteKey] createRemoteKeyFromSerialized(
        shared_ptr[Endpoint] endpoint, string serialized_remote_key
    ) except +raise_py_error


cdef extern from "<ucxx/ah_probe.h>" namespace "ucxx" nogil:
    cdef cppclass AhProbeResult:
        int errnum
        double elapsedMs
    AhProbeResult probeAddressHandle(
        const string& device, int port, const string& localGid, const string& remoteGid
    )


cdef extern from "<ucxx/request_tag_multi.h>" namespace "ucxx" nogil:

    ctypedef struct BufferRequest:
        shared_ptr[Request] request
        shared_ptr[string] stringBuffer
        shared_ptr[Buffer] buffer

    ctypedef shared_ptr[BufferRequest] BufferRequestPtr

    ctypedef shared_ptr[RequestTagMulti] RequestTagMultiPtr

    cdef cppclass RequestTagMulti:
        vector[BufferRequestPtr] _bufferRequests
        bint _isFilled
        shared_ptr[Endpoint] _endpoint
        bint _send

        cpp_bool isCompleted()
        ucs_status_t getStatus()
        void checkError() except +raise_py_error
        void* getFuture() except +raise_py_error


cdef extern from "<ucxx/utils/python.h>" namespace "ucxx::utils" nogil:
    cpp_bool isPythonAvailable()
