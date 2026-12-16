/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <cstdlib>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <ucp/api/ucp_compat.h>
#include <ucs/type/status.h>
#include <utility>
#include <vector>

#include <ucp/api/ucp.h>

#include <ucxx/component.h>
#include <ucxx/endpoint.h>
#include <ucxx/exception.h>
#include <ucxx/experimental/request_am_builder.h>
#include <ucxx/experimental/request_flush_builder.h>
#include <ucxx/experimental/request_mem_builder.h>
#include <ucxx/experimental/request_stream_builder.h>
#include <ucxx/experimental/request_tag_builder.h>
#include <ucxx/experimental/request_tag_multi_builder.h>
#include <ucxx/listener.h>
#include <ucxx/remote_key.h>
#include <ucxx/request_am.h>
#include <ucxx/request_data.h>
#include <ucxx/request_endpoint_close.h>
#include <ucxx/request_flush.h>
#include <ucxx/request_mem.h>
#include <ucxx/request_stream.h>
#include <ucxx/request_tag.h>
#include <ucxx/request_tag_multi.h>
#include <ucxx/typedefs.h>
#include <ucxx/utils/callback_notifier.h>
#include <ucxx/utils/sockaddr.h>
#include <ucxx/utils/ucx.h>
#include <ucxx/worker.h>

namespace ucxx {

/**
 * Context passed to UCP endpoint error callback. Holds a weak_ptr to the endpoint
 * so the callback can safely check if the endpoint still exists (lock() before use).
 * If the endpoint was already destroyed, lock() returns null and we skip the callback body.
 *
 * The pointer we pass to UCP (err_handler.arg) is a heap-allocated EndpointErrorCallbackContext.
 * We only free it inside the callback when it runs. UCP is expected to invoke the error callback
 * when the endpoint is closed (e.g. ucp_ep_close_nbx) or when it errors; in those cases the
 * callback runs and we do not leak. If the callback is never invoked (e.g. process exit without
 * closing endpoints, or worker destroyed without closing), that allocation is intentionally not
 * freed because the callback may still run asynchronously after ~Endpoint() and would then
 * dereference a freed pointer, however, this likely indicates an implementation bug, since
 * ~Endpoint() ensures the underlying UCP endpoint is closed.
 */
struct EndpointErrorCallbackContext {
  std::weak_ptr<Endpoint> endpoint;

  explicit EndpointErrorCallbackContext(std::shared_ptr<Endpoint> ep) : endpoint(std::move(ep)) {}
};

/**
 * Select the UCP error handling mode for an error-handling-enabled endpoint.
 *
 * Defaults to `UCP_ERR_HANDLING_MODE_PEER` (a single lane/NIC failure fails the whole
 * endpoint). When `UCXX_ERROR_HANDLING_MODE=failover` is set in the environment,
 * worker-address endpoints instead use `UCP_ERR_HANDLING_MODE_FAILOVER`: on a lane
 * failure UCP runs `ucp_ep_failover_reconfig()`, reconfiguring the endpoint onto the
 * surviving NIC lanes and keeping it alive, so subsequent operations (e.g. `tagSend`)
 * transparently reroute around the dead NIC.
 *
 * The failover mode only applies to worker-address endpoints: UCX rejects it for
 * sockaddr / connection-request endpoints because those carry a connection-manager (CM)
 * lane, which failover reconfiguration does not support (see `ucp_ep_set_lanes_failed`
 * in UCX, guarded on `cm_lane == UCP_NULL_LANE`). Requesting failover for such an
 * endpoint silently falls back to peer mode here so behavior stays well-defined.
 */
static ucp_err_handling_mode_t endpointErrorHandlingMode(uint64_t fieldMask)
{
  static const bool failoverRequested = []() {
    const char* env      = std::getenv("UCXX_ERROR_HANDLING_MODE");
    const bool requested = env != nullptr && std::string(env) == "failover";
    if (requested)
      ucxx_info(
        "UCXX_ERROR_HANDLING_MODE=failover: worker-address endpoints will use "
        "UCP_ERR_HANDLING_MODE_FAILOVER (NIC/lane failover)");
    return requested;
  }();

  const bool isWorkerAddress =
    (fieldMask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS) &&
    !(fieldMask & (UCP_EP_PARAM_FIELD_SOCK_ADDR | UCP_EP_PARAM_FIELD_CONN_REQUEST));

  if (failoverRequested && isWorkerAddress) return UCP_ERR_HANDLING_MODE_FAILOVER;
  return UCP_ERR_HANDLING_MODE_PEER;
}

static std::shared_ptr<Worker> getWorker(std::shared_ptr<Component> workerOrListener)
{
  auto worker = std::dynamic_pointer_cast<Worker>(workerOrListener);
  if (worker == nullptr) {
    auto listener = std::dynamic_pointer_cast<Listener>(workerOrListener);
    if (listener == nullptr)
      throw std::invalid_argument(
        "Invalid object, it's not a shared_ptr to either ucxx::Worker nor ucxx::Listener");

    worker = std::static_pointer_cast<Worker>(listener->getParent());
  }
  return worker;
}

void endpointErrorCallback(void* arg, ucp_ep_h ep, ucs_status_t status)
{
  if (arg == nullptr) return;

  std::unique_ptr<EndpointErrorCallbackContext> ctx(
    static_cast<EndpointErrorCallbackContext*>(arg));
  auto endpoint = ctx->endpoint.lock();
  // Endpoint has been destroyed.
  if (!endpoint) return;

  // Endpoint is already closing.
  if (endpoint->_closing.exchange(true)) return;

  endpoint->_status = status;
  auto worker       = ::ucxx::getWorker(endpoint->_parent);
  worker->scheduleRequestCancel(endpoint->_inflightRequests->release());
  {
    std::lock_guard<std::mutex> lock(endpoint->_mutex);
    if (endpoint->_closeCallback) {
      ucxx_debug("ucxx::Endpoint::%s: %p, UCP handle: %p, calling user close callback",
                 __func__,
                 endpoint.get(),
                 ep);
      endpoint->_closeCallback(status, endpoint->_closeCallbackArg);
      endpoint->_closeCallback    = nullptr;
      endpoint->_closeCallbackArg = nullptr;
    }
  }

  // Connection reset and timeout often represent just a normal remote
  // endpoint disconnect, log only in debug mode.
  if (status == UCS_ERR_CONNECTION_RESET || status == UCS_ERR_ENDPOINT_TIMEOUT)
    ucxx_debug("ucxx::Endpoint::%s: %p, UCP handle: %p, error callback called with status %d: %s",
               __func__,
               endpoint.get(),
               ep,
               status,
               ucs_status_string(status));
  else
    ucxx_error("ucxx::Endpoint::%s: %p, UCP handle: %p, error callback called with status %d: %s",
               __func__,
               endpoint.get(),
               ep,
               status,
               ucs_status_string(status));
}

Endpoint::Endpoint(std::shared_ptr<Component> workerOrListener, bool endpointErrorHandling)
  : _endpointErrorHandling{endpointErrorHandling}
{
  auto worker = ::ucxx::getWorker(workerOrListener);

  if (worker == nullptr || worker->getHandle() == nullptr)
    throw ucxx::Error("Worker not initialized");

  setParent(workerOrListener);
}

void Endpoint::create(ucp_ep_params_t* params)
{
  auto worker = ::ucxx::getWorker(_parent);

  if (worker->isProgressThreadRunning()) {
    ucs_status_t status = UCS_INPROGRESS;

    size_t maxAttempts = 3;
    for (uint64_t i = 0; i < maxAttempts; ++i) {
      if (worker->registerGenericPre([this, &params, &status]() { status = createHere(params); },
                                     3000000000 /* 3s */))
        break;

      if (i == maxAttempts - 1) {
        status = UCS_ERR_TIMED_OUT;
        ucxx_error("Timeout waiting for ucp_ep_create, all attempts failed");
      } else {
        ucxx_warn("Timeout waiting for ucp_ep_create, retrying");
      }
    }
    utils::ucsErrorThrow(status);
  } else {
    utils::ucsErrorThrow(createHere(params));
  }

  ucxx_trace("ucxx::Endpoint created: %p, UCP handle: %p, parent: %p, endpointErrorHandling: %d",
             this,
             _handle,
             _parent.get(),
             _endpointErrorHandling);
}

ucs_status_t Endpoint::createHere(ucp_ep_params_t* params)
{
  if (_endpointErrorHandling) {
    params->err_mode       = endpointErrorHandlingMode(params->field_mask);
    params->err_handler.cb = endpointErrorCallback;
    params->err_handler.arg =
      new EndpointErrorCallbackContext(std::static_pointer_cast<Endpoint>(shared_from_this()));
  } else {
    params->err_mode        = UCP_ERR_HANDLING_MODE_NONE;
    params->err_handler.cb  = nullptr;
    params->err_handler.arg = nullptr;
  }

  auto status = ucp_ep_create(::ucxx::getWorker(_parent)->getHandle(), params, &_handle);
  // UCP never calls the error handler of an endpoint it did not create.
  if (status != UCS_OK) delete static_cast<EndpointErrorCallbackContext*>(params->err_handler.arg);
  return status;
}

ucp_ep_params_t Endpoint::workerAddressParams(const std::shared_ptr<Address>& address,
                                              const std::string& localDevice,
                                              const std::optional<EndpointPath>& path)
{
  if (address == nullptr || address->getHandle() == nullptr || address->getLength() == 0)
    throw ucxx::Error("Address not initialized");

  ucp_ep_params_t params = {.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS |
                                          UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                          UCP_EP_PARAM_FIELD_ERR_HANDLER,
                            .address = address->getHandle()};

  // Pin this endpoint's lanes to one local device when asked. UCX_NET_DEVICES
  // cannot express this: it is read once at context creation, so it constrains
  // every endpoint on the worker identically. Per-endpoint pinning is what lets
  // a caller attribute a transport failure to a specific NIC and rebuild on a
  // different one. An unknown device name makes ucp_ep_create fail rather than
  // silently pick another device.
  if (!localDevice.empty()) {
    params.field_mask |= UCP_EP_PARAM_FIELD_LOCAL_DEVICE;
    params.local_device = localDevice.c_str();
  }

  // Both ends in one field, because they are one decision: UCX selects every
  // lane on that pair and fails the creation where the pair affords none,
  // instead of choosing a device the caller did not name. `remoteDeviceIndex`
  // indexes the entries of the address in `params.address` and nothing else, so
  // an index from another address names a different device or none at all.
  if (path) {
    params.field_mask |= UCP_EP_PARAM_FIELD_PATH;
    params.path.local_dev_index  = path->localDeviceIndex;
    params.path.remote_dev_index = path->remoteDeviceIndex;
  }

  return params;
}

std::shared_ptr<Endpoint> createEndpointFromHostname(std::shared_ptr<Worker> worker,
                                                     std::string ipAddress,
                                                     uint16_t port,
                                                     bool endpointErrorHandling)
{
  if (worker == nullptr || worker->getHandle() == nullptr)
    throw ucxx::Error("Worker not initialized");

  ucp_ep_params_t params = {.field_mask = UCP_EP_PARAM_FIELD_FLAGS | UCP_EP_PARAM_FIELD_SOCK_ADDR |
                                          UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                          UCP_EP_PARAM_FIELD_ERR_HANDLER,
                            .flags = UCP_EP_PARAMS_FLAGS_CLIENT_SERVER};
  auto info              = ucxx::utils::get_addrinfo(ipAddress.c_str(), port);

  params.sockaddr.addrlen = info->ai_addrlen;
  params.sockaddr.addr    = info->ai_addr;

  auto ep = std::shared_ptr<Endpoint>(new Endpoint(worker, endpointErrorHandling));
  ep->create(&params);
  return ep;
}

std::shared_ptr<Endpoint> createEndpointFromConnRequest(std::shared_ptr<Listener> listener,
                                                        ucp_conn_request_h connRequest,
                                                        bool endpointErrorHandling)
{
  if (listener == nullptr || listener->getHandle() == nullptr)
    throw ucxx::Error("Worker not initialized");

  ucp_ep_params_t params = {
    .field_mask = UCP_EP_PARAM_FIELD_FLAGS | UCP_EP_PARAM_FIELD_CONN_REQUEST |
                  UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE | UCP_EP_PARAM_FIELD_ERR_HANDLER,
    .flags        = UCP_EP_PARAMS_FLAGS_NO_LOOPBACK,
    .conn_request = connRequest};

  auto ep = std::shared_ptr<Endpoint>(new Endpoint(listener, endpointErrorHandling));
  ep->create(&params);
  return ep;
}

std::shared_ptr<Endpoint> createEndpointFromWorkerAddressWithDevice(
  std::shared_ptr<Worker> worker,
  std::shared_ptr<Address> address,
  bool endpointErrorHandling,
  const std::string& localDevice)
{
  if (worker == nullptr || worker->getHandle() == nullptr)
    throw ucxx::Error("Worker not initialized");

  auto params = Endpoint::workerAddressParams(address, localDevice, std::nullopt);
  auto ep     = std::shared_ptr<Endpoint>(new Endpoint(worker, endpointErrorHandling));
  ep->create(&params);
  return ep;
}

std::shared_ptr<Endpoint> createEndpointFromWorkerAddressOnPath(
  std::shared_ptr<Worker> worker,
  std::shared_ptr<Address> address,
  bool endpointErrorHandling,
  unsigned localDeviceIndex,
  unsigned remoteDeviceIndex)
{
  if (worker == nullptr || worker->getHandle() == nullptr)
    throw ucxx::Error("Worker not initialized");

  auto params = Endpoint::workerAddressParams(
    address, std::string(), EndpointPath{localDeviceIndex, remoteDeviceIndex});
  auto ep = std::shared_ptr<Endpoint>(new Endpoint(worker, endpointErrorHandling));
  ep->create(&params);
  return ep;
}

std::shared_ptr<Endpoint> createEndpointFromWorkerAddress(std::shared_ptr<Worker> worker,
                                                          std::shared_ptr<Address> address,
                                                          bool endpointErrorHandling)
{
  // Kept as a distinct symbol on purpose: adding a parameter here -- even a
  // defaulted one -- changes the C++ mangled name and breaks every already-built
  // consumer of libucxx.so, including the installed Cython extension. A separate
  // entry point leaves the existing ABI untouched.
  return createEndpointFromWorkerAddressWithDevice(
    worker, address, endpointErrorHandling, std::string());
}

Endpoint::~Endpoint()
{
  closeBlocking(10000000000 /* 10s */);
  ucxx_trace("ucxx::Endpoint destroyed: %p, UCP handle: %p", this, _originalHandle);
}

std::shared_ptr<Request> Endpoint::close(const bool enablePythonFuture,
                                         EndpointCloseCallbackUserFunction callbackFunction,
                                         EndpointCloseCallbackUserData callbackData)
{
  return closeRequest(_endpointErrorHandling,
                      enablePythonFuture,
                      std::move(callbackFunction),
                      std::move(callbackData));
}

std::shared_ptr<RequestEndpointClose> Endpoint::closeRequest(
  const bool force,
  const bool enablePythonFuture,
  EndpointCloseCallbackUserFunction callbackFunction,
  EndpointCloseCallbackUserData callbackData)
{
  if (_closing.exchange(true) || _handle == nullptr) return nullptr;

  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());

  auto combineCallbacksFunction = [this, callbackFunction, callbackData](
                                    ucs_status_t status,
                                    EndpointCloseCallbackUserData /* callbackData */) {
    _status = status;
    if (callbackFunction) callbackFunction(status, callbackData);
    {
      std::lock_guard<std::mutex> lock(_mutex);
      if (_closeCallback) {
        _closeCallback(status, _closeCallbackArg);
        _closeCallback    = nullptr;
        _closeCallbackArg = nullptr;
      }
    }
  };

  auto req = createRequestEndpointClose(
    endpoint, data::EndpointClose(force), enablePythonFuture, combineCallbacksFunction, nullptr);
  std::ignore = registerInflightRequest(req);
  return req;
}

void Endpoint::closeBlocking(uint64_t period, uint64_t maxAttempts)
{
  if (_closing.exchange(true) || _handle == nullptr) return;

  size_t canceled = cancelInflightRequestsBlocking(3000000000 /* 3s */, 3);
  ucxx_debug("ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, canceled %lu requests",
             __func__,
             this,
             _handle,
             canceled);

  ucp_request_param_t param{};
  if (_endpointErrorHandling)
    param = {.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS, .flags = UCP_EP_CLOSE_FLAG_FORCE};

  auto worker             = ::ucxx::getWorker(_parent);
  ucs_status_ptr_t status = nullptr;
  bool closeComplete      = false;

  auto updateCloseStatus = [this, &closeComplete, &status]() {
    if (UCS_PTR_IS_PTR(status)) {
      ucs_status_t s;
      if ((s = ucp_request_check_status(status)) != UCS_INPROGRESS) {
        _status       = s;
        closeComplete = true;
      }
    } else {
      _status       = UCS_PTR_STATUS(status);
      closeComplete = true;
      if (_status != UCS_OK) {
        ucxx_error(
          "ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, Error while closing endpoint: %s",
          __func__,
          this,
          _handle,
          ucs_status_string(_status));
      }
    }
  };

  if (worker->isProgressThreadRunning()) {
    bool submitted = false;
    for (uint64_t i = 0; i < maxAttempts && !closeComplete; ++i) {
      if (!submitted) {
        if (!worker->registerGenericPre(
              [this, &status, &param, &updateCloseStatus]() {
                status = ucp_ep_close_nbx(_handle, &param);
                updateCloseStatus();
              },
              period))
          continue;
        submitted = true;
      }

      if (!closeComplete && !worker->registerGenericPost(updateCloseStatus, period)) continue;
    }

    if (!closeComplete) {
      _status = UCS_ERR_ENDPOINT_TIMEOUT;
      ucxx_debug(
        "ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, all attempts to close timed out",
        __func__,
        this,
        _handle);
    }
  } else {
    status = ucp_ep_close_nbx(_handle, &param);
    updateCloseStatus();
    if (UCS_PTR_IS_PTR(status)) {
      while (!closeComplete) {
        worker->progress();
        updateCloseStatus();
      }
    }
  }
  ucxx_trace("ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, closed", __func__, this, _handle);

  if (UCS_PTR_IS_PTR(status)) ucp_request_free(status);

  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_closeCallback) {
      ucxx_debug("ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, calling user close callback",
                 __func__,
                 this,
                 _handle);
      _closeCallback(_status, _closeCallbackArg);
      _closeCallback    = nullptr;
      _closeCallbackArg = nullptr;
    }
  }

  std::swap(_handle, _originalHandle);
}

ucp_ep_h Endpoint::getHandle() { return _handle; }

std::vector<TransportEntry> Endpoint::getTransports()
{
  return getWorker()->queryEndpointTransports(reinterpret_cast<uintptr_t>(_handle));
}

bool Endpoint::isAlive() const
{
  if (!_endpointErrorHandling) return true;

  return _status == UCS_INPROGRESS;
}

void Endpoint::raiseOnError()
{
  ucs_status_t status = _status;

  if (status == UCS_OK || status == UCS_INPROGRESS || !_endpointErrorHandling) return;

  std::string statusString{ucs_status_string(status)};
  std::stringstream errorMsgStream;
  errorMsgStream << "Endpoint " << std::hex << _handle << " error: " << statusString;

  utils::ucsErrorThrow(status, errorMsgStream.str());
}

void Endpoint::setCloseCallback(EndpointCloseCallbackUserFunction closeCallback,
                                EndpointCloseCallbackUserData closeCallbackArg)
{
  std::lock_guard<std::mutex> lock(_mutex);

  if (_closing.load() && closeCallback != nullptr && closeCallbackArg != nullptr)
    throw std::runtime_error("Endpoint is closing or has already closed.");

  _closeCallback    = closeCallback;
  _closeCallbackArg = closeCallbackArg;
}

std::shared_ptr<Request> Endpoint::registerInflightRequest(std::shared_ptr<Request> request)
{
  if (!request->isCompleted()) _inflightRequests->insert(request);

  /**
   * If the endpoint closed or errored while the request was being submitted, the error
   * handler may have been called already and we need to register any new requests for
   * cancelation, including the present one.
   */
  if (_status != UCS_INPROGRESS) {
    auto worker = ::ucxx::getWorker(_parent);
    worker->scheduleRequestCancel(_inflightRequests->release());
  }

  return request;
}

void Endpoint::removeInflightRequest(std::shared_ptr<Request> request)
{
  _inflightRequests->remove(request);
}

size_t Endpoint::cancelInflightRequests() { return _inflightRequests->cancelAll(); }

size_t Endpoint::cancelInflightRequestsBlocking(uint64_t period, uint64_t maxAttempts)
{
  auto worker     = ::ucxx::getWorker(_parent);
  size_t canceled = 0;

  if (std::this_thread::get_id() == worker->getProgressThreadId()) {
    canceled = _inflightRequests->cancelAll();
    for (uint64_t i = 0; i < maxAttempts && _inflightRequests->getCancelingSize() > 0; ++i)
      worker->progress();
  } else if (worker->isProgressThreadRunning()) {
    bool cancelSuccess = false;
    for (uint64_t i = 0; i < maxAttempts && !cancelSuccess; ++i) {
      if (!worker->registerGenericPre(
            [this, &canceled]() { canceled += _inflightRequests->cancelAll(); }, period))
        continue;

      if (!worker->registerGenericPost(
            [this, &cancelSuccess]() {
              cancelSuccess = _inflightRequests->getCancelingSize() == 0;
            },
            period))
        continue;
    }
    if (!cancelSuccess)
      ucxx_debug(
        "ucxx::Endpoint::%s, Endpoint: %p, UCP handle: %p, all attempts to "
        "cancel inflight requests failed",
        __func__,
        this,
        _handle);
  } else {
    canceled = _inflightRequests->cancelAll();
  }

  return canceled;
}

size_t Endpoint::getCancelingSize() const { return _inflightRequests->getCancelingSize(); }

std::shared_ptr<Request> Endpoint::amSend(
  const void* const buffer,
  const size_t length,
  const ucs_memory_type_t memoryType,
  const std::optional<AmReceiverCallbackInfo> receiverCallbackInfo,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData)
{
  auto params                 = AmSendParams{};
  params.memoryType           = memoryType;
  params.receiverCallbackInfo = receiverCallbackInfo;

  return amSend(buffer,
                length,
                params,
                enablePythonFuture,
                std::move(callbackFunction),
                std::move(callbackData));
}

experimental::RequestAmBuilder Endpoint::amSendBuilder(const void* const buffer,
                                                       const size_t length,
                                                       const ucs_memory_type_t memoryType)
{
  auto params       = AmSendParams{};
  params.memoryType = memoryType;

  return amSendBuilder(buffer, length, params);
}

std::shared_ptr<Request> Endpoint::amSend(const void* const buffer,
                                          const size_t length,
                                          const AmSendParams& params,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestAm(endpoint,
                                                 data::AmSend(buffer, length, params),
                                                 enablePythonFuture,
                                                 std::move(callbackFunction),
                                                 std::move(callbackData)));
}

experimental::RequestAmBuilder Endpoint::amSendBuilder(const void* const buffer,
                                                       const size_t length,
                                                       const AmSendParams& params)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestAmBuilder(std::move(endpoint), data::AmSend(buffer, length, params));
}

std::shared_ptr<Request> Endpoint::amSend(std::vector<ucp_dt_iov_t> iov,
                                          const AmSendParams& params,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestAm(endpoint,
                                                 data::AmSend(std::move(iov), params),
                                                 enablePythonFuture,
                                                 std::move(callbackFunction),
                                                 std::move(callbackData)));
}

experimental::RequestAmBuilder Endpoint::amSendBuilder(std::vector<ucp_dt_iov_t> iov,
                                                       const AmSendParams& params)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestAmBuilder(std::move(endpoint), data::AmSend(std::move(iov), params));
}

std::shared_ptr<Request> Endpoint::amRecv(const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestAm(endpoint,
                                                 data::AmReceive(),
                                                 enablePythonFuture,
                                                 std::move(callbackFunction),
                                                 std::move(callbackData)));
}

experimental::RequestAmBuilder Endpoint::amRecvBuilder()
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestAmBuilder(std::move(endpoint), data::AmReceive());
}

std::shared_ptr<Request> Endpoint::memGet(void* buffer,
                                          size_t length,
                                          uint64_t remoteAddr,
                                          ucp_rkey_h rkey,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestMem(endpoint,
                                                  data::MemGet(buffer, length, remoteAddr, rkey),
                                                  enablePythonFuture,
                                                  std::move(callbackFunction),
                                                  std::move(callbackData)));
}

experimental::RequestMemBuilder Endpoint::memGetBuilder(void* buffer,
                                                        size_t length,
                                                        uint64_t remoteAddr,
                                                        ucp_rkey_h rkey)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestMemBuilder(std::move(endpoint),
                                         data::MemGet(buffer, length, remoteAddr, rkey));
}

std::shared_ptr<Request> Endpoint::memGet(void* buffer,
                                          size_t length,
                                          std::shared_ptr<RemoteKey> remoteKey,
                                          uint64_t remoteAddressOffset,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  return memGet(buffer,
                length,
                remoteKey->getBaseAddress() + remoteAddressOffset,
                remoteKey->getHandle(),
                enablePythonFuture,
                std::move(callbackFunction),
                std::move(callbackData));
}

experimental::RequestMemBuilder Endpoint::memGetBuilder(void* buffer,
                                                        size_t length,
                                                        std::shared_ptr<RemoteKey> remoteKey)
{
  return memGetBuilder(buffer, length, remoteKey->getBaseAddress(), remoteKey->getHandle());
}

std::shared_ptr<Request> Endpoint::memPut(const void* const buffer,
                                          size_t length,
                                          uint64_t remoteAddr,
                                          ucp_rkey_h rkey,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestMem(endpoint,
                                                  data::MemPut(buffer, length, remoteAddr, rkey),
                                                  enablePythonFuture,
                                                  std::move(callbackFunction),
                                                  std::move(callbackData)));
}

experimental::RequestMemBuilder Endpoint::memPutBuilder(const void* const buffer,
                                                        size_t length,
                                                        uint64_t remoteAddr,
                                                        ucp_rkey_h rkey)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestMemBuilder(std::move(endpoint),
                                         data::MemPut(buffer, length, remoteAddr, rkey));
}

std::shared_ptr<Request> Endpoint::memPut(const void* const buffer,
                                          size_t length,
                                          std::shared_ptr<RemoteKey> remoteKey,
                                          uint64_t remoteAddressOffset,
                                          const bool enablePythonFuture,
                                          RequestCallbackUserFunction callbackFunction,
                                          RequestCallbackUserData callbackData)
{
  return memPut(buffer,
                length,
                remoteKey->getBaseAddress() + remoteAddressOffset,
                remoteKey->getHandle(),
                enablePythonFuture,
                std::move(callbackFunction),
                std::move(callbackData));
}

experimental::RequestMemBuilder Endpoint::memPutBuilder(const void* const buffer,
                                                        size_t length,
                                                        std::shared_ptr<RemoteKey> remoteKey)
{
  return memPutBuilder(buffer, length, remoteKey->getBaseAddress(), remoteKey->getHandle());
}

std::shared_ptr<Request> Endpoint::streamSend(const void* const buffer,
                                              size_t length,
                                              const bool enablePythonFuture)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(
    createRequestStream(endpoint, data::StreamSend(buffer, length), enablePythonFuture));
}

experimental::RequestStreamBuilder Endpoint::streamSendBuilder(const void* const buffer,
                                                               size_t length)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestStreamBuilder(std::move(endpoint), data::StreamSend(buffer, length));
}

std::shared_ptr<Request> Endpoint::streamRecv(void* buffer,
                                              size_t length,
                                              const bool enablePythonFuture)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(
    createRequestStream(endpoint, data::StreamReceive(buffer, length), enablePythonFuture));
}

experimental::RequestStreamBuilder Endpoint::streamRecvBuilder(void* buffer, size_t length)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestStreamBuilder(std::move(endpoint),
                                            data::StreamReceive(buffer, length));
}

std::shared_ptr<Request> Endpoint::tagSend(const void* const buffer,
                                           size_t length,
                                           Tag tag,
                                           const bool enablePythonFuture,
                                           RequestCallbackUserFunction callbackFunction,
                                           RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestTag(endpoint,
                                                  data::TagSend(buffer, length, tag),
                                                  enablePythonFuture,
                                                  std::move(callbackFunction),
                                                  std::move(callbackData)));
}

experimental::RequestTagBuilder Endpoint::tagSendBuilder(const void* const buffer,
                                                         size_t length,
                                                         Tag tag)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestTagBuilder(std::move(endpoint), data::TagSend(buffer, length, tag));
}

std::shared_ptr<Request> Endpoint::tagRecv(void* buffer,
                                           size_t length,
                                           Tag tag,
                                           TagMask tagMask,
                                           const bool enablePythonFuture,
                                           RequestCallbackUserFunction callbackFunction,
                                           RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestTag(endpoint,
                                                  data::TagReceive(buffer, length, tag, tagMask),
                                                  enablePythonFuture,
                                                  std::move(callbackFunction),
                                                  std::move(callbackData)));
}

experimental::RequestTagBuilder Endpoint::tagRecvBuilder(void* buffer,
                                                         size_t length,
                                                         Tag tag,
                                                         TagMask tagMask)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestTagBuilder(std::move(endpoint),
                                         data::TagReceive(buffer, length, tag, tagMask));
}

std::shared_ptr<Request> Endpoint::tagMultiSend(const std::vector<const void*>& buffer,
                                                const std::vector<size_t>& size,
                                                const std::vector<int>& isCUDA,
                                                const Tag tag,
                                                const bool enablePythonFuture)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestTagMulti(
    endpoint, data::TagMultiSend(buffer, size, isCUDA, tag), enablePythonFuture));
}

experimental::RequestTagMultiBuilder Endpoint::tagMultiSendBuilder(
  const std::vector<const void*>& buffer,
  const std::vector<size_t>& size,
  const std::vector<int>& isCUDA,
  const Tag tag)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestTagMultiBuilder(std::move(endpoint),
                                              data::TagMultiSend(buffer, size, isCUDA, tag));
}

std::shared_ptr<Request> Endpoint::tagMultiRecv(const Tag tag,
                                                const TagMask tagMask,
                                                const bool enablePythonFuture)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(
    createRequestTagMulti(endpoint, data::TagMultiReceive(tag, tagMask), enablePythonFuture));
}

experimental::RequestTagMultiBuilder Endpoint::tagMultiRecvBuilder(const Tag tag,
                                                                   const TagMask tagMask)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestTagMultiBuilder(std::move(endpoint),
                                              data::TagMultiReceive(tag, tagMask));
}

std::shared_ptr<Request> Endpoint::flush(const bool enablePythonFuture,
                                         RequestCallbackUserFunction callbackFunction,
                                         RequestCallbackUserData callbackData)
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return registerInflightRequest(createRequestFlush(endpoint,
                                                    data::Flush(),
                                                    enablePythonFuture,
                                                    std::move(callbackFunction),
                                                    std::move(callbackData)));
}

experimental::RequestFlushBuilder Endpoint::flushBuilder()
{
  auto endpoint = std::static_pointer_cast<Endpoint>(shared_from_this());
  return experimental::RequestFlushBuilder(std::move(endpoint), data::Flush());
}

std::shared_ptr<Worker> Endpoint::getWorker() { return ::ucxx::getWorker(_parent); }

}  // namespace ucxx
