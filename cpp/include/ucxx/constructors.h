/**
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <ucxx/buffer.h>
#include <ucxx/component.h>
#include <ucxx/request_data.h>
#include <ucxx/typedefs.h>

namespace ucxx {

class Address;
class Context;
class Endpoint;
class Future;
class Listener;
class MemoryHandle;
class Notifier;
class RemoteKey;
class Request;
class RequestAm;
class RequestEndpointClose;
class RequestEndpointCreate;
class RequestFlush;
class RequestMem;
class RequestStream;
class RequestTag;
class RequestTagMulti;
class Worker;

// Components
[[nodiscard]] std::shared_ptr<Address> createAddressFromWorker(std::shared_ptr<Worker> worker);

[[nodiscard]] std::shared_ptr<Address> createAddressFromWorkerWithDevices(
  std::shared_ptr<Worker> worker, const std::vector<std::string>& deviceNames);

[[nodiscard]] std::shared_ptr<Address> createAddressFromString(std::string_view addressString);

[[nodiscard]] std::shared_ptr<Context> createContext(const ConfigMap ucxConfig,
                                                     const uint64_t featureFlags);

[[nodiscard]] std::shared_ptr<Endpoint> createEndpointFromHostname(std::shared_ptr<Worker> worker,
                                                                   std::string ipAddress,
                                                                   uint16_t port,
                                                                   bool endpointErrorHandling);

[[nodiscard]] std::shared_ptr<Endpoint> createEndpointFromConnRequest(
  std::shared_ptr<Listener> listener, ucp_conn_request_h connRequest, bool endpointErrorHandling);

[[nodiscard]] std::shared_ptr<Endpoint> createEndpointFromWorkerAddress(
  std::shared_ptr<Worker> worker, std::shared_ptr<Address> address, bool endpointErrorHandling);

/**
 * Like createEndpointFromWorkerAddress, but restricts the endpoint's lanes to one
 * local device (e.g. "mlx5_bond_0:1"). A separate entry point rather than extra
 * parameters on createEndpointFromWorkerAddress, so that symbol and its ABI stay
 * intact. The peer's device is left to lane selection; name both ends with
 * createEndpointFromWorkerAddressOnPath instead.
 */
[[nodiscard]] std::shared_ptr<Endpoint> createEndpointFromWorkerAddressWithDevice(
  std::shared_ptr<Worker> worker,
  std::shared_ptr<Address> address,
  bool endpointErrorHandling,
  const std::string& localDevice);

/**
 * Create an endpoint on one path: both ends, neither optional. Every lane is
 * selected on that pair and the creation fails where the pair affords none.
 * `localDeviceIndex` is a `DeviceAttr::index` from `Worker::queryDevices()`;
 * `remoteDeviceIndex` a `RemoteDeviceAttr::index` from
 * `Worker::queryAddressDevices(address)` over the same `address`.
 */
[[nodiscard]] std::shared_ptr<Endpoint> createEndpointFromWorkerAddressOnPath(
  std::shared_ptr<Worker> worker,
  std::shared_ptr<Address> address,
  bool endpointErrorHandling,
  unsigned localDeviceIndex,
  unsigned remoteDeviceIndex);

/**
 * One path, both ends: a `DeviceAttr::index` from `Worker::queryDevices()` and a
 * `RemoteDeviceAttr::index` from `Worker::queryAddressDevices()` over the address the
 * endpoint connects to.
 */
struct EndpointPath {
  unsigned localDeviceIndex;
  unsigned remoteDeviceIndex;
};

/**
 * Non-blocking counterpart of the three `createEndpointFromWorkerAddress*()`
 * functions; see `RequestEndpointCreate`.
 */
[[nodiscard]] std::shared_ptr<RequestEndpointCreate> createRequestEndpointCreate(
  std::shared_ptr<Worker> worker,
  std::shared_ptr<Address> address,
  bool endpointErrorHandling,
  std::string localDevice,
  std::optional<EndpointPath> path,
  const bool enablePythonFuture);

[[nodiscard]] std::shared_ptr<Listener> createListener(std::shared_ptr<Worker> worker,
                                                       uint16_t port,
                                                       ucp_listener_conn_callback_t callback,
                                                       void* callbackArgs);

[[nodiscard]] std::shared_ptr<Worker> createWorker(std::shared_ptr<Context> context,
                                                   const bool enableDelayedSubmission,
                                                   const bool enableFuture);

[[nodiscard]] std::shared_ptr<MemoryHandle> createMemoryHandle(
  std::shared_ptr<Context> context,
  const size_t size,
  void* buffer                       = nullptr,
  const ucs_memory_type_t memoryType = UCS_MEMORY_TYPE_HOST);

[[nodiscard]] std::shared_ptr<RemoteKey> createRemoteKeyFromMemoryHandle(
  std::shared_ptr<MemoryHandle> memoryHandle);

[[nodiscard]] std::shared_ptr<RemoteKey> createRemoteKeyFromSerialized(
  std::shared_ptr<Endpoint> endpoint, SerializedRemoteKey serializedRemoteKey);

// Transfers
[[nodiscard]] std::shared_ptr<RequestAm> createRequestAm(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::AmSend, data::AmReceive> requestData,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData);

[[nodiscard]] std::shared_ptr<RequestEndpointClose> createRequestEndpointClose(
  std::shared_ptr<Endpoint> endpoint,
  const data::EndpointClose requestData,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData);

[[nodiscard]] std::shared_ptr<RequestFlush> createRequestFlush(
  std::shared_ptr<Component> endpointOrWorker,
  const data::Flush requestData,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData);

[[nodiscard]] std::shared_ptr<RequestStream> createRequestStream(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::StreamSend, data::StreamReceive> requestData,
  const bool enablePythonFuture);

[[nodiscard]] std::shared_ptr<RequestTag> createRequestTag(
  std::shared_ptr<Component> endpointOrWorker,
  const std::variant<data::TagSend, data::TagReceive, data::TagReceiveWithHandle> requestData,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData);

[[nodiscard]] std::shared_ptr<RequestMem> createRequestMem(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::MemPut, data::MemGet> requestData,
  const bool enablePythonFuture,
  RequestCallbackUserFunction callbackFunction,
  RequestCallbackUserData callbackData);

[[nodiscard]] std::shared_ptr<RequestTagMulti> createRequestTagMulti(
  std::shared_ptr<Endpoint> endpoint,
  const std::variant<data::TagMultiSend, data::TagMultiReceive> requestData,
  const bool enablePythonFuture);

[[nodiscard]] std::shared_ptr<TagProbeInfo> createTagProbeInfo();

[[nodiscard]] std::shared_ptr<TagProbeInfo> createTagProbeInfo(const ucp_tag_recv_info_t& info,
                                                               ucp_tag_message_h handle);

}  // namespace ucxx
