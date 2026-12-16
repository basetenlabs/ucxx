/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

#include <ucp/api/ucp.h>

#include <ucxx/address.h>
#include <ucxx/endpoint.h>
#include <ucxx/exception.h>
#include <ucxx/log.h>
#include <ucxx/request_endpoint_create.h>
#include <ucxx/worker.h>

namespace ucxx {

std::shared_ptr<RequestEndpointCreate> createRequestEndpointCreate(std::shared_ptr<Worker> worker,
                                                                   std::shared_ptr<Address> address,
                                                                   bool endpointErrorHandling,
                                                                   std::string localDevice,
                                                                   std::optional<EndpointPath> path,
                                                                   const bool enablePythonFuture)
{
  auto req =
    std::shared_ptr<RequestEndpointCreate>(new RequestEndpointCreate(worker,
                                                                     std::move(address),
                                                                     endpointErrorHandling,
                                                                     std::move(localDevice),
                                                                     std::move(path),
                                                                     enablePythonFuture));

  req->_worker->registerDelayedSubmission(
    req, std::bind(std::mem_fn(&Request::populateDelayedSubmission), req.get()));

  return req;
}

RequestEndpointCreate::RequestEndpointCreate(std::shared_ptr<Worker> worker,
                                             std::shared_ptr<Address> address,
                                             bool endpointErrorHandling,
                                             std::string localDevice,
                                             std::optional<EndpointPath> path,
                                             const bool enablePythonFuture)
  : Request(worker, std::monostate{}, "endpointCreate", enablePythonFuture),
    _address{std::move(address)},
    _localDevice{std::move(localDevice)},
    _path{std::move(path)}
{
  if (!_localDevice.empty() && _path)
    throw ucxx::Error("A local device name and a path are mutually exclusive");
  // Validates the address before anything is queued.
  std::ignore = Endpoint::workerAddressParams(_address, _localDevice, _path);

  _createdEndpoint = std::shared_ptr<Endpoint>(new Endpoint(worker, endpointErrorHandling));
}

void RequestEndpointCreate::cancel()
{
  State queued = State::Queued;
  if (!_state.compare_exchange_strong(queued, State::Cancelled)) return;

  ucxx_trace_req_f(_ownerString.c_str(), this, _request, _operationName.c_str(), "canceled");
  Request::callback(this, UCS_ERR_CANCELED);
}

void RequestEndpointCreate::populateDelayedSubmission()
{
  // A cancel that won has already completed the request.
  State queued = State::Queued;
  if (!_state.compare_exchange_strong(queued, State::Running)) return;

  auto params = Endpoint::workerAddressParams(_address, _localDevice, _path);
  Request::callback(this, _createdEndpoint->createHere(&params));
}

std::shared_ptr<Endpoint> RequestEndpointCreate::getEndpoint()
{
  return getStatus() == UCS_OK ? _createdEndpoint : nullptr;
}

}  // namespace ucxx
