/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include <atomic>
#include <memory>
#include <optional>
#include <string>

#include <ucp/api/ucp.h>

#include <ucxx/constructors.h>
#include <ucxx/request.h>
#include <ucxx/typedefs.h>

namespace ucxx {

class Address;
class Endpoint;
class Worker;

/**
 * @brief Create an endpoint from a worker address on the worker's progress thread.
 *
 * The non-blocking counterpart of `createEndpointFromWorkerAddress()`,
 * `createEndpointFromWorkerAddressWithDevice()` and
 * `createEndpointFromWorkerAddressOnPath()`. With delayed submission enabled the
 * creation runs on the thread progressing the worker and the caller awaits the request;
 * without it, as for every request, it runs in the calling thread before the factory
 * returns.
 */
class RequestEndpointCreate : public Request {
 private:
  enum class State {
    Queued,
    Running,
    Cancelled,
  };

  std::shared_ptr<Endpoint> _createdEndpoint{nullptr};  ///< `ucp_ep_h` set by populate
  std::shared_ptr<Address> _address{nullptr};
  std::string _localDevice{};
  std::optional<EndpointPath> _path{};
  std::atomic<State> _state{State::Queued};

  RequestEndpointCreate(std::shared_ptr<Worker> worker,
                        std::shared_ptr<Address> address,
                        bool endpointErrorHandling,
                        std::string localDevice,
                        std::optional<EndpointPath> path,
                        const bool enablePythonFuture);

 public:
  /**
   * @brief Submit the creation of an endpoint to `worker`.
   *
   * `localDevice` (by name) and `path` (by device indices) are mutually exclusive; with
   * neither, lane selection is unrestricted. The request completes with the status of
   * `ucp_ep_create`, or with `UCS_ERR_CANCELED` when `cancel()` ran first.
   *
   * @throws ucxx::Error  if `worker` or `address` is not initialized, or both
   *                      `localDevice` and `path` are given.
   */
  friend std::shared_ptr<RequestEndpointCreate> createRequestEndpointCreate(
    std::shared_ptr<Worker> worker,
    std::shared_ptr<Address> address,
    bool endpointErrorHandling,
    std::string localDevice,
    std::optional<EndpointPath> path,
    const bool enablePythonFuture);

  /**
   * @brief Withdraw a creation that has not started.
   *
   * The request then completes at once with `UCS_ERR_CANCELED`. A creation already
   * running is not interrupted and completes with its own status.
   */
  void cancel() override;

  void populateDelayedSubmission() override;

  /**
   * @brief The created endpoint, or `nullptr` until the request completes with `UCS_OK`.
   */
  [[nodiscard]] std::shared_ptr<Endpoint> getEndpoint();
};

}  // namespace ucxx
