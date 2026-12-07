/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <string>

namespace ucxx {

/**
 * @brief The outcome of building one RoCE address handle.
 */
struct AhProbeResult {
  // 0: built. ETIMEDOUT: the kernel could not resolve the peer.
  // Anything else: a failure on this side.
  int errnum{0};
  // `ibv_create_ah` alone, not the device open or the GID lookup.
  double elapsedMs{0.0};
};

/**
 * @brief Build and destroy one address handle from `device`:`port`.
 *
 * Sources from the GID-table entry whose 16 raw bytes are `localGid`,
 * the RoCE v2 one where the address appears at both versions, and aims
 * at `remoteGid`. Building the handle makes the kernel resolve
 * the peer's link-layer address in the netns of that entry's netdev, so
 * success is the reachability of the pair as the fabric routes it. A
 * peer that does not answer costs the kernel's resolution timeout,
 * about one second.
 *
 * Touches no UCX object and takes no lock: safe on any thread.
 * libibverbs is loaded with `dlopen` on first use; where it cannot be
 * loaded, every call returns ENOSYS.
 *
 * @param[in] device    RDMA device name, e.g. `mlx5_0`.
 * @param[in] port      port number on that device; 1-255, else EINVAL.
 * @param[in] localGid  raw GID of the source entry; 16 bytes, else EINVAL.
 * @param[in] remoteGid raw GID of the peer port; 16 bytes, else EINVAL.
 */
[[nodiscard]] AhProbeResult probeAddressHandle(const std::string& device,
                                               int port,
                                               const std::string& localGid,
                                               const std::string& remoteGid);

}  // namespace ucxx
