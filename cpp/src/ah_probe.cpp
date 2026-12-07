/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// rules-file-ok: p22-int-types p9-includes
#include <dlfcn.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

#include <ucxx/ah_probe.h>

namespace ucxx {

static constexpr size_t kGidBytes = 16;

// libibverbs is opened with dlopen, so its header is not a build
// dependency. These mirror `ibv_global_route` and `ibv_ah_attr` field for
// field; `dgid` is a `union ibv_gid` there, whose two `__be64` set the
// 8-byte alignment.
struct IbvGlobalRoute {
  alignas(8) uint8_t dgid[kGidBytes];
  uint32_t flowLabel;
  uint8_t sgidIndex;
  uint8_t hopLimit;
  uint8_t trafficClass;
};

struct IbvAhAttr {
  IbvGlobalRoute grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t srcPathBits;
  uint8_t staticRate;
  uint8_t isGlobal;
  uint8_t portNum;
};

// The libibverbs entry points used here; all set, or the API is absent.
struct VerbsApi {
  void** (*getDeviceList)(int*);
  void (*freeDeviceList)(void**);
  const char* (*getDeviceName)(void*);
  void* (*openDevice)(void*);
  int (*closeDevice)(void*);
  int (*queryGid)(void*, uint8_t, int, uint8_t*);
  void* (*allocPd)(void*);
  int (*deallocPd)(void*);
  void* (*createAh)(void*, IbvAhAttr*);
  int (*destroyAh)(void*);
};

template <typename Fn>
static bool bindSymbol(void* handle, const char* name, Fn& fn)
{
  fn = reinterpret_cast<Fn>(dlsym(handle, name));
  return fn != nullptr;
}

// All null where libibverbs or one of its symbols is missing.
static VerbsApi openVerbs()
{
  VerbsApi api{};
  void* handle = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) return api;
  bool ok = bindSymbol(handle, "ibv_get_device_list", api.getDeviceList) &&
            bindSymbol(handle, "ibv_free_device_list", api.freeDeviceList) &&
            bindSymbol(handle, "ibv_get_device_name", api.getDeviceName) &&
            bindSymbol(handle, "ibv_open_device", api.openDevice) &&
            bindSymbol(handle, "ibv_close_device", api.closeDevice) &&
            bindSymbol(handle, "ibv_query_gid", api.queryGid) &&
            bindSymbol(handle, "ibv_alloc_pd", api.allocPd) &&
            bindSymbol(handle, "ibv_dealloc_pd", api.deallocPd) &&
            bindSymbol(handle, "ibv_create_ah", api.createAh) &&
            bindSymbol(handle, "ibv_destroy_ah", api.destroyAh);
  // The handle stays open for the process lifetime either way.
  return ok ? api : VerbsApi{};
}

// Null when libibverbs or one of its symbols is missing; decided once.
static const VerbsApi* verbsApi()
{
  static const VerbsApi api = openVerbs();
  return api.destroyAh != nullptr ? &api : nullptr;
}

static void* openDeviceByName(const VerbsApi& verbs,
                              const std::string& device)
{
  int count      = 0;
  void** devices = verbs.getDeviceList(&count);
  if (devices == nullptr) return nullptr;
  void* context = nullptr;
  for (int i = 0; i < count && context == nullptr; ++i) {
    if (device == verbs.getDeviceName(devices[i])) {
      context = verbs.openDevice(devices[i]);
    }
  }
  verbs.freeDeviceList(devices);
  return context;
}

// Read from sysfs: ibv_query_gid_ex carries the type but only newer rdma-core
// has it, and one missing symbol would turn the whole probe into ENOSYS.
static bool isRoceV2(const std::string& device, uint8_t port, int index)
{
  std::ifstream type("/sys/class/infiniband/" + device + "/ports/" +
                     std::to_string(port) + "/gid_attrs/types/" +
                     std::to_string(index));
  std::string line;
  std::getline(type, line);
  return line == "RoCE v2";
}

// The GID-table index holding `gid`, or -1. One address appears once per
// RoCE version; the v2 entry is the one UCX selects, so it wins. Where the
// type is unreadable the first match stands: a v1 handle resolves the peer
// the same way, as the lat runs before this preference showed.
static int findGidIndex(const VerbsApi& verbs,
                        void* context,
                        const std::string& device,
                        uint8_t port,
                        const std::string& gid)
{
  constexpr int kMaxGidTableLen = 256;
  alignas(8) uint8_t entry[kGidBytes];
  int first = -1;
  for (int index = 0; index < kMaxGidTableLen; ++index) {
    if (verbs.queryGid(context, port, index, entry) != 0) break;
    if (std::memcmp(entry, gid.data(), kGidBytes) != 0) continue;
    if (isRoceV2(device, port, index)) return index;
    if (first < 0) {
      first = index;
    }
  }
  return first;
}

static AhProbeResult createAndDestroyAh(const VerbsApi& verbs,
                             void* context,
                             uint8_t port,
                             int sgidIndex,
                             const std::string& remoteGid)
{
  // The UDP source-port base UCX puts in `dlid` for RoCE v2.
  constexpr uint16_t kRoceUdpSrcPortBase = 0xC000;
  constexpr uint8_t kRoceHopLimit        = 64;

  errno    = 0;
  void* pd = verbs.allocPd(context);
  if (pd == nullptr) return AhProbeResult{errno != 0 ? errno : ENOMEM, 0.0};

  IbvAhAttr attr{};
  std::memcpy(attr.grh.dgid, remoteGid.data(), kGidBytes);
  attr.grh.sgidIndex = static_cast<uint8_t>(sgidIndex);
  attr.grh.hopLimit  = kRoceHopLimit;
  attr.dlid          = kRoceUdpSrcPortBase;
  attr.isGlobal      = 1;
  attr.portNum       = port;

  errno = 0;
  std::chrono::steady_clock::time_point start =
    std::chrono::steady_clock::now();
  void* ah        = verbs.createAh(pd, &attr);
  int createErrno = errno;
  std::chrono::duration<double, std::milli> elapsed =
    std::chrono::steady_clock::now() - start;

  AhProbeResult result{0, elapsed.count()};
  if (ah == nullptr) {
    result.errnum = createErrno != 0 ? createErrno : EIO;
  } else {
    verbs.destroyAh(ah);
  }
  verbs.deallocPd(pd);
  return result;
}

AhProbeResult probeAddressHandle(const std::string& device,
                                 int port,
                                 const std::string& localGid,
                                 const std::string& remoteGid)
{
  if (port < 1 || port > UINT8_MAX) return AhProbeResult{EINVAL, 0.0};
  if (localGid.size() != kGidBytes) return AhProbeResult{EINVAL, 0.0};
  if (remoteGid.size() != kGidBytes) return AhProbeResult{EINVAL, 0.0};

  const VerbsApi* verbs = verbsApi();
  if (verbs == nullptr) return AhProbeResult{ENOSYS, 0.0};

  void* context = openDeviceByName(*verbs, device);
  if (context == nullptr) return AhProbeResult{ENODEV, 0.0};

  uint8_t portNum = static_cast<uint8_t>(port);
  int sgidIndex   = findGidIndex(*verbs, context, device, portNum, localGid);
  AhProbeResult result{ENOENT, 0.0};
  if (sgidIndex >= 0) {
    result = createAndDestroyAh(*verbs, context, portNum, sgidIndex, remoteGid);
  }
  verbs->closeDevice(context);
  return result;
}

}  // namespace ucxx
