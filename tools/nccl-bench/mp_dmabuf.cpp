// Memory sharing between two GPUs driven by two processes (one GPU each), the step the NCCL fork's DRM transport needs
// for programs with one process per GPU (PyTorch DDP, vLLM, mpirun). The prototype the fork's path for one process per GPU grew from.
//
// Two roles, two processes, no shared address space:
//   owner  (GPU A): owns the destination memory and checks every word with its own copy engine. Plays the NCCL
//                   receiver.
//   writer (GPU B): plays the NCCL sender.
// Modes (what the fork calls them):
//   push: the owner exports its memory as a dma-buf and sends the fd over a Unix socket (SCM_RIGHTS); the writer's
//         Vulkan imports it (through VRAMShare's nvidia-drm when A != B) and B's copy engine writes into A's memory,
//         then reads 4 bytes back (the fork's default `readback` ordering), then raises `tail` in shared host memory.
//   pull: the writer exports its own (filled) memory; the owner imports it and pulls with A's copy engine (the fork's
//         NCCL_VRAMSHARE_NOREAD path).
// The control block (tail: writer -> owner, head: owner -> writer) is a memfd mapped by both processes, also passed as
// an fd: no /dev/shm and no IPC namespace needed, only the socket. Round r: the writer waits head == r-1, moves a
// pattern unique to (round, word), raises tail = r; the owner waits tail == r, copies its memory out and checks
// every word, then sets head = r.
// Lifetime tests (push only):
//   --owner-exits-first: after the rounds the owner frees its memory, destroys its device and exits; the writer then
//                        writes once more into the imported memory (kept alive by the dma-buf) and must see no error.
//   --kill-writer:       the writer SIGKILLs itself with a large copy in flight; the owner must survive and its device
//                        must still work (fill, read back, check).
//
// Build:  g++ -O2 -std=c++17 mp_dmabuf.cpp -o mp_dmabuf -lvulkan   (or -l:libvulkan.so.1 -I<Vulkan-Headers>/include)
// Usage:  mp_dmabuf pair <A> <B> [MiB] [rounds] [push|pull] [--owner-exits-first|--kill-writer]
//           forks and execs the two roles itself (fresh processes: no Vulkan state crosses a fork)
//         mp_dmabuf owner  <A> <socket-name> [MiB] [rounds] [push|pull] [flags]   (start first)
//         mp_dmabuf writer <B> <socket-name> [flags]
//           two separate commands: other users, other containers (the socket is abstract: same network namespace)
//         mp_dmabuf inproc <A> <B> [MiB] [rounds] [push|pull]
//           the same two roles as two threads of one process (the fork's situation today), for comparison
// GPUs are numbered as nvidia-smi does (PCI bus order). A == B runs both processes on one GPU: it checks the
// cross-process plumbing (fd passing, import, ordering, lifetimes), not PCIe between two cards.
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define VK(x)                                                                                   \
  do {                                                                                          \
    VkResult r_ = (x);                                                                          \
    if (r_ != VK_SUCCESS) {                                                                     \
      fprintf(stderr, "[%s] %s:%d %s failed: VkResult %d\n", g_role, __FILE__, __LINE__, #x, (int)r_); \
      exit(2);                                                                                  \
    }                                                                                           \
  } while (0)

static thread_local const char* g_role = "?";

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------ Vulkan: one device, one copy queue
struct Gpu {
  VkInstance inst{};
  VkPhysicalDevice pd{};
  VkDevice dev{};
  VkQueue q{};
  uint32_t qf = UINT32_MAX;
  VkCommandPool pool{};
  std::string name, bus;
  uint8_t uuid[16]{};
  VkPhysicalDeviceMemoryProperties mp{};
  PFN_vkGetMemoryFdKHR getFd{};
  PFN_vkGetMemoryFdPropertiesKHR getFdProps{};
};

static void open_gpu(Gpu& g, int index) {
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_2;
  ai.pApplicationName = "mp_dmabuf";
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  VK(vkCreateInstance(&ici, nullptr, &g.inst));
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(g.inst, &n, nullptr);
  std::vector<VkPhysicalDevice> all(n);
  vkEnumeratePhysicalDevices(g.inst, &n, all.data());
  struct Cand {
    VkPhysicalDevice pd;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci;
  };
  std::vector<Cand> nv;
  for (auto pd : all) {
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &pci;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    if (p2.properties.vendorID == 0x10de) nv.push_back({pd, pci});
  }
  std::sort(nv.begin(), nv.end(), [](const Cand& a, const Cand& b) {
    if (a.pci.pciDomain != b.pci.pciDomain) return a.pci.pciDomain < b.pci.pciDomain;
    if (a.pci.pciBus != b.pci.pciBus) return a.pci.pciBus < b.pci.pciBus;
    if (a.pci.pciDevice != b.pci.pciDevice) return a.pci.pciDevice < b.pci.pciDevice;
    return a.pci.pciFunction < b.pci.pciFunction;
  });
  if (index < 0 || index >= (int)nv.size()) {
    fprintf(stderr, "[%s] GPU %d not found (%zu NVIDIA GPUs visible to Vulkan in this process)\n", g_role, index, nv.size());
    exit(2);
  }
  g.pd = nv[index].pd;
  VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &id;
  vkGetPhysicalDeviceProperties2(g.pd, &p2);
  g.name = p2.properties.deviceName;
  memcpy(g.uuid, id.deviceUUID, 16);
  char bus[32];
  snprintf(bus, sizeof bus, "%04x:%02x:%02x.%x", nv[index].pci.pciDomain, nv[index].pci.pciBus, nv[index].pci.pciDevice,
           nv[index].pci.pciFunction);
  g.bus = bus;
  vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mp);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, qfs.data());
  for (uint32_t i = 0; i < nq && g.qf == UINT32_MAX; i++)  // transfer-only: the copy engine, as the fork picks it
    if ((qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))
      g.qf = i;
  for (uint32_t i = 0; i < nq && g.qf == UINT32_MAX; i++)
    if (qfs[i].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) g.qf = i;
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = g.qf;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  const char* ext[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 2;
  dci.ppEnabledExtensionNames = ext;
  VK(vkCreateDevice(g.pd, &dci, nullptr, &g.dev));
  vkGetDeviceQueue(g.dev, g.qf, 0, &g.q);
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.queueFamilyIndex = g.qf;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VK(vkCreateCommandPool(g.dev, &cpi, nullptr, &g.pool));
  g.getFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g.dev, "vkGetMemoryFdKHR");
  g.getFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g.dev, "vkGetMemoryFdPropertiesKHR");
  printf("[%s] pid %d: GPU %d = %s (%s), copy queue family %u%s\n", g_role, (int)getpid(), index, g.name.c_str(),
         g.bus.c_str(), g.qf, (qfs[g.qf].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ? " (not transfer-only)" : "");
}

static void close_gpu(Gpu& g) {
  vkDeviceWaitIdle(g.dev);
  vkDestroyCommandPool(g.dev, g.pool, nullptr);
  vkDestroyDevice(g.dev, nullptr);
  vkDestroyInstance(g.inst, nullptr);
  g = Gpu{};
}

static uint32_t pick_type(const Gpu& g, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < g.mp.memoryTypeCount; i++) {
    auto f = g.mp.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (f & want) == want && !(f & avoid)) return i;
  }
  return UINT32_MAX;
}

struct Buf {
  VkBuffer b{};
  VkDeviceMemory m{};
  void* map = nullptr;
};

static VkBuffer make_buffer(Gpu& g, VkDeviceSize size, bool dmabuf) {
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.pNext = dmabuf ? &ext : nullptr;
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b;
  VK(vkCreateBuffer(g.dev, &bci, nullptr, &b));
  return b;
}

// Video memory (exportable as a dma-buf when `exportable`) or host-visible coherent memory (mapped).
static Buf alloc(Gpu& g, VkDeviceSize size, bool host, bool exportable) {
  Buf r;
  r.b = make_buffer(g, size, exportable);
  VkMemoryDedicatedRequirements dr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  req2.pNext = &dr;
  VkBufferMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2};
  ri.buffer = r.b;
  vkGetBufferMemoryRequirements2(g.dev, &ri, &req2);
  // Host memory the CPU reads must be cached: an uncached (write-combined) type reads at a few hundred MB/s, and the
  // first rig run spent minutes per 256 MiB check in it.
  const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t type = host ? pick_type(g, req2.memoryRequirements.memoryTypeBits, vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0)
                       : pick_type(g, req2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (host && type == UINT32_MAX) type = pick_type(g, req2.memoryRequirements.memoryTypeBits, vis, 0);
  if (type == UINT32_MAX) { fprintf(stderr, "[%s] no memory type\n", g_role); exit(2); }
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = r.b;
  if (dr.requiresDedicatedAllocation) exp.pNext = &ded;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = exportable ? &exp : nullptr;
  mai.allocationSize = req2.memoryRequirements.size;
  mai.memoryTypeIndex = type;
  VK(vkAllocateMemory(g.dev, &mai, nullptr, &r.m));
  VK(vkBindBufferMemory(g.dev, r.b, r.m, 0));
  if (host) VK(vkMapMemory(g.dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
  return r;
}

static void free_buf(Gpu& g, Buf& b) {
  if (b.map) vkUnmapMemory(g.dev, b.m);
  vkDestroyBuffer(g.dev, b.b, nullptr);
  vkFreeMemory(g.dev, b.m, nullptr);
  b = Buf{};
}

static int export_dmabuf(Gpu& g, const Buf& b) {
  VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gfi.memory = b.m;
  gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  VK(g.getFd(g.dev, &gfi, &fd));
  return fd;
}

// Imports a dma-buf received from the other process; the driver owns fd on success.
static bool import_dmabuf(Gpu& g, int fd, VkDeviceSize size, Buf& out) {
  VkMemoryFdPropertiesKHR fdp{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
  VK(g.getFdProps(g.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp));
  out.b = make_buffer(g, size, true);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g.dev, out.b, &req);
  uint32_t bits = req.memoryTypeBits & fdp.memoryTypeBits;
  printf("[%s] import: memory types allowed 0x%x (buffer 0x%x, dma-buf 0x%x)\n", g_role, bits, req.memoryTypeBits,
         fdp.memoryTypeBits);
  if (!bits) {
    printf("[%s] cannot import the other process's dma-buf: no common memory type (VRAMShare's nvidia-drm with "
           "peer_vidmem_dmabuf=1 loaded?)\n", g_role);
    close(fd);
    return false;
  }
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  imp.fd = fd;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.pNext = &imp;
  mai.allocationSize = req.size > size ? req.size : size;
  mai.memoryTypeIndex = (uint32_t)__builtin_ctz(bits);
  VkResult r = vkAllocateMemory(g.dev, &mai, nullptr, &out.m);
  if (r != VK_SUCCESS) {
    printf("[%s] cannot import the other process's dma-buf: VkResult %d\n", g_role, (int)r);
    close(fd);
    return false;
  }
  VK(vkBindBufferMemory(g.dev, out.b, out.m, 0));
  return true;
}

struct Cmd {  // one reusable command buffer and fence
  VkCommandBuffer cb{};
  VkFence f{};
};
static Cmd make_cmd(Gpu& g) {
  Cmd c;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = g.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VK(vkAllocateCommandBuffers(g.dev, &ai, &c.cb));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VK(vkCreateFence(g.dev, &fci, nullptr, &c.f));
  return c;
}
static void begin(Gpu& g, Cmd& c) {
  VK(vkResetCommandBuffer(c.cb, 0));
  VK(vkResetFences(g.dev, 1, &c.f));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(c.cb, &bi));
}
static void submit(Gpu& g, Cmd& c) {
  VK(vkEndCommandBuffer(c.cb));
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &c.cb;
  VK(vkQueueSubmit(g.q, 1, &si, c.f));
}
static VkResult wait(Gpu& g, Cmd& c) { return vkWaitForFences(g.dev, 1, &c.f, VK_TRUE, 20ull * 1000 * 1000 * 1000); }
static void barrier(VkCommandBuffer cb, VkAccessFlags dst, VkPipelineStageFlags stage) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = dst;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
static void copy(VkCommandBuffer cb, VkBuffer s, VkBuffer d, VkDeviceSize so, VkDeviceSize dof, VkDeviceSize n) {
  VkBufferCopy cp{so, dof, n};
  vkCmdCopyBuffer(cb, s, d, 1, &cp);
}

// ------------------------------------------------------------ the socket and the control block
struct Ctl {  // a memfd page mapped by both processes (the fork's ncclSendMem.head / ncclRecvMem.tail)
  volatile uint64_t tail;  // writer -> owner: round r has landed (push) or is posted in the writer's memory (pull)
  char pad0[56];
  volatile uint64_t head;  // owner -> writer: round r checked, the next may come
  char pad1[56];
  volatile uint64_t wrong;  // owner -> writer: wrong words so far
};

enum { MODE_PUSH = 1, MODE_PULL = 2 };
enum { F_OWNER_EXITS = 1, F_KILL_WRITER = 2 };
struct Hello {  // owner -> writer, with the fds (push: control memfd + the owner's dma-buf; pull: the memfd only)
  uint32_t magic, mode, rounds, flags;
  uint64_t bytes;
  uint32_t seed;
  uint8_t uuid[16];
  char name[64];
};
struct Reply {  // writer -> owner (pull: with the writer's dma-buf)
  uint32_t magic, ok;
  uint8_t uuid[16];
  char name[64];
};
static const uint32_t MAGIC = 0x4d50444d;  // "MDPM"

static sockaddr_un sock_addr(const char* name, socklen_t* len) {
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  a.sun_path[0] = 0;  // abstract (Linux): no file, scoped by the network namespace, as NCCL's default
  snprintf(a.sun_path + 1, sizeof a.sun_path - 1, "vramshare-mp-%s", name);
  *len = (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + strlen(a.sun_path + 1));
  return a;
}

static void send_msg(int s, const void* data, size_t n, const int* fds, int nfds) {
  iovec iov{(void*)data, n};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  char ctl[CMSG_SPACE(sizeof(int) * 4)];
  if (nfds) {
    memset(ctl, 0, sizeof ctl);
    m.msg_control = ctl;
    m.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;  // the kernel installs new descriptors for the same files in the receiver
    c->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
    memcpy(CMSG_DATA(c), fds, sizeof(int) * nfds);
  }
  if (sendmsg(s, &m, 0) != (ssize_t)n) { fprintf(stderr, "[%s] sendmsg: %s\n", g_role, strerror(errno)); exit(2); }
}

static int recv_msg(int s, void* data, size_t n, int* fds, int maxfds) {  // returns the number of fds; exits on EOF
  iovec iov{data, n};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  char ctl[CMSG_SPACE(sizeof(int) * 4)];
  m.msg_control = ctl;
  m.msg_controllen = sizeof ctl;
  ssize_t got = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
  if (got != (ssize_t)n) { fprintf(stderr, "[%s] recvmsg: got %zd of %zu bytes (%s)\n", g_role, got, n, strerror(errno)); exit(2); }
  int k = 0;
  for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      int cnt = (int)((c->cmsg_len - CMSG_LEN(0)) / sizeof(int));
      for (int i = 0; i < cnt; i++) {
        int fd;
        memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof fd);
        if (k < maxfds) fds[k++] = fd; else close(fd);
      }
    }
  return k;
}

static bool wait_for(volatile uint64_t* v, uint64_t want, double timeout_s) {
  double t0 = now_s();
  while (*v < want) {
    if (now_s() - t0 > timeout_s) return false;
    __builtin_ia32_pause();
  }
  __sync_synchronize();
  return true;
}

static inline uint32_t pat(uint32_t seed, uint64_t round, uint64_t i) {
  return (uint32_t)(i * 2654435761u) ^ (uint32_t)(round * 0x9E3779B9u) ^ seed;
}

static void fill_pattern(void* map, size_t words, uint32_t seed, uint64_t round) {
  uint32_t* w = (uint32_t*)map;
  for (size_t i = 0; i < words; i++) w[i] = pat(seed, round, i);
}

static size_t count_wrong(const void* map, size_t words, uint32_t seed, uint64_t round, size_t* first) {
  const uint32_t* w = (const uint32_t*)map;
  size_t bad = 0;
  for (size_t i = 0; i < words; i++)
    if (w[i] != pat(seed, round, i)) {
      if (!bad && first) *first = i;
      bad++;
    }
  return bad;
}

// ------------------------------------------------------------ owner (GPU A, the receiver)
static int run_owner(int gpu, const char* sock, uint64_t bytes, uint32_t rounds, int mode, uint32_t flags) {
  g_role = "owner";
  socklen_t alen;
  sockaddr_un addr = sock_addr(sock, &alen);
  int ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (ls < 0 || bind(ls, (sockaddr*)&addr, alen) != 0 || listen(ls, 1) != 0) {
    fprintf(stderr, "[owner] socket @vramshare-mp-%s: %s\n", sock, strerror(errno));
    return 2;
  }
  Gpu g;
  open_gpu(g, gpu);
  const size_t words = bytes / 4;
  Buf mine = alloc(g, bytes, false, mode == MODE_PUSH);  // push: exported; pull: the destination of A's own pulls
  Buf host = alloc(g, bytes, true, false);                // A's check reads its memory out through this
  Cmd cmd = make_cmd(g);
  begin(g, cmd);
  vkCmdFillBuffer(cmd.cb, mine.b, 0, bytes, 0);
  submit(g, cmd);
  VK(wait(g, cmd));

  int mfd = memfd_create("vramshare-mp-ctl", MFD_CLOEXEC);
  if (mfd < 0 || ftruncate(mfd, 4096) != 0) { fprintf(stderr, "[owner] memfd: %s\n", strerror(errno)); return 2; }
  Ctl* ctl = (Ctl*)mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
  memset((void*)ctl, 0, 4096);

  printf("[owner] waiting for the writer on @vramshare-mp-%s\n", sock);
  fflush(stdout);
  int s = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
  if (s < 0) { fprintf(stderr, "[owner] accept: %s\n", strerror(errno)); return 2; }
  ucred cr{};
  socklen_t crl = sizeof cr;
  getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &crl);
  printf("[owner] writer connected: pid %d, uid %d (mine %d)\n", (int)cr.pid, (int)cr.uid, (int)getuid());

  Hello h{};
  h.magic = MAGIC;
  h.mode = (uint32_t)mode;
  h.rounds = rounds;
  h.flags = flags;
  h.bytes = bytes;
  h.seed = 0x5d3a0000u ^ (uint32_t)getpid();
  memcpy(h.uuid, g.uuid, 16);
  snprintf(h.name, sizeof h.name, "%s %s", g.name.c_str(), g.bus.c_str());
  int fds[2] = {mfd, -1};
  int nfds = 1;
  if (mode == MODE_PUSH) {
    fds[1] = export_dmabuf(g, mine);
    nfds = 2;
  }
  send_msg(s, &h, sizeof h, fds, nfds);
  if (mode == MODE_PUSH) close(fds[1]);  // the writer holds its own reference now
  Reply rep{};
  int rfd[1] = {-1};
  int nr = recv_msg(s, &rep, sizeof rep, rfd, 1);
  if (rep.magic != MAGIC || !rep.ok) {
    printf("[owner] the writer could not set up (see its output)\nFAIL\n");
    return 1;
  }
  printf("[owner] writer: %s%s\n", rep.name, memcmp(rep.uuid, g.uuid, 16) == 0 ? " (the same GPU: plumbing only, no PCIe between cards)" : "");
  Buf theirs;
  if (mode == MODE_PULL) {
    if (nr != 1 || !import_dmabuf(g, rfd[0], bytes, theirs)) { printf("FAIL\n"); return 1; }
    printf("[owner] imported the writer's memory: A's copy engine pulls from it\n");
  }

  size_t wrongTotal = 0;
  double tCopy = 0;
  // --kill-writer: the writer's last round is the copy it dies in; only the rounds before it are checked
  const uint32_t checked = (flags & F_KILL_WRITER) ? rounds - 1 : rounds;
  for (uint32_t r = 1; r <= checked; r++) {
    if (!wait_for(&ctl->tail, r, 30)) { printf("[owner] round %u: the writer never raised tail\nFAIL\n", r); return 1; }
    begin(g, cmd);
    if (mode == MODE_PULL) {  // A's copy engine reads the writer's memory into its own (a read completes with its data)
      copy(cmd.cb, theirs.b, mine.b, 0, 0, bytes);
      barrier(cmd.cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    copy(cmd.cb, mine.b, host.b, 0, 0, bytes);
    barrier(cmd.cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    double t0 = now_s();
    submit(g, cmd);
    VK(wait(g, cmd));
    tCopy += now_s() - t0;
    size_t first = 0;
    size_t bad = count_wrong(host.map, words, h.seed, r, &first);
    if (bad) {
      printf("[owner] round %u: %zu of %zu words wrong (first at word %zu: 0x%08x, expected 0x%08x)\n", r, bad, words,
             first, ((uint32_t*)host.map)[first], pat(h.seed, r, first));
    }
    wrongTotal += bad;
    ctl->wrong = wrongTotal;
    __sync_synchronize();
    ctl->head = r;
  }
  printf("[owner] %u rounds x %zu words checked: %zu wrong\n", checked, words, wrongTotal);
  if (mode == MODE_PULL)
    printf("[owner] pull speed (A's copy engine, the writer's memory -> A's, plus A's own read-out): %.2f GB/s\n",
           checked * (double)bytes / tCopy / 1e9);
  int rc = wrongTotal ? 1 : 0;

  if (flags & F_OWNER_EXITS) {  // free everything and exit while the writer still holds its import
    free_buf(g, mine);
    free_buf(g, host);
    close_gpu(g);
    printf("[owner] freed my memory, destroyed my device, exiting (the writer writes once more into its import)\n");
    fflush(stdout);
    _exit(rc);
  }
  if (flags & F_KILL_WRITER) {  // the writer SIGKILLs itself with a copy in flight; then A's device must still work
    char eof;
    ssize_t n = recv(s, &eof, 1, 0);
    // The socket closes when the writer's files are released, not necessarily after its GPU work was torn down: give
    // a copy still in flight time to end before writing the same memory.
    usleep(500 * 1000);
    printf("[owner] writer gone (recv %zd); checking that my device still works\n", n);
    for (uint32_t pass = 0; pass < 2; pass++) {
      uint32_t v = 0xa5a50000u | pass;
      begin(g, cmd);
      vkCmdFillBuffer(cmd.cb, mine.b, 0, bytes, v);
      barrier(cmd.cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      copy(cmd.cb, mine.b, host.b, 0, 0, bytes);
      barrier(cmd.cb, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);
      submit(g, cmd);
      VkResult wr = wait(g, cmd);
      size_t bad = 0;
      for (size_t i = 0; i < words; i++) bad += ((uint32_t*)host.map)[i] != v;
      printf("[owner] after the writer's death, pass %u: fence %d, %zu wrong\n", pass, (int)wr, bad);
      if (wr != VK_SUCCESS || bad) rc = 1;
    }
  }
  if (mode == MODE_PULL) free_buf(g, theirs);
  free_buf(g, mine);
  free_buf(g, host);
  close_gpu(g);
  close(s);
  close(ls);
  printf(rc ? "FAIL\n" : "PASS\n");
  return rc;
}

// ------------------------------------------------------------ writer (GPU B, the sender)
static int run_writer(int gpu, const char* sock) {
  g_role = "writer";
  socklen_t alen;
  sockaddr_un addr = sock_addr(sock, &alen);
  int s = -1;
  for (int i = 0; i < 200; i++) {  // the owner may still be starting
    s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (connect(s, (sockaddr*)&addr, alen) == 0) break;
    close(s);
    s = -1;
    usleep(50 * 1000);
  }
  if (s < 0) { fprintf(stderr, "[writer] cannot reach @vramshare-mp-%s\n", sock); return 2; }
  Gpu g;
  open_gpu(g, gpu);
  Hello h{};
  int fds[2] = {-1, -1};
  int nf = recv_msg(s, &h, sizeof h, fds, 2);
  if (h.magic != MAGIC || nf < 1) { fprintf(stderr, "[writer] bad hello\n"); return 2; }
  printf("[writer] owner: %s, %s, %llu MiB x %u rounds\n", h.name, h.mode == MODE_PUSH ? "push" : "pull",
         (unsigned long long)(h.bytes >> 20), h.rounds);
  Ctl* ctl = (Ctl*)mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fds[0], 0);
  close(fds[0]);
  const uint64_t bytes = h.bytes;
  const size_t words = bytes / 4;
  Reply rep{};
  rep.magic = MAGIC;
  memcpy(rep.uuid, g.uuid, 16);
  snprintf(rep.name, sizeof rep.name, "%s %s", g.name.c_str(), g.bus.c_str());

  Buf dst;                                                      // push: the owner's memory, imported
  Buf src = alloc(g, bytes, false, h.mode == MODE_PULL);        // B's own video memory (pull: exported)
  Buf stage = alloc(g, bytes, true, false);                     // the pattern comes in through here
  Buf scratch = alloc(g, 256, false, false);                    // the read-back lands here
  if (h.mode == MODE_PUSH) {
    if (nf != 2 || !import_dmabuf(g, fds[1], bytes, dst)) {
      rep.ok = 0;
      send_msg(s, &rep, sizeof rep, nullptr, 0);
      printf("FAIL\n");
      return 1;
    }
    printf("[writer] imported the owner's memory: B's copy engine writes into it, then reads 4 bytes back\n");
    rep.ok = 1;
    send_msg(s, &rep, sizeof rep, nullptr, 0);
  } else {
    rep.ok = 1;
    int efd = export_dmabuf(g, src);
    send_msg(s, &rep, sizeof rep, &efd, 1);
    close(efd);
  }

  Cmd cmd = make_cmd(g);
  double tCopy = 0;
  for (uint32_t r = 1; r <= h.rounds; r++) {
    if (!wait_for(&ctl->head, r - 1, 30)) { printf("[writer] round %u: the owner never released the buffer\nFAIL\n", r); return 1; }
    fill_pattern(stage.map, words, h.seed, r);
    begin(g, cmd);  // stage -> B's video memory (local), not timed
    copy(cmd.cb, stage.b, src.b, 0, 0, bytes);
    barrier(cmd.cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    submit(g, cmd);
    VK(wait(g, cmd));
    if (h.mode == MODE_PUSH) {
      begin(g, cmd);  // the step across, as the fork's copierSubmit records it (readback ordering)
      copy(cmd.cb, src.b, dst.b, 0, 0, bytes);
      barrier(cmd.cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      copy(cmd.cb, dst.b, scratch.b, bytes - 4, 0, 4);  // a PCIe read does not pass the writes before it
      double t0 = now_s();
      submit(g, cmd);
      if (r == h.rounds && (h.flags & F_KILL_WRITER)) {
        printf("[writer] SIGKILL to myself with the last copy in flight\n");
        fflush(stdout);
        raise(SIGKILL);
      }
      VK(wait(g, cmd));
      tCopy += now_s() - t0;
    }
    __sync_synchronize();
    ctl->tail = r;  // push: the data is in the owner's memory; pull: it is in mine, come and get it
  }
  if (!wait_for(&ctl->head, h.rounds, 60)) { printf("[writer] the owner never finished checking\nFAIL\n"); return 1; }
  if (h.mode == MODE_PUSH)
    printf("[writer] push speed (B's copy engine into the owner's memory, with the read-back): %.2f GB/s\n",
           h.rounds * (double)bytes / tCopy / 1e9);
  int rc = ctl->wrong ? 1 : 0;

  if (h.flags & F_OWNER_EXITS) {
    char eof;
    ssize_t n = recv(s, &eof, 1, 0);  // EOF once the owner has exited
    usleep(200 * 1000);
    printf("[writer] owner gone (recv %zd); writing once more into the imported memory\n", n);
    begin(g, cmd);
    copy(cmd.cb, src.b, dst.b, 0, 0, bytes);
    barrier(cmd.cb, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    copy(cmd.cb, dst.b, scratch.b, bytes - 4, 0, 4);
    submit(g, cmd);
    VkResult wr = wait(g, cmd);
    printf("[writer] copy into the import after the owner's exit: fence VkResult %d%s\n", (int)wr,
           wr == VK_SUCCESS ? " (the dma-buf kept the memory alive)" : "");
    if (wr != VK_SUCCESS) rc = 1;
  }
  if (h.mode == MODE_PUSH) free_buf(g, dst);
  free_buf(g, src);
  free_buf(g, stage);
  free_buf(g, scratch);
  close_gpu(g);
  close(s);
  printf(rc ? "FAIL\n" : "PASS\n");
  return rc;
}

static uint32_t parse_flags(int argc, char** argv, int from) {
  uint32_t f = 0;
  for (int i = from; i < argc; i++) {
    if (!strcmp(argv[i], "--owner-exits-first")) f |= F_OWNER_EXITS;
    if (!strcmp(argv[i], "--kill-writer")) f |= F_KILL_WRITER;
  }
  return f;
}

static int usage() {
  fprintf(stderr,
          "usage: mp_dmabuf pair <A> <B> [MiB] [rounds] [push|pull] [--owner-exits-first|--kill-writer]\n"
          "       mp_dmabuf owner <A> <socket-name> [MiB] [rounds] [push|pull] [flags]\n"
          "       mp_dmabuf writer <B> <socket-name>\n"
          "       mp_dmabuf inproc <A> <B> [MiB] [rounds] [push|pull]\n");
  return 2;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 4) return usage();
  std::string cmd = argv[1];
  auto arg = [&](int i, const char* def) { return (argc > i && argv[i][0] != '-') ? argv[i] : def; };
  if (cmd == "owner") {
    uint64_t mib = strtoull(arg(4, "64"), nullptr, 0);
    uint32_t rounds = (uint32_t)atoi(arg(5, "20"));
    int mode = strcmp(arg(6, "push"), "pull") == 0 ? MODE_PULL : MODE_PUSH;
    uint32_t flags = parse_flags(argc, argv, 4);
    if ((flags && mode != MODE_PUSH) || rounds < 2) {
      fprintf(stderr, "the lifetime tests are for push only; at least 2 rounds\n");
      return 2;
    }
    return run_owner(atoi(argv[2]), argv[3], mib << 20, rounds, mode, flags);
  }
  if (cmd == "writer") return run_writer(atoi(argv[2]), argv[3]);
  if (cmd == "inproc") {  // one process, two threads, fds still passed over the socket (SCM_RIGHTS within a process)
    char nm[32];
    snprintf(nm, sizeof nm, "in%d", (int)getpid());
    uint64_t mib = strtoull(arg(4, "64"), nullptr, 0);
    uint32_t rounds = (uint32_t)atoi(arg(5, "20"));
    int mode = strcmp(arg(6, "push"), "pull") == 0 ? MODE_PULL : MODE_PUSH;
    int ro = 1, rw = 1;
    int a = atoi(argv[2]), b = atoi(argv[3]);
    std::thread to([&] { ro = run_owner(a, nm, mib << 20, rounds, mode, 0); });
    usleep(100 * 1000);
    std::thread tw([&] { rw = run_writer(b, nm); });
    to.join();
    tw.join();
    printf(ro == 0 && rw == 0 ? "ALL PASS (one process)\n" : "FAIL\n");
    return ro == 0 && rw == 0 ? 0 : 1;
  }
  if (cmd != "pair") return usage();
  char name[32];
  snprintf(name, sizeof name, "%d", (int)getpid());
  std::vector<std::string> ownerArgs = {argv[0], "owner", argv[2], name, arg(4, "64"), arg(5, "20"), arg(6, "push")};
  for (int i = 4; i < argc; i++)
    if (argv[i][0] == '-') ownerArgs.push_back(argv[i]);
  std::vector<std::string> writerArgs = {argv[0], "writer", argv[3], name};
  auto spawn = [](std::vector<std::string>& a) {
    pid_t p = fork();
    if (p == 0) {
      std::vector<char*> v;
      for (auto& s : a) v.push_back((char*)s.c_str());
      v.push_back(nullptr);
      execv("/proc/self/exe", v.data());  // a fresh process: nothing of Vulkan crosses
      perror("execv");
      _exit(2);
    }
    return p;
  };
  pid_t po = spawn(ownerArgs);
  usleep(100 * 1000);
  pid_t pw = spawn(writerArgs);
  int so = 0, sw = 0;
  waitpid(po, &so, 0);
  waitpid(pw, &sw, 0);
  bool killWanted = parse_flags(argc, argv, 4) & F_KILL_WRITER;
  bool okOwner = WIFEXITED(so) && WEXITSTATUS(so) == 0;
  bool okWriter = killWanted ? (WIFSIGNALED(sw) && WTERMSIG(sw) == SIGKILL) : (WIFEXITED(sw) && WEXITSTATUS(sw) == 0);
  printf("[pair] owner %s, writer %s\n", okOwner ? "passed" : "failed",
         killWanted ? (okWriter ? "killed as planned" : "not killed?") : (okWriter ? "passed" : "failed"));
  printf(okOwner && okWriter ? "ALL PASS\n" : "FAIL\n");
  return okOwner && okWriter ? 0 : 1;
}
