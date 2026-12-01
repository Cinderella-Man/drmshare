// ncclmp: NCCL speed and correctness on one machine, with the same work either in one process driving every GPU or in
// one process per GPU (as PyTorch DDP / torchrun, vLLM and mpirun run it), without MPI. Written for VRAMShare's NCCL
// fork (nccl-vramshare) with one process per GPU; runs against any NCCL 2.x.
//
//   ncclmp [layout] [options] perf  <min bytes> <max bytes> [factor]      speed sweep, the last result of each size checked
//   ncclmp [layout] [options] stale <min bytes> <max bytes> <iterations>  back to back, every element of every result checked
//
// layout: -n <ranks> (default 2), -g <gpu,gpu,...> (nvidia-smi order; default 0..n-1), and
//         -P  one process per GPU (default)    -S  one process, all GPUs (ncclCommInitAll, group calls)
//         -L <gpus/gpus/...>  any layout: processes separated by '/', e.g. -L 0,1/2 (one process with GPUs 0 and 1, one
//                             with GPU 2); ranks follow the order written
//         -V  each process sees only its own GPUs (CUDA_VISIBLE_DEVICES, as Slurm or Kubernetes set it)
//         -U <uid>:<gid>  every process but the first runs as that user (needs root)
//         -X <process>:<VAR>[=<value>]  set (or, without '=', unset) an environment variable in one process only, e.g.
//                             -X 1:NCCL_VRAMSHARE_TRANSPORT (settings that differ between ranks); repeatable
// options: -c allreduce|allgather|reducescatter|broadcast|sendrecv (default allreduce; sendrecv: each rank sends to the
//          next and receives from the previous, ncclSend/ncclRecv in a group), -t f32|bf16 (default f32),
//          -i (in place), -w <warm-up iterations> (perf, default 5), -r <iterations per size> (perf, default: by size),
//          -q (perf: no check), --split (run on a communicator split off the first, as PyTorch sub-groups do),
//          --graph (capture the work in CUDA graphs and launch those, as vLLM does),
//          --comms <n> (n communicators over the same GPUs, used in turn: iteration k on communicator k % n, as programs
//          with several process groups do), --split-share (one process per GPU: communicators made with
//          ncclCommInitRankConfig and splitShare = 1, so splits share the parent's proxy and buffers)
//   ncclmp [layout] reinit <cycles>   create, use (64 KiB and 8 MiB, checked) and destroy communicators again and again;
//                                     prints open fds and free GPU memory, to catch leaks
// size = what nccl-tests calls size: the buffer for all-reduce / broadcast, the gathered buffer for all-gather, the
// scattered input for reduce-scatter. busbw uses nccl-tests' factors (all-reduce 2(n-1)/n, all-gather and
// reduce-scatter (n-1)/n, broadcast 1).
//
// Values are small integers, exact in f32 and bf16 for up to 4 ranks: a result is right or wrong, no tolerance. In stale
// mode iteration k fills every input with a pattern of (k, rank, index) and the output with a sentinel, and a kernel
// compares every element with the exact answer while the next iterations are already queued: a step read before its
// data landed shows up as an older iteration's values or the sentinel.
// Exit: 0 every element right, 1 something wrong (each process counts on its own GPU and exits 1 itself), 2 error.
// Rank 0 prints the table; every rank prints its own wrong count at the end (lines starting with "rank").
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <fcntl.h>
#include <grp.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) {                                                                               \
      fprintf(stderr, "rank %d: CUDA %s at %s:%d\n", g_rank, cudaGetErrorString(e_), __FILE__, __LINE__); \
      exit(2);                                                                                             \
    }                                                                                                      \
  } while (0)
#define NK(x)                                                                                              \
  do {                                                                                                     \
    ncclResult_t e_ = (x);                                                                                 \
    if (e_ != ncclSuccess) {                                                                               \
      fprintf(stderr, "rank %d: NCCL %s at %s:%d\n", g_rank, ncclGetErrorString(e_), __FILE__, __LINE__); \
      exit(2);                                                                                             \
    }                                                                                                      \
  } while (0)

static int g_rank = -1;
enum Coll { ALLREDUCE, ALLGATHER, REDUCESCATTER, BROADCAST, SENDRECV };
static const char* collName[] = {"allreduce", "allgather", "reducescatter", "broadcast", "sendrecv"};

struct Opts {
  int n = 2;
  std::vector<int> gpus;
  bool single = false;
  Coll coll = ALLREDUCE;
  bool bf16 = false, inplace = false, nocheck = false;
  int warm = 5, iters = 0;
  std::string mode;
  size_t minB = 0, maxB = 0;
  double factor = 2;
  int staleIters = 0;
  std::vector<std::vector<int>> procs;  // GPUs per process (nvidia-smi order)
  bool layoutGiven = false, visible = false, split = false, graph = false;
  int uid = -1, gid = -1, cycles = 0;
  bool quiet = false;  // reinit: no line per size
  int ncomms = 1;      // --comms
  bool splitShare = false;  // --split-share: communicators made with config.splitShare = 1
  std::vector<std::pair<int, std::string>> procEnv;  // -X
};

// ------------------------------------------------------------ device side
__device__ __forceinline__ int pat(unsigned it, int rank, size_t i, int mod) {
  return (int)((it * 131u + (unsigned)(i * 7u) + (unsigned)rank * 1009u) % (unsigned)mod);
}
__device__ __forceinline__ float toF(float x) { return x; }
__device__ __forceinline__ float toF(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ __forceinline__ T fromF(float x);
template <> __device__ __forceinline__ float fromF<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 fromF<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// Fills the input (sendN elements, starting at element offset `base` of the rank's logical input) and the output with
// a sentinel.
template <typename T>
__global__ void fillK(T* send, size_t sendN, size_t base, T* recv, size_t recvN, unsigned it, int rank, int mod) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < sendN; i += stride)
    send[i] = fromF<T>((float)pat(it, rank, base + i, mod));
  if (recv)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < recvN; i += stride) recv[i] = fromF<T>(-1.0f);
}

// Expected value of output element i on rank `rank` of `nranks`; per = elements per rank (all-gather / reduce-scatter).
__device__ __forceinline__ float expect(int coll, unsigned it, int rank, int nranks, size_t i, size_t per, int mod) {
  if (coll == ALLREDUCE) {
    int s = 0;
    for (int r = 0; r < nranks; r++) s += pat(it, r, i, mod);
    return (float)s;
  }
  if (coll == ALLGATHER) return (float)pat(it, (int)(i / per), i % per, mod);
  if (coll == REDUCESCATTER) {
    int s = 0;
    for (int r = 0; r < nranks; r++) s += pat(it, r, (size_t)rank * per + i, mod);
    return (float)s;
  }
  if (coll == SENDRECV) return (float)pat(it, (rank - 1 + nranks) % nranks, i, mod);  // from the previous rank
  return (float)pat(it, 0, i, mod);  // broadcast from rank 0
}

template <typename T>
__global__ void checkK(const T* out, size_t n, int coll, unsigned it, int rank, int nranks, size_t per, int mod,
                       unsigned long long* wrong) {
  unsigned long long w = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (toF(out[i]) != expect(coll, it, rank, nranks, i, per, mod)) w++;
  if (w) atomicAdd(wrong, w);
}

// ------------------------------------------------------------ one rank's state
struct Rank {
  int rank = 0, gpu = 0;  // gpu: the CUDA device number in this process
  std::vector<ncclComm_t> comms;  // --comms: more communicators; comm is comms[0]
  unsigned turn = 0;              // which one the next collective uses
  int phys = 0;           // the GPU as nvidia-smi numbers it
  ncclComm_t comm{};
  cudaStream_t st{};
  void *send = nullptr, *recv = nullptr;
  unsigned long long* wrong = nullptr;
  int blocks = 160;
};

struct Sizes {  // element counts for one size
  size_t sendN, recvN, per, outN;  // outN: what the check reads
};
static Sizes sizesFor(const Opts& o, size_t bytes, size_t elt) {
  size_t cnt = bytes / elt;
  Sizes s{};
  switch (o.coll) {
    case ALLREDUCE: case BROADCAST: case SENDRECV: s.sendN = s.recvN = s.outN = cnt; s.per = cnt; break;
    case ALLGATHER: s.per = cnt / o.n; s.sendN = s.per; s.recvN = s.outN = s.per * o.n; break;
    case REDUCESCATTER: s.per = cnt / o.n; s.sendN = s.per * o.n; s.recvN = s.outN = s.per; break;
  }
  return s;
}

template <typename T>
static void enqueueFill(const Opts& o, Rank& r, const Sizes& s, unsigned it, int mod) {
  T* send = (T*)r.send;
  T* recv = (T*)r.recv;
  size_t base = 0;
  if (o.inplace) {
    // in place: all-gather's input is the rank's slice of the output; the others have one buffer
    if (o.coll == ALLGATHER) {
      fillK<T><<<r.blocks, 256, 0, r.st>>>(recv, s.recvN, 0, nullptr, 0, it, -7, mod);  // sentinel-like garbage
      fillK<T><<<r.blocks, 256, 0, r.st>>>(recv + (size_t)r.rank * s.per, s.per, 0, nullptr, 0, it, r.rank, mod);
      return;
    }
    fillK<T><<<r.blocks, 256, 0, r.st>>>(recv, s.sendN, base, nullptr, 0, it, r.rank, mod);
    return;
  }
  fillK<T><<<r.blocks, 256, 0, r.st>>>(send, s.sendN, base, recv, s.recvN, it, r.rank, mod);
}

template <typename T>
static void enqueueColl(const Opts& o, Rank& r, const Sizes& s, ncclDataType_t dt) {
  T* recv = (T*)r.recv;
  ncclComm_t comm = r.comms.empty() ? r.comm : r.comms[r.turn++ % r.comms.size()];
  const void* in = o.inplace ? (o.coll == ALLGATHER ? (void*)(recv + (size_t)r.rank * s.per) : (void*)recv) : r.send;
  switch (o.coll) {
    case ALLREDUCE: NK(ncclAllReduce(in, recv, s.recvN, dt, ncclSum, comm, r.st)); break;
    case ALLGATHER: NK(ncclAllGather(in, recv, s.per, dt, comm, r.st)); break;
    case REDUCESCATTER: NK(ncclReduceScatter(in, recv, s.per, dt, ncclSum, comm, r.st)); break;
    case BROADCAST: NK(ncclBroadcast(in, recv, s.recvN, dt, 0, comm, r.st)); break;
    case SENDRECV: {  // a ring: send to the next rank, receive from the previous one, in one group
      NK(ncclGroupStart());
      NK(ncclSend(in, s.sendN, dt, (r.rank + 1) % o.n, comm, r.st));
      NK(ncclRecv(recv, s.recvN, dt, (r.rank - 1 + o.n) % o.n, comm, r.st));
      NK(ncclGroupEnd());
      break;
    }
  }
}

template <typename T>
static void enqueueCheck(const Opts& o, Rank& r, const Sizes& s, unsigned it, int mod) {
  checkK<T><<<r.blocks, 256, 0, r.st>>>((T*)r.recv, s.outN, (int)o.coll, it, r.rank, o.n, s.per, mod, r.wrong);
}

static double busFactor(const Opts& o) {
  switch (o.coll) {
    case ALLREDUCE: return 2.0 * (o.n - 1) / o.n;
    case ALLGATHER: case REDUCESCATTER: return (double)(o.n - 1) / o.n;
    case SENDRECV: return 1.0;
    default: return 1.0;
  }
}

// Runs the mode for the ranks this process drives (all of them with -S, one with -P). Returns the wrong count.
static void captureBegin(std::vector<Rank>& rs) {
  for (auto& r : rs) {
    CK(cudaSetDevice(r.gpu));
    CK(cudaStreamBeginCapture(r.st, cudaStreamCaptureModeRelaxed));
  }
}
static std::vector<cudaGraphExec_t> captureEnd(std::vector<Rank>& rs) {
  std::vector<cudaGraphExec_t> ge(rs.size());
  for (size_t i = 0; i < rs.size(); i++) {
    cudaGraph_t g;
    CK(cudaSetDevice(rs[i].gpu));
    CK(cudaStreamEndCapture(rs[i].st, &g));
    CK(cudaGraphInstantiate(&ge[i], g, 0));
    CK(cudaGraphDestroy(g));
  }
  return ge;
}
static void launchGraphs(std::vector<Rank>& rs, std::vector<cudaGraphExec_t>& ge) {
  for (size_t i = 0; i < rs.size(); i++) {
    CK(cudaSetDevice(rs[i].gpu));
    CK(cudaGraphLaunch(ge[i], rs[i].st));
  }
}
static void freeGraphs(std::vector<Rank>& rs, std::vector<cudaGraphExec_t>& ge) {
  for (size_t i = 0; i < ge.size(); i++) {
    CK(cudaSetDevice(rs[i].gpu));
    CK(cudaGraphExecDestroy(ge[i]));
  }
  ge.clear();
}

template <typename T>
static unsigned long long runRanks(const Opts& o, std::vector<Rank>& rs, ncclDataType_t dt, int mod) {
  const size_t elt = sizeof(T);
  size_t maxAlloc = o.maxB + 4096;
  for (auto& r : rs) {
    CK(cudaSetDevice(r.gpu));
    CK(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking));
    CK(cudaMalloc(&r.send, maxAlloc));
    CK(cudaMalloc(&r.recv, maxAlloc));
    CK(cudaMalloc(&r.wrong, sizeof(unsigned long long)));
    int sms = 80;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, r.gpu));
    r.blocks = 2 * sms;
  }
  auto group = [&](auto f) {
    if (rs.size() > 1) NK(ncclGroupStart());
    for (auto& r : rs) {
      CK(cudaSetDevice(r.gpu));
      f(r);
    }
    if (rs.size() > 1) NK(ncclGroupEnd());
  };
  auto eachDev = [&](auto f) {
    for (auto& r : rs) {
      CK(cudaSetDevice(r.gpu));
      f(r);
    }
  };
  auto syncAll = [&]() { eachDev([&](Rank& r) { CK(cudaStreamSynchronize(r.st)); }); };
  unsigned long long totalWrong = 0;
  bool printer = rs[0].rank == 0;
  if (printer) {
    if (o.mode == "perf")
      printf("#%12s %12s %6s %10s %8s %8s %8s\n", "size(B)", "count", "type", "time(us)", "algbw", "busbw", "#wrong");
  }
  unsigned it = 1;
  for (double b = (double)o.minB; b <= (double)o.maxB * 1.0000001; b = (o.factor > 1 ? b * o.factor : b + o.maxB)) {
    size_t bytes = (size_t)b;
    bytes -= bytes % (elt * o.n);
    if (bytes == 0) continue;
    Sizes s = sizesFor(o, bytes, elt);
    eachDev([&](Rank& r) { CK(cudaMemsetAsync(r.wrong, 0, sizeof(unsigned long long), r.st)); });
    if (o.mode == "perf") {
      int iters = o.iters;
      if (iters <= 0) iters = bytes <= (1 << 20) ? 200 : bytes <= (16 << 20) ? 50 : 20;
      eachDev([&](Rank& r) { enqueueFill<T>(o, r, s, it, mod); });
      for (int k = 0; k < o.warm; k++) group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
      syncAll();
      std::vector<cudaEvent_t> e0(rs.size()), e1(rs.size());
      for (size_t i = 0; i < rs.size(); i++) {
        CK(cudaSetDevice(rs[i].gpu));
        CK(cudaEventCreate(&e0[i]));
        CK(cudaEventCreate(&e1[i]));
      }
      // one collective first so every rank starts the timed loop together
      group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
      for (size_t i = 0; i < rs.size(); i++) {
        CK(cudaSetDevice(rs[i].gpu));
        CK(cudaEventRecord(e0[i], rs[i].st));
      }
      std::vector<cudaGraphExec_t> ge;
      if (o.graph) {  // the timed collectives as one CUDA graph per rank, launched once after a warm-up launch
        captureBegin(rs);
        for (int k = 0; k < iters; k++) group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
        ge = captureEnd(rs);
        launchGraphs(rs, ge);
        syncAll();
        group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
        for (size_t i = 0; i < rs.size(); i++) {
          CK(cudaSetDevice(rs[i].gpu));
          CK(cudaEventRecord(e0[i], rs[i].st));
        }
      }
      auto h0 = std::chrono::steady_clock::now();
      if (o.graph) launchGraphs(rs, ge);
      else
        for (int k = 0; k < iters; k++) group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
      for (size_t i = 0; i < rs.size(); i++) {
        CK(cudaSetDevice(rs[i].gpu));
        CK(cudaEventRecord(e1[i], rs[i].st));
      }
      syncAll();
      double hostUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / iters;
      float ms = 0;
      CK(cudaSetDevice(rs[0].gpu));
      CK(cudaEventElapsedTime(&ms, e0[0], e1[0]));
      double us = ms * 1000.0 / iters;
      (void)hostUs;
      freeGraphs(rs, ge);
      unsigned long long w = 0;
      if (!o.nocheck) {  // one more, filled, then checked
        it++;
        eachDev([&](Rank& r) { enqueueFill<T>(o, r, s, it, mod); });
        group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
        eachDev([&](Rank& r) { enqueueCheck<T>(o, r, s, it, mod); });
        syncAll();
        for (auto& r : rs) {
          unsigned long long x = 0;
          CK(cudaSetDevice(r.gpu));
          CK(cudaMemcpy(&x, r.wrong, sizeof x, cudaMemcpyDeviceToHost));
          w += x;
        }
      }
      totalWrong += w;
      for (size_t i = 0; i < rs.size(); i++) {
        CK(cudaSetDevice(rs[i].gpu));
        CK(cudaEventDestroy(e0[i]));
        CK(cudaEventDestroy(e1[i]));
      }
      double algbw = bytes / us / 1e3;
      if (!printer && w) printf("rank %d size %zu: %llu wrong\n", rs[0].rank, bytes, w);
      if (printer)
        printf(" %12zu %12zu %6s %10.2f %8.2f %8.2f %8s\n", bytes, s.recvN, o.bf16 ? "bf16" : "f32", us, algbw,
               algbw * busFactor(o), o.nocheck ? "-" : (rs.size() > 1 ? std::to_string(w).c_str() : (w ? "WRONG" : "0")));
      fflush(stdout);
      it++;
    } else {  // stale
      auto h0 = std::chrono::steady_clock::now();
      std::vector<cudaGraphExec_t> ge;
      if (o.graph) captureBegin(rs);  // fill, collective and check of every iteration in one graph per rank
      for (int k = 0; k < o.staleIters; k++, it++) {
        eachDev([&](Rank& r) { enqueueFill<T>(o, r, s, it, mod); });
        group([&](Rank& r) { enqueueColl<T>(o, r, s, dt); });
        eachDev([&](Rank& r) { enqueueCheck<T>(o, r, s, it, mod); });
      }
      if (o.graph) {
        ge = captureEnd(rs);
        launchGraphs(rs, ge);
      }
      syncAll();
      freeGraphs(rs, ge);
      double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / o.staleIters;
      unsigned long long w = 0;
      for (auto& r : rs) {
        unsigned long long x = 0;
        CK(cudaSetDevice(r.gpu));
        CK(cudaMemcpy(&x, r.wrong, sizeof x, cudaMemcpyDeviceToHost));
        w += x;
        if (!o.quiet || x)
          printf("rank %d size %zu: %llu wrong of %llu elements, %.1f us per %s with fill and check\n", r.rank, bytes, x,
               (unsigned long long)s.outN * o.staleIters, us, collName[o.coll]);
      }
      fflush(stdout);
      totalWrong += w;
    }
  }
  for (auto& r : rs) {
    CK(cudaSetDevice(r.gpu));
    CK(cudaFree(r.send));
    CK(cudaFree(r.recv));
    CK(cudaFree(r.wrong));
    CK(cudaStreamDestroy(r.st));
  }
  return totalWrong;
}

static unsigned long long runTyped(const Opts& o, std::vector<Rank>& rs) {
  return o.bf16 ? runRanks<__nv_bfloat16>(o, rs, ncclBfloat16, 64) : runRanks<float>(o, rs, ncclFloat32, 2048);
}


// ------------------------------------------------------------ communicators for the ranks of one process
static std::string layoutStr(const Opts& o) {
  std::string l;
  for (size_t p = 0; p < o.procs.size(); p++) {
    if (p) l += "/";
    for (size_t k = 0; k < o.procs[p].size(); k++) l += (k ? "," : "") + std::to_string(o.procs[p][k]);
  }
  return l;
}

// The ranks of process `pi`: global rank numbers in layout order, CUDA device numbers as this process sees them.
static std::vector<Rank> ranksOf(const Opts& o, int pi) {
  std::vector<Rank> rs;
  int base = 0;
  for (int p = 0; p < pi; p++) base += (int)o.procs[p].size();
  for (size_t k = 0; k < o.procs[pi].size(); k++) {
    Rank r;
    r.rank = base + (int)k;
    r.phys = o.procs[pi][k];
    r.gpu = o.visible ? (int)k : r.phys;  // with -V the process sees only its GPUs, numbered from 0
    rs.push_back(r);
  }
  return rs;
}

// One process with every GPU and no -L: ncclCommInitAll, as single-process programs do. Otherwise ncclCommInitRank,
// grouped when this process drives several GPUs.
static void initComms(const Opts& o, std::vector<Rank>& rs, const ncclUniqueId* id) {
  if (id == nullptr) {
    std::vector<ncclComm_t> comms(rs.size());
    std::vector<int> devs;
    for (auto& r : rs) devs.push_back(r.gpu);
    NK(ncclCommInitAll(comms.data(), (int)rs.size(), devs.data()));
    for (size_t i = 0; i < rs.size(); i++) rs[i].comm = comms[i];
  } else {
    if (rs.size() > 1) NK(ncclGroupStart());
    for (auto& r : rs) {
      CK(cudaSetDevice(r.gpu));
      if (o.splitShare) {  // children share the parent's resources (proxy, buffers), as some programs ask
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        cfg.splitShare = 1;
        NK(ncclCommInitRankConfig(&r.comm, o.n, *id, r.rank, &cfg));
      } else {
        NK(ncclCommInitRank(&r.comm, o.n, *id, r.rank));
      }
    }
    if (rs.size() > 1) NK(ncclGroupEnd());
  }
  if (o.split) {  // a child communicator with the same ranks, as torch.distributed.new_group does with eager init
    std::vector<ncclComm_t> parents;
    if (rs.size() > 1) NK(ncclGroupStart());
    for (auto& r : rs) {
      CK(cudaSetDevice(r.gpu));
      parents.push_back(r.comm);
      ncclComm_t child;
      NK(ncclCommSplit(r.comm, 0, r.rank, &child, NULL));
      r.comm = child;
    }
    if (rs.size() > 1) NK(ncclGroupEnd());
    for (auto c : parents) NK(ncclCommDestroy(c));
  }
  if (o.ncomms > 1) {  // more communicators over the same ranks (splits of the first), used in turn
    for (auto& r : rs) r.comms.assign(1, r.comm);
    for (int k = 1; k < o.ncomms; k++) {
      if (rs.size() > 1) NK(ncclGroupStart());
      for (auto& r : rs) {
        CK(cudaSetDevice(r.gpu));
        ncclComm_t c;
        NK(ncclCommSplit(r.comm, 0, r.rank, &c, NULL));
        r.comms.push_back(c);
      }
      if (rs.size() > 1) NK(ncclGroupEnd());
    }
  }
}
static void destroyComms(std::vector<Rank>& rs) {
  for (auto& r : rs) {
    CK(cudaSetDevice(r.gpu));
    for (size_t k = 1; k < r.comms.size(); k++) NK(ncclCommDestroy(r.comms[k]));
    r.comms.clear();
    NK(ncclCommDestroy(r.comm));
  }
}

static int countFds() {
  int n = 0;
  for (int fd = 0; fd < 65536; fd++)
    if (fcntl(fd, F_GETFD) != -1) n++;
  return n;
}

// reinit mode: cycles of create, check (64 KiB and 8 MiB all-reduce), destroy.
static unsigned long long reinit(const Opts& o, std::vector<Rank>& rs, const ncclUniqueId* ids, bool printer) {
  unsigned long long wrong = 0;
  Opts q = o;
  q.mode = "stale";
  q.coll = ALLREDUCE;
  q.minB = 65536;
  q.maxB = 8 << 20;
  q.factor = 128;
  q.staleIters = 20;
  q.quiet = true;
  for (int c = 0; c < o.cycles; c++) {
    initComms(o, rs, ids ? &ids[c] : nullptr);
    wrong += q.bf16 ? runRanks<__nv_bfloat16>(q, rs, ncclBfloat16, 64) : runRanks<float>(q, rs, ncclFloat32, 2048);
    destroyComms(rs);
    if (printer && (c % 10 == 9 || c == 0 || c == o.cycles - 1)) {
      size_t fr = 0, tot = 0;
      CK(cudaSetDevice(rs[0].gpu));
      CK(cudaMemGetInfo(&fr, &tot));
      printf("# reinit cycle %d: %d open fds, %.1f MiB free on GPU %d, %llu wrong so far\n", c + 1, countFds(),
             fr / 1048576.0, rs[0].phys, wrong);
    }
  }
  return wrong;
}

static void header(const Opts& o, double initS) {
  int v = 0;
  ncclGetVersion(&v);
  printf("# ncclmp %s %s, %d ranks, layout %s (%s%s%s), %s, %s%s, NCCL %d, init %.2f s\n", o.mode.c_str(),
         collName[o.coll], o.n, layoutStr(o).c_str(),
         o.procs.size() == 1 ? "one process" : (std::to_string(o.procs.size()) + " processes").c_str(),
         o.visible ? ", each sees only its GPUs" : "", o.uid >= 0 ? ", others as another user" : "", o.bf16 ? "bf16" : "f32",
         o.inplace ? "in place" : "out of place",
         (std::string(o.split ? ", split communicator" : "") + (o.graph ? ", CUDA graphs" : "") +
          (o.mode == "stale" ? ", " + std::to_string(o.staleIters) + " back to back per size" : ""))
             .c_str(),
         v, initS);
  const char* vars[] = {"NCCL_VRAMSHARE_TRANSPORT", "NCCL_VRAMSHARE_SPLIT_BYTES", "NCCL_VRAMSHARE_ORDER", "NCCL_VRAMSHARE_NOREAD",
                        "NCCL_VRAMSHARE_CHANNEL_MIX", "NCCL_VRAMSHARE_TEST_REFUSE", "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE",
                        "NCCL_PROTO", "NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_NET_DISABLE_INTRA",
                        "NCCL_BUFFSIZE", "NCCL_CUMEM_ENABLE", "NCCL_CUMEM_HOST_ENABLE", "NCCL_P2P_USE_CUDA_MEMCPY"};
  std::string env;
  for (const char* v2 : vars)
    if (getenv(v2)) env += std::string(" ") + v2 + "=" + getenv(v2);
  printf("# env:%s\n", env.empty() ? " (no NCCL setting)" : env.c_str());
  fflush(stdout);
}

static bool readId(const char* path, void* out, size_t bytes, int rank) {
  for (int k = 0;; k++) {
    FILE* f = fopen(path, "rb");
    if (f) {
      size_t got = fread(out, bytes, 1, f);
      fclose(f);
      if (got == 1) return true;
    }
    if (k > 6000) {
      fprintf(stderr, "rank %d: no unique id in %s after 60 s\n", rank, path);
      return false;
    }
    usleep(10000);
  }
}

// One process of the layout. idFile == nullptr: the only process, no -L (ncclCommInitAll).
static int process(const Opts& o, int pi, const char* idFile) {
  std::vector<Rank> rs = ranksOf(o, pi);
  g_rank = rs[0].rank;
  bool printer = rs[0].rank == 0;
  int nIds = o.mode == "reinit" ? o.cycles : 1;
  std::vector<ncclUniqueId> ids(nIds);
  if (idFile) {
    if (printer) {
      for (auto& id : ids) NK(ncclGetUniqueId(&id));
      std::string tmp = std::string(idFile) + ".tmp";
      FILE* f = fopen(tmp.c_str(), "wb");
      if (!f || fwrite(ids.data(), sizeof(ncclUniqueId), nIds, f) != (size_t)nIds) { perror("id file"); return 2; }
      fclose(f);
      chmod(tmp.c_str(), 0644);
      rename(tmp.c_str(), idFile);
    } else if (!readId(idFile, ids.data(), sizeof(ncclUniqueId) * nIds, rs[0].rank)) {
      return 2;
    }
  }
  unsigned long long w = 0;
  if (o.mode == "reinit") {
    if (printer) header(o, 0);
    w = reinit(o, rs, idFile ? ids.data() : nullptr, printer);
  } else {
    auto t0 = std::chrono::steady_clock::now();
    initComms(o, rs, idFile ? &ids[0] : nullptr);
    double initS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (printer) header(o, initS);
    w = runTyped(o, rs);
    destroyComms(rs);
  }
  std::string mine;
  for (auto& r : rs) mine += (mine.empty() ? "" : ",") + std::to_string(r.rank);
  std::string gp;
  for (auto& r : rs) gp += (gp.empty() ? "" : ",") + std::to_string(r.phys);
  printf("rank %s (GPU %s, pid %d, uid %d): %llu wrong\n", mine.c_str(), gp.c_str(), (int)getpid(), (int)getuid(), w);
  return w ? 1 : 0;
}

static int usage() {
  fprintf(stderr,
          "usage: ncclmp [-n ranks] [-g gpus] [-P|-S|-L layout] [-V] [-U uid:gid] [-X proc:VAR[=val]] [-c coll] [-t f32|bf16] [-i]\n"
          "              [-w warm-up] [-r iterations] [-q] [--split] [--graph]  perf <min bytes> <max bytes> [factor]\n"
          "       ncclmp ...  stale <min bytes> <max bytes> <iterations>\n"
          "       ncclmp ...  reinit <cycles>\n");
  return 2;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);  // GPU numbers as nvidia-smi counts them (children inherit it)
  Opts o;
  int workerProc = -1;
  const char* idFile = nullptr;
  std::string layout;
  int a = 1;
  for (; a < argc && argv[a][0] == '-'; a++) {
    std::string s = argv[a];
    auto next = [&]() -> const char* {
      if (a + 1 >= argc) exit(usage());
      return argv[++a];
    };
    if (s == "-n") o.n = atoi(next());
    else if (s == "-g") {
      o.gpus.clear();
      std::string l = next();
      for (size_t p = 0; p < l.size();) {
        size_t q = l.find(',', p);
        o.gpus.push_back(atoi(l.substr(p, q - p).c_str()));
        p = q == std::string::npos ? l.size() : q + 1;
      }
    } else if (s == "-P") o.single = false;
    else if (s == "-S") o.single = true;
    else if (s == "-L") layout = next();
    else if (s == "-V") o.visible = true;
    else if (s == "-U") {
      if (sscanf(next(), "%d:%d", &o.uid, &o.gid) != 2) return usage();
    } else if (s == "-c") {
      std::string c = next();
      o.coll = c == "allgather" ? ALLGATHER : c == "reducescatter" ? REDUCESCATTER : c == "broadcast" ? BROADCAST
               : c == "sendrecv" ? SENDRECV : ALLREDUCE;
    } else if (s == "-t") o.bf16 = std::string(next()) == "bf16";
    else if (s == "-i") o.inplace = true;
    else if (s == "-w") o.warm = atoi(next());
    else if (s == "-r") o.iters = atoi(next());
    else if (s == "-q") o.nocheck = true;
    else if (s == "-X") {
      std::string x = next();
      size_t c = x.find(':');
      if (c == std::string::npos) return usage();
      o.procEnv.push_back({atoi(x.substr(0, c).c_str()), x.substr(c + 1)});
    } else if (s == "--split") o.split = true;
    else if (s == "--graph") o.graph = true;
    else if (s == "--comms") o.ncomms = atoi(next());
    else if (s == "--split-share") o.splitShare = true;
    else if (s == "--worker") {
      workerProc = atoi(next());
      idFile = next();
    } else return usage();
  }
  if (argc - a < 2) return usage();
  o.mode = argv[a];
  if (o.mode == "reinit") {
    o.cycles = atoi(argv[a + 1]);
  } else {
    if (argc - a < 3) return usage();
    o.minB = strtoull(argv[a + 1], nullptr, 0);
    o.maxB = strtoull(argv[a + 2], nullptr, 0);
    if (o.mode == "perf") o.factor = argc - a > 3 ? atof(argv[a + 3]) : 2.0;
    else if (o.mode == "stale") {
      if (argc - a < 4) return usage();
      o.staleIters = atoi(argv[a + 3]);
    } else return usage();
  }
  if (!layout.empty()) {  // -L 0,1/2
    o.layoutGiven = true;
    o.gpus.clear();
    size_t p = 0;
    while (p <= layout.size()) {
      size_t q = layout.find('/', p);
      std::string part = layout.substr(p, q == std::string::npos ? std::string::npos : q - p);
      std::vector<int> g;
      for (size_t x = 0; x < part.size();) {
        size_t y = part.find(',', x);
        g.push_back(atoi(part.substr(x, y - x).c_str()));
        x = y == std::string::npos ? part.size() : y + 1;
      }
      if (!g.empty()) o.procs.push_back(g);
      for (int v : g) o.gpus.push_back(v);
      if (q == std::string::npos) break;
      p = q + 1;
    }
    o.n = (int)o.gpus.size();
  } else {
    if (o.gpus.empty())
      for (int i = 0; i < o.n; i++) o.gpus.push_back(i);
    if ((int)o.gpus.size() != o.n) {
      fprintf(stderr, "-g must name %d GPUs\n", o.n);
      return 2;
    }
    if (o.single) o.procs.push_back(o.gpus);
    else
      for (int g : o.gpus) o.procs.push_back({g});
  }
  if (o.inplace && o.coll == SENDRECV) {
    fprintf(stderr, "-i is not supported for sendrecv\n");
    return 2;
  }
  if (o.inplace && o.coll == REDUCESCATTER) {
    fprintf(stderr, "-i is not supported for reducescatter\n");
    return 2;
  }
  if (o.n > 4 && o.coll != ALLGATHER && o.coll != BROADCAST)
    fprintf(stderr, "warning: more than 4 ranks: the integer sums may not be exact in bf16\n");
  if (workerProc >= 0) {
    if (o.visible) {  // before any CUDA call: this process sees only its GPUs
      std::string v;
      for (int g : o.procs[workerProc]) v += (v.empty() ? "" : ",") + std::to_string(g);
      setenv("CUDA_VISIBLE_DEVICES", v.c_str(), 1);
    }
    return process(o, workerProc, idFile);
  }
  if (o.procs.size() == 1 && !o.layoutGiven && !o.visible) return process(o, 0, nullptr);
  // several processes (or one with -L / -V): exec this program once per process, the unique id(s) through a file
  char idPath[64];
  snprintf(idPath, sizeof idPath, "/tmp/ncclmp-%d.id", (int)getpid());
  unlink(idPath);
  std::vector<pid_t> kids;
  for (size_t pi = 0; pi < o.procs.size(); pi++) {
    pid_t p = fork();
    if (p == 0) {
      for (auto& pe : o.procEnv) {
        if (pe.first != (int)pi) continue;
        size_t eq = pe.second.find('=');
        if (eq == std::string::npos) unsetenv(pe.second.c_str());
        else setenv(pe.second.substr(0, eq).c_str(), pe.second.substr(eq + 1).c_str(), 1);
      }
      if (pi > 0 && o.uid >= 0) {
        if (setgroups(0, nullptr) != 0 || setgid(o.gid) != 0 || setuid(o.uid) != 0) {
          perror("setuid");
          _exit(2);
        }
      }
      std::vector<std::string> args;
      args.push_back(argv[0]);
      args.push_back("--worker");
      args.push_back(std::to_string(pi));
      args.push_back(idPath);
      for (int k = 1; k < argc; k++) args.push_back(argv[k]);
      std::vector<char*> v;
      for (auto& x : args) v.push_back((char*)x.c_str());
      v.push_back(nullptr);
      execv("/proc/self/exe", v.data());
      perror("execv");
      _exit(2);
    }
    kids.push_back(p);
  }
  // Wait for every process. When one fails (exit 2 or a signal) the others would wait for it forever inside NCCL: give
  // them 10 s, then SIGKILL, so a failure ends the run instead of hanging it.
  int worst = 0;
  size_t left = kids.size();
  bool killing = false;
  auto tFail = std::chrono::steady_clock::now();
  while (left > 0) {
    int st = 0;
    pid_t p = waitpid(-1, &st, killing ? WNOHANG : 0);
    if (p > 0) {
      size_t r = 0;
      while (r < kids.size() && kids[r] != p) r++;
      if (r == kids.size()) continue;
      kids[r] = -1;
      left--;
      int code = WIFEXITED(st) ? WEXITSTATUS(st) : 2;
      if (!WIFEXITED(st)) fprintf(stderr, "process %zu: died (signal %d)\n", r, WIFSIGNALED(st) ? WTERMSIG(st) : 0);
      if (code > worst) worst = code;
      if (code == 2 && !killing && left > 0) {
        fprintf(stderr, "process %zu failed: stopping the others in 10 s\n", r);
        killing = true;
        tFail = std::chrono::steady_clock::now();
      }
    } else if (killing) {
      if (std::chrono::steady_clock::now() - tFail > std::chrono::seconds(10)) {
        for (pid_t k : kids)
          if (k > 0) kill(k, SIGKILL);
      }
      usleep(100000);
    } else {
      break;
    }
  }
  unlink(idPath);
  printf("# ncclmp: %s\n", worst == 0 ? "every element right" : worst == 1 ? "WRONG RESULTS" : "ERROR");
  return worst;
}
