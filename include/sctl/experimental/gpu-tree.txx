// Copyright (C) 2017-2026 The Simons Foundation, Inc. and the SCTL authors (see NOTICE)
// Author: Dhairya Malhotra
// SPDX-License-Identifier: Apache-2.0

// Template implementation of GPUTree from gpu-tree.hpp; the helpers live in per-stage detail_* namespaces.

#ifndef _SCTL_EXPERIMENTAL_GPU_TREE_TXX_
#define _SCTL_EXPERIMENTAL_GPU_TREE_TXX_

#include <thrust/copy.h>
#include <thrust/merge.h>
#include <thrust/device_ptr.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/binary_search.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#if defined(__HIPCC__)
#include <hipcub/device/device_memcpy.hpp>
#include <thrust/system/hip/execution_policy.h>
#elif defined(__CUDACC__)
#include <thrust/system/cuda/execution_policy.h>
#include <cub/device/device_memcpy.cuh>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>
#include <type_traits>
#include <utility>
#include <numeric>

#include "sctl/experimental/gpu-tree.hpp"
#include "sctl/experimental/device_scratch.hpp"
#include "sctl/comm.hpp"
#include "sctl/comm.txx"
#include "sctl/ompUtils.txx"
#include "sctl/profile.hpp"  // build stages as Profile blocks
#include "sctl/profile.txx"
#include "sctl/tree.hpp"   // tree_detail::Balance21, nbr_path_table
#include "sctl/vtudata.hpp"  // WriteTreeVTK
#include "sctl/vtudata.txx"
#include "sctl/tree.txx"
#include "sctl/scratch_pool.hpp"
#include "sctl/scratch_pool.txx"

namespace gpu_tree {

using sctl::MAX_DEPTH;

namespace detail {

#if defined(__HIPCC__)
namespace thrust_backend = thrust::hip;
#elif defined(__CUDACC__)
namespace thrust_backend = thrust::cuda;
#endif

// Execution policy for thrust calls on backend memory, with temporaries drawn from the scratch
// pool to avoid per-call device allocations.
// `par_nosync`: the algorithms only enqueue, so consecutive launches pipeline instead of each
// waiting on its predecessor. Host readbacks stay correct because copies to host memory are
// stream-ordered; MPI is not, so a `DeviceSynchronize` precedes each MPI call on a device buffer.
template <template <class...> class DevVec, class T> auto scratch_policy() {
#if defined(__CUDACC__) || defined(__HIPCC__)
  if constexpr (is_device_vector_v<DevVec<T>>) {
    static DeviceScratchAllocator<DevVec> alloc;
    return thrust_backend::par_nosync(alloc);
  } else
#endif
  {
    return thrust::host;
  }
}

// Stage timing through sctl::Profile, compiled out with it. The device is drained before each mark
// so that a block's time is the stage's own.
template <template <class...> class DevVec> struct StageTimer {
  const Comm& comm;
  void tic(const char* name, Integer verbose = 1) const {
    sync();
    sctl::Profile::Tic(name, &comm, true, verbose);
  }
  void toc() const {
    sync();
    sctl::Profile::Toc();
  }
  static void sync() {
#if SCTL_PROFILE >= 0
    if constexpr (is_device_vector_v<DevVec<char>>) gpu_runtime::DeviceSynchronize();
#endif
  }
};

// Which retained buffer a `PersistentBuffer` call means; no two uses may share a tag.
enum class Buf { PtMid, PtAlt, PtPerm, PtPost, BcastOut, Closure, Frontier, ClosureRecv, GhostMerge, DataRecv,
                 PtSend, PtRecv, PtSortK, MigData, OldMid, SwapOut };

// Functor (not lambda) so nvcc captures it across thrust kernel boundaries.
template <class Real, Integer DIM> struct MakeMortonFunctor {
  const Real* coord_ptr;
  SCTL_GPU_HD MortonCode<DIM> operator()(Long i) const {
    return MortonCode<DIM>(coord_ptr + i * DIM);
  }
};

/** Element type and vector family of a container, for either a plain vector or a pool slice. */
template <class V> struct vec_family;
template <template <class...> class VV, class T, class... A> struct vec_family<VV<T, A...>> {
  using elem = T;
  template <class U> using to = VV<U>;
};
template <class T, template <class...> class VV> struct vec_family<DeviceScratch<T, VV>> {
  using elem = T;
  template <class U> using to = VV<U>;
};

// Sort v[0,n), `pol` supplying the device path's temporaries. Device: a Morton code is a struct,
// so thrust picks a comparison sort for it; sorting its integer key reaches cub's radix sort
// instead and gives the identical order. Host: omp_par::sort, since thrust's host backend is serial.
template <class Policy, class Vec> void local_sort(const Policy& pol, Vec& v, Long n) {
  using T = typename vec_family<Vec>::elem;
  if constexpr (is_device_vector_v<Vec> && sctl::omp_par::is_radix_sortable<T>::value) {
    // a code is its integer key, so the codes sort in place
    static_assert(sizeof(T) == sizeof(std::uint64_t) && std::is_standard_layout_v<T>);
    std::uint64_t* k = reinterpret_cast<std::uint64_t*>(thrust::raw_pointer_cast(v.data()));
    thrust::sort(pol, thrust::device_pointer_cast(k), thrust::device_pointer_cast(k + n));
  } else if constexpr (is_device_vector_v<Vec>) {
    thrust::sort(pol, v.begin(), v.begin() + n);
  } else {
    sctl::omp_par::sort(thrust::raw_pointer_cast(v.data()), n);
  }
}

/** Key with its payload for the host by-key sort; radix-sortable exactly when the key is. */
template <class T, class ValT> struct KeyVal {
  static constexpr bool IntKeyIsExact = sctl::omp_par::is_radix_sortable<T>::value;
  std::uint64_t GetIntKey() const { return key.GetIntKey(); }
  bool operator<(const KeyVal& o) const { return key < o.key; }
  T key;
  ValT val;
};

// local_sort carrying a payload (the pre-sort index). Host path sorts packed pairs: omp_par has no
// by-key sort.
template <class Policy, class Vec, class IVec> void local_sort_by_key(const Policy& pol, Vec& keys, IVec& vals, Long n) {
  using T = typename vec_family<Vec>::elem;
  if constexpr (is_device_vector_v<Vec> && sctl::omp_par::is_radix_sortable<T>::value) {
    // a code is its integer key, so the codes sort in place
    static_assert(sizeof(T) == sizeof(std::uint64_t) && std::is_standard_layout_v<T>);
    std::uint64_t* k = reinterpret_cast<std::uint64_t*>(thrust::raw_pointer_cast(keys.data()));
    thrust::sort_by_key(pol, thrust::device_pointer_cast(k), thrust::device_pointer_cast(k + n), vals.begin());
  } else if constexpr (is_device_vector_v<Vec>) {
    thrust::sort_by_key(pol, keys.begin(), keys.begin() + n, vals.begin());
  } else {
    using Pair = KeyVal<T, typename vec_family<IVec>::elem>;
    T* kp = thrust::raw_pointer_cast(keys.data());
    auto* vp = thrust::raw_pointer_cast(vals.data());
    sctl::ScratchBuf<Pair> pairs(n);
    const auto pp = pairs.begin();
    #pragma omp parallel for schedule(static)
    for (Long i = 0; i < n; i++) {
      pp[i].key = kp[i];
      pp[i].val = vp[i];
    }
    sctl::omp_par::sort(pairs.begin(), n);
    #pragma omp parallel for schedule(static)
    for (Long i = 0; i < n; i++) {
      kp[i] = pp[i].key;
      vp[i] = pp[i].val;
    }
  }
}

// Per-rank element counts (np each) from splitting the sorted `in[0,n)` at the device-resident `keys`
// (np keys, or np-1 splitters with the first block starting at 0).
template <class T, template <class...> class DevVec, class Vec>
void sendCounts(sctl::Iterator<Long> scnt, const Vec& in, Long n, const DeviceScratch<T, DevVec>& keys, Long np) {
  const Long nkeys = keys.size();
  SCTL_ASSERT(nkeys == np || nkeys == np - 1);
  sctl::ScratchBuf<Long> pos(np + 1);
  DeviceScratch<Long, DevVec> pos_d(nkeys);
  thrust::lower_bound(scratch_policy<DevVec, T>(), in.begin(), in.begin() + n, keys.begin(), keys.end(), pos_d.begin());
  thrust::copy(pos_d.begin(), pos_d.end(), pos.begin() + (np - nkeys));
  pos[0] = 0;  // `splitters[0]` is not consulted: rank 0 takes everything below the next splitter
  pos[np] = n;
  for (Long r = 0; r < np; r++) scnt[r] = pos[r + 1] - pos[r];
}

/** Equivalence under `operator<`, for thrust's unique on the device path. */
template <class T> struct EquivPred {
  SCTL_GPU_HD bool operator()(const T& a, const T& b) const { return !(a < b) && !(b < a); }
};

/**
 * `thrust::unique` of a sorted range that stays inside it. thrust's OMP host backend flags run
 * heads through `zip(counting, first, first - 1)` and materializes the tuple before its index
 * check, so `first[-1]` is loaded (thrust/detail/range/head_flags.h); when the range begins
 * exactly at an mmap boundary -- a fresh pool chunk, or any large std::vector -- that load
 * faults. The device backend takes cub's paths and is unaffected, so it keeps thrust; the host
 * path uses sctl's parallel dedup, which reads only [first, last).
 */
template <class Policy, class Vec>
Long local_unique(const Policy& pol, Vec& v, Long n) {
  using T = typename vec_family<Vec>::elem;
  if constexpr (is_device_vector_v<Vec>) {
    return thrust::unique(pol, v.begin(), v.begin() + n, EquivPred<T>{}) - v.begin();
  } else {
    if (!n) return 0;
    T* p = thrust::raw_pointer_cast(v.data());
    sctl::ScratchBuf<T> tmp(n);
    const Long m = sctl::omp_par::dedup_sorted(p, tmp.begin(), n);
    sctl::omp_par::copy(tmp.begin(), tmp.begin() + m, p);
    return m;
  }
}

/** The copying form of `local_unique`; `in` may be a transform iterator. */
template <class Policy, class InIt, class Vec>
Long local_unique_copy(const Policy& pol, InIt in, Long n, Vec& out) {
  using T = typename vec_family<Vec>::elem;
  if constexpr (is_device_vector_v<Vec>) {
    return thrust::unique_copy(pol, in, in + n, out.begin(), EquivPred<T>{}) - out.begin();
  } else {
    return n ? sctl::omp_par::dedup_sorted(in, thrust::raw_pointer_cast(out.data()), n) : 0;
  }
}

// Alltoallv of esz-sized elements given per-rank element counts (displacements are their scans).
// Host buffers take Comm's exchange; device buffers go straight to MPI, which is CUDA-aware here.
inline void alltoallvHost(const void* sbuf, void* rbuf, const sctl::ScratchBuf<Long>& scnt, const sctl::ScratchBuf<Long>& rcnt, Long esz, const Comm& comm) {
  const Long np = comm.Size();
  sctl::ScratchBuf<Long> sb(np), rb(np), sd(np), rd(np);  // byte counts and offsets
  for (Long r = 0; r < np; r++) {
    sb[r] = scnt[r] * esz;
    rb[r] = rcnt[r] * esz;
  }
  std::exclusive_scan(sb.begin(), sb.end(), sd.begin(), Long(0));
  std::exclusive_scan(rb.begin(), rb.end(), rd.begin(), Long(0));
  const Long ns = sd[np - 1] + sb[np - 1], nr = rd[np - 1] + rb[np - 1];
  comm.Alltoallv(sctl::Ptr2ConstItr<char>(sbuf, ns), sb.begin(), sd.begin(), sctl::Ptr2Itr<char>(rbuf, nr), rb.begin(), rd.begin());
}

// The device path: the block a rank sends itself is copied on the device, since MPI streams it
// single-threaded at a few GB/s; the rest goes to MPI_Alltoallv, or pairwise once counts exceed int.
template <template <class...> class DevVec, class Policy>
void alltoallvDevice(const Policy& pol, const void* sbuf, void* rbuf, const sctl::ScratchBuf<Long>& scnt,
                     const sctl::ScratchBuf<Long>& rcnt, Long esz, const Comm& comm) {
  const Long np = comm.Size(), rank = comm.Rank();
  sctl::ScratchBuf<Long> sd(np + 1), rd(np + 1);   // byte offsets, in Long
  const auto bytes = [esz](Long cnt) { return cnt * esz; };
  sd[0] = 0;
  rd[0] = 0;
  std::transform_inclusive_scan(scnt.begin(), scnt.end(), sd.begin() + 1, std::plus<Long>(), bytes);
  std::transform_inclusive_scan(rcnt.begin(), rcnt.end(), rd.begin() + 1, std::plus<Long>(), bytes);
  SCTL_ASSERT(scnt[rank] == rcnt[rank]);
  if (const Long n = scnt[rank] * esz) {  // self block, copied on the device
    using It = ScratchIterator<char, DevVec>;
    const It s(const_cast<char*>((const char*)sbuf + sd[rank]));
    thrust::copy(pol, s, s + n, It((char*)rbuf + rd[rank]));
  }
#ifdef SCTL_HAVE_MPI
  gpu_runtime::DeviceSynchronize();  // MPI reads the send buffer now, not after the queued work that fills it
  static const Long IMAX = 2147483647;

  // MPI_Alltoallv's counts and displacements are `int`, and a dof=3 payload at 100M items per rank
  // is 2.4 GB. Counting in a larger unit than one byte buys that factor of headroom, so rather
  // than take `esz` -- which the byte-granular node-data migration passes as 1 -- find the largest
  // power of two that divides every count and displacement. The low set bit of their OR is exactly
  // that: if all are multiples of 2^k then none has a bit below k, so neither does the OR. At
  // dof=3 doubles the counts are multiples of 24, giving 8 and a 17 GB ceiling, which no caller
  // approaches. The limit is per count and per displacement, not on their total.
  Long g = sd[np - 1] | rd[np - 1];
  for (Long r = 0; r < np; r++) g |= (scnt[r] * esz) | (rcnt[r] * esz);
  const Long G = g ? std::min<Long>(g & -g, Long(1) << 20) : 1;
  bool fits = (sd[np - 1] / G <= IMAX && rd[np - 1] / G <= IMAX);
  for (Long r = 0; r < np && fits; r++) fits = (scnt[r] * esz / G <= IMAX && rcnt[r] * esz / G <= IMAX);
  if (fits) {
    sctl::ScratchBuf<int> sc(np), sdi(np), rc(np), rdi(np);
    for (Long r = 0; r < np; r++) {
      sc[r] = (int)(scnt[r] * esz / G);
      rc[r] = (int)(rcnt[r] * esz / G);
      sdi[r] = (int)(sd[r] / G);
      rdi[r] = (int)(rd[r] / G);
    }
    sc[rank] = 0;
    rc[rank] = 0;
    MPI_Datatype dt;
    MPI_Type_contiguous((int)G, MPI_BYTE, &dt);
    MPI_Type_commit(&dt);
    MPI_Alltoallv(sbuf, &sc[0], &sdi[0], dt, rbuf, &rc[0], &rdi[0], dt, comm.GetMPI_Comm());
    MPI_Type_free(&dt);
    return;
  }

  // Beyond that, exchange pairwise on a rotating schedule, one send and one receive outstanding:
  // the shape MPI's own large-message alltoallv uses. Offsets stay `Long` and become pointer
  // arithmetic, so only each message's count must fit an `int`.
  const char* sp = (const char*)sbuf;
  char* rp = (char*)rbuf;
  const Long CHUNK = Long(1) << 30;
  const auto nchunk = [CHUNK](Long n) { return (n + CHUNK - 1) / CHUNK; };
  for (Long k = 1; k < np; k++) {  // k = 0 is the self block
    const Long to = (rank + k) % np, from = (rank - k + np) % np;
    // The send and receive of one step are with *different* peers, so their chunk counts differ
    // and cannot share a lockstep loop -- doing that deadlocks, because whichever rank iterates
    // longer posts a zero-count receive that never gets a matching send. Post each direction's
    // chunks independently; a block's chunk count then matches at both ends, since both derive it
    // from the same size.
    const Long nreq = nchunk(sd[to + 1] - sd[to]) + nchunk(rd[from + 1] - rd[from]);
    sctl::ScratchBuf<MPI_Request> req(std::max<Long>(nreq, 1));
    Long m = 0;
    for (Long o = rd[from]; o < rd[from + 1]; o += CHUNK)
      MPI_Irecv(rp + o, (int)std::min<Long>(CHUNK, rd[from + 1] - o), MPI_BYTE, (int)from, 0, comm.GetMPI_Comm(), &req[m++]);
    for (Long o = sd[to]; o < sd[to + 1]; o += CHUNK)
      MPI_Isend(sp + o, (int)std::min<Long>(CHUNK, sd[to + 1] - o), MPI_BYTE, (int)to, 0, comm.GetMPI_Comm(), &req[m++]);
    if (m) MPI_Waitall((int)m, &req[0], MPI_STATUSES_IGNORE);
  }
#endif
}

template <template <class...> class DevVec, class Policy>
void alltoallv(const Policy& pol, const void* sbuf, void* rbuf, const sctl::ScratchBuf<Long>& scnt,
               const sctl::ScratchBuf<Long>& rcnt, Long esz, const Comm& comm) {
  if constexpr (is_device_vector_v<DevVec<char>>) alltoallvDevice<DevVec>(pol, sbuf, rbuf, scnt, rcnt, esz, comm);
  else alltoallvHost(sbuf, rbuf, scnt, rcnt, esz, comm);
}

// One thread per value, `n * dof` of them, so each block is read contiguously.
template <class T> struct GatherDofFunctor {
  const T* src;
  const Long* idx;
  T* dst;
  Long dof;
  SCTL_GPU_HD void operator()(Long e) const {
    const Long i = e / dof, k = e - i * dof;
    dst[e] = src[idx[i] * dof + k];
  }
};

/** `dst[e] = src[map[e/dof]*dof + e%dof]` over `n*dof` values: blocks of `dof` values gathered through `map`. */
template <template <class...> class DevVec, class T, class Policy>
void localMove(const Policy& pol, const T* src, T* dst, const DevVec<Long>& map, Long n, Long dof) {
  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), n * dof, GatherDofFunctor<T>{
      src, thrust::raw_pointer_cast(map.data()), dst, dof});
}

/** Alltoallv between raw buffers of blocks of `dof` values, with the per-rank counts in blocks. */
template <template <class...> class DevVec, class T, class Policy, class Counts>
void exchange(const Policy& pol, const T* src, T* dst, const Counts& scnt, const Counts& rcnt, Long dof, const Comm& comm) {
  const Long np = comm.Size();
  sctl::ScratchBuf<Long> sc(np), rc(np);
  for (Long r = 0; r < np; r++) {
    sc[r] = scnt[r] * dof;
    rc[r] = rcnt[r] * dof;
  }
  alltoallv<DevVec>(pol, src, dst, sc, rc, (Long)sizeof(T), comm);
}

// Tags of the tree's point-to-point messages that are received from any source: the largest tags MPI
// guarantees, apart from SCTL's own, which count up from 0. Each exchange has its own, since a rank
// that finishes one can start the next while a slower rank is still taking messages for the first.
enum MsgTag : int { TAG_PARTICLES = 32767, TAG_CLOSURE_COUNTS = 32766, TAG_GHOST_COUNTS = 32765, TAG_PLAN_COUNTS = 32764,
                    TAG_SPLIT_COUNTS = 32763 };

/**
 * Sends `scnt[r]` elements of `esz` bytes to each rank r, from blocks in rank order in `sbuf`, and receives
 * `nrecv` elements in all without being told from whom: each block brings its sender and size, so no
 * exchange of counts goes first. The blocks land in rank order in `rbuf`, as an Alltoallv places them,
 * and `rcnt` gets each rank's count. Only non-empty blocks travel, so a rank talks to the ranks it
 * shares elements with rather than to all of them. Two calls on one communicator need a collective
 * between them that no rank leaves before every rank has entered it, such as the Allreduce each build
 * opens with; otherwise one call's probes could take a faster rank's messages for the next.
 */
template <template <class...> class DevVec, class Policy>
void exchangeKnownTotal(const Policy& pol, const void* sbuf, const sctl::ScratchBuf<Long>& scnt, void* rbuf, Long nrecv,
                        sctl::ScratchBuf<Long>& rcnt, Long esz, const Comm& comm) {
  const Long np = comm.Size(), rank = comm.Rank();
  sctl::ScratchBuf<Long> sd(np + 1), rd(np + 1);
  sd[0] = 0;
  std::inclusive_scan(scnt.begin(), scnt.end(), sd.begin() + 1);
  for (Long r = 0; r < np; r++) rcnt[r] = 0;
  rcnt[rank] = scnt[rank];
#ifdef SCTL_HAVE_MPI
  if constexpr (is_device_vector_v<DevVec<char>>) gpu_runtime::DeviceSynchronize();  // MPI reads the send buffer now, not after the queued work that fills it
  const MPI_Comm mc = comm.GetMPI_Comm();
  MPI_Datatype dt;
  MPI_Type_contiguous((int)esz, MPI_BYTE, &dt);
  MPI_Type_commit(&dt);
  sctl::ScratchBuf<MPI_Request> req(2 * np);
  sctl::ScratchBuf<MPI_Message> msg(np);
  sctl::ScratchBuf<int> src(np);
  Long nreq = 0, nmsg = 0;
  for (Long k = 1; k < np; k++) {
    const Long r = (rank + k) % np;
    if (!scnt[r]) continue;
    SCTL_ASSERT(scnt[r] <= 2147483647);
    MPI_Isend((const char*)sbuf + sd[r] * esz, (int)scnt[r], dt, (int)r, TAG_PARTICLES, mc, &req[nreq++]);
  }
  for (Long got = scnt[rank]; got < nrecv; nmsg++) {  // each probe names a sender and its count
    MPI_Status st;
    int c = 0;
    MPI_Mprobe(MPI_ANY_SOURCE, TAG_PARTICLES, mc, &msg[nmsg], &st);
    MPI_Get_count(&st, dt, &c);
    src[nmsg] = st.MPI_SOURCE;
    rcnt[st.MPI_SOURCE] = c;
    got += c;
  }
#endif
  rd[0] = 0;
  std::inclusive_scan(rcnt.begin(), rcnt.end(), rd.begin() + 1);
  SCTL_ASSERT(rd[np] == nrecv);
#ifdef SCTL_HAVE_MPI
  for (Long i = 0; i < nmsg; i++) MPI_Imrecv((char*)rbuf + rd[src[i]] * esz, (int)rcnt[src[i]], dt, &msg[i], &req[nreq++]);
#endif
  if (const Long n = scnt[rank] * esz) {  // self block, copied locally
    using It = ScratchIterator<char, DevVec>;
    const It s(const_cast<char*>((const char*)sbuf + sd[rank] * esz));
    thrust::copy(pol, s, s + n, It((char*)rbuf + rd[rank] * esz));
  }
#ifdef SCTL_HAVE_MPI
  MPI_Waitall((int)nreq, &req[0], MPI_STATUSES_IGNORE);
  MPI_Type_free(&dt);
#endif
}

/**
 * `rcnt[r]` = rank r's `scnt[this rank]`, as an Alltoall of the counts gives it, but only the non-zero
 * counts travel, so a rank talks to its partners rather than to every rank. Returns the sum of `rcnt`.
 * The senders are not known in advance, so this is NBX (Hoefler, Siebert, Lumsdaine, PPoPP 2010): the
 * counts go as synchronous sends, which complete only once received; a rank whose sends have all
 * completed enters a nonblocking barrier, and takes counts as they come until the barrier completes,
 * when every count is in. `tag` must not be in use by another exchange that can overlap this one.
 */
template <class Counts>
Long transposeCountsSparse(const Counts& scnt, Counts& rcnt, MsgTag tag, const Comm& comm) {
  const Long np = comm.Size(), rank = comm.Rank();
  for (Long r = 0; r < np; r++) rcnt[r] = 0;
  rcnt[rank] = scnt[rank];
#ifdef SCTL_HAVE_MPI
  static_assert(std::is_same_v<Long, int64_t>);
  const MPI_Comm mc = comm.GetMPI_Comm();
  sctl::ScratchBuf<MPI_Request> req(np);
  Long nreq = 0;
  for (Long k = 1; k < np; k++) {
    const Long r = (rank + k) % np;
    if (scnt[r]) MPI_Issend(&scnt[r], 1, MPI_INT64_T, (int)r, tag, mc, &req[nreq++]);
  }
  MPI_Request barrier;
  for (bool in_barrier = false;;) {
    int flag = 0;
    MPI_Status st;
    MPI_Iprobe(MPI_ANY_SOURCE, tag, mc, &flag, &st);
    if (flag) {
      MPI_Recv(&rcnt[st.MPI_SOURCE], 1, MPI_INT64_T, st.MPI_SOURCE, tag, mc, MPI_STATUS_IGNORE);
    } else if (!in_barrier) {
      MPI_Testall((int)nreq, &req[0], &flag, MPI_STATUSES_IGNORE);
      if (flag) MPI_Ibarrier(mc, &barrier);
      in_barrier = flag;
    } else {
      MPI_Test(&barrier, &flag, MPI_STATUS_IGNORE);
      if (flag) break;
    }
  }
#endif
  Long n = 0;
  for (Long r = 0; r < np; r++) n += rcnt[r];
  return n;
}

// Route a sorted array to its owners: the counts of `sendCounts`, and the counts coming back; returns
// the number of elements to be received. Every caller gathers the splitters first, a collective no rank
// leaves before all have left the previous call, so the calls can share one tag.
template <class T, template <class...> class DevVec, class Vec>
Long splitCounts(sctl::Iterator<Long> scnt, sctl::Iterator<Long> rcnt, const Vec& in, Long n,
                 const DeviceScratch<T, DevVec>& keys, const Comm& comm) {
  sendCounts(scnt, in, n, keys, comm.Size());
  return transposeCountsSparse(scnt, rcnt, TAG_SPLIT_COUNTS, comm);
}


// Exchange staged through pooled scratch: MPI sees the same registered addresses on every call, at
// the price of a copy in and a copy out.
template <class T, template <class...> class DevVec, class Policy>
void exchangePooled(const Policy& pol, const DevVec<T>& src, Long sbegin, Long nsrc, DevVec<T>& dst, Long ndst,
                    const sctl::ScratchBuf<Long>& scnt, const sctl::ScratchBuf<Long>& rcnt, const Comm& comm) {
  DeviceScratch<T, DevVec> xs(nsrc), xr(ndst);
  thrust::copy(pol, src.begin() + sbegin, src.begin() + sbegin + nsrc, xs.begin());
  alltoallv<DevVec>(pol, thrust::raw_pointer_cast(xs.data()), thrust::raw_pointer_cast(xr.data()), scnt, rcnt, (Long)sizeof(T), comm);
  resizeDiscard(dst, ndst);  // the copy below covers all of it, so growing need not carry the old contents
  thrust::copy(pol, xr.begin(), xr.end(), dst.begin());
}

/** Offsets of `cnt[0,n)`: `dsp[0,n]`, with `dsp[n]` the total, which is returned. */
inline Long scanv(sctl::Iterator<Long> dsp, sctl::ConstIterator<Long> cnt, Long n) {
  dsp[0] = 0;
  std::inclusive_scan(cnt, cnt + n, dsp + 1);
  return dsp[n];
}

// `dof` of a data set as `sum(ndata) / sum(nitem)` over ranks, as in sctl::Tree: a rank holding no
// items has nothing to divide by.
inline Long globalDof(Long ndata, Long nitem, const Comm& comm) {
  sctl::StaticArray<Long, 2> Nl, Ng;
  Nl[0] = ndata;
  Nl[1] = nitem;
  comm.Allreduce((sctl::ConstIterator<Long>)Nl, (sctl::Iterator<Long>)Ng, 2, sctl::CommOp::SUM);
  const Long dof = Ng[0] / std::max<Long>(Ng[1], 1);
  SCTL_ASSERT(ndata == nitem * dof);
  SCTL_ASSERT(Ng[0] == Ng[1] * dof);
  return dof;
}

// Binary lower_bound over v[lo, hi); std::lower_bound is host-only.
template <class T> SCTL_GPU_HD Long lowerBound(const T* v, Long lo, Long hi, const T& key) {
  while (lo < hi) {
    const Long m = lo + (hi - lo) / 2;
    if (v[m] < key) lo = m + 1;
    else            hi = m;
  }
  return lo;
}

/** Index of `key` in the sorted `v[0, n)`, or -1. */
template <class T> struct FindFunctor {
  const T* v;
  Long n;
  SCTL_GPU_HD Long operator()(const T& key) const {
    const Long k = lowerBound(v, Long(0), n, key);
    return (k < n && !(key < v[k])) ? k : -1;
  }
};

// A node's key in a hash table of nodes: its code shifted down to its own depth, under a marker bit at DIM*depth,
// so no two nodes share one. It fits a word when the code does (MortonCode::IntKeyIsExact).
template <Integer DIM> SCTL_GPU_HD std::uint64_t nodeKey(const Morton<DIM>& m) {
  const Integer d = m.Depth();
  return (m.mid.GetIntKey() >> (DIM * (MAX_DEPTH - d))) | (std::uint64_t(1) << (DIM * d));
}

constexpr unsigned long long EMPTY_KEY = ~0ULL;  // above every node key

SCTL_GPU_HD inline unsigned long long casU64(unsigned long long* p, unsigned long long expected, unsigned long long desired) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return atomicCAS(p, expected, desired);
#else
  __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return expected;
#endif
}

// The tables are open-addressed with linear probing, never more than half full, so a probe always ends.
SCTL_GPU_HD inline std::uint64_t hashStart(unsigned long long key, std::uint64_t mask) {
  const std::uint64_t h = key * 0x9e3779b97f4a7c15ULL;
  return (h ^ (h >> 29)) & mask;
}

// Puts `key` in the set `table`; true if it was absent.
SCTL_GPU_HD inline bool hashInsert(unsigned long long* table, std::uint64_t mask, unsigned long long key) {
  for (std::uint64_t i = hashStart(key, mask);; i = (i + 1) & mask) {
    const unsigned long long prev = casU64(table + i, EMPTY_KEY, key);
    if (prev == EMPTY_KEY) return true;
    if (prev == key) return false;
  }
}

// A map is a set `keys` with `vals` beside it. `key` must be absent.
SCTL_GPU_HD inline void mapInsert(unsigned long long* keys, Long* vals, std::uint64_t mask, unsigned long long key, Long val) {
  std::uint64_t i = hashStart(key, mask);
  while (casU64(keys + i, EMPTY_KEY, key) != EMPTY_KEY) i = (i + 1) & mask;
  vals[i] = val;
}

// The value of `key`, or -1 if absent.
SCTL_GPU_HD inline Long mapFind(const unsigned long long* keys, const Long* vals, std::uint64_t mask, unsigned long long key) {
  for (std::uint64_t i = hashStart(key, mask);; i = (i + 1) & mask) {
    if (keys[i] == key) return vals[i];
    if (keys[i] == EMPTY_KEY) return -1;
  }
}

enum class WalkMode { Count, Write };

// DFS pre-order walk over a sorted anchor range, from start_node to end_target (exclusive); the
// anchors are the forced leaves, the walk fills the complete-tree nodes between them. Caller drives
// i over [0, n+1]: pair 0 emits start_node, the trailing pair (i==n) targets end_target.
template <Integer DIM, WalkMode MODE> struct AnchorWalkFunctor {
  const Morton<DIM>* anchors;
  Long n;
  Morton<DIM> start_node, end_target;
  const Long* offsets;  // WalkMode::Write only
  Morton<DIM>* out;     // WalkMode::Write only

  SCTL_GPU_HD Long operator()(Long i) const {
    using NodeT = Morton<DIM>;
    const bool is_tail = (i == n);
    const NodeT target = is_tail ? end_target : anchors[i];
    NodeT current = (i == 0) ? start_node : anchors[i - 1];
    Long count = 0;
    NodeT* w = nullptr;
    if constexpr (MODE == WalkMode::Write) w = out + offsets[i];
    if (i == 0 && start_node < end_target) {  // pair 0 emits start_node; nothing if the range is empty
      if constexpr (MODE == WalkMode::Write) w[count] = current;
      ++count;
    }
    while (current < target) {
      const bool descend = current.depth < MAX_DEPTH && current.isAncestor(target);
      current = descend ? current.DFD(static_cast<uint8_t>(current.depth + 1)) : current.Next();
      if (is_tail && !(current < target)) break;  // end_target is a boundary marker, not ours to emit
      if constexpr (MODE == WalkMode::Write) w[count] = current;
      ++count;
    }
    return count;
  }
};

/** `counts[0,n)` followed by a zero, so an exclusive scan over n+1 entries ends in the total. */
struct TailZero {
  const Long* counts;
  Long n;
  SCTL_GPU_HD Long operator()(Long i) const { return i < n ? counts[i] : Long(0); }
};

// Exclusive scan of cnt[0,n) into `off[0,n]`, with the total in `off[n]`, all left where they are.
template <template <class...> class DevVec, class Policy>
void scanOffsets(const Policy& pol, const Long* cnt, Long* off, Long n) {
  if constexpr (is_device_vector_v<DevVec<Long>>) {
    const auto in = thrust::make_transform_iterator(thrust::counting_iterator<Long>(0), TailZero{cnt, n});
    thrust::exclusive_scan(pol, in, in + n + 1, thrust::device_pointer_cast(off), Long(0));
  } else {
    // thrust's OMP scan splits the work over the threads it asks for; a smaller team leaves the rest
    // unscanned (CCCL 3.2 to 3.6, fixed in NVIDIA/cccl#11847)
    if (n) sctl::omp_par::scan(cnt, off, n, Long(0));
    off[n] = n ? off[n - 1] + cnt[n - 1] : 0;
  }
}

// `scanOffsets` of counts[0,n) into `offsets`, which must hold n+1 entries; returns the total.
template <class Policy, template <class...> class DevVec>
Long scanCounts(const Policy& pol, const DeviceScratch<Long, DevVec>& counts, DeviceScratch<Long, DevVec>& offsets, Long n) {
  if (n <= 0) return 0;
  scanOffsets<DevVec>(pol, thrust::raw_pointer_cast(counts.data()), thrust::raw_pointer_cast(offsets.data()), n);
  Long total = 0;
  deviceToHost(offsets.data() + n, 1, &total);
  return total;
}

// Turn a runtime periodicity mask into a template parameter: `f` is called with the matching mask as
// a `std::integral_constant`, so the kernel it launches carries one `Morton::NbrList` emitter rather
// than all of them. Every 2^DIM mask is enumerated, partial ones (X|Z, ...) included.
template <Integer DIM, class F, sctl::PeriodicityT MASK = 0>
void dispatchPeriodicity(sctl::Periodicity periodicity, const F& f) {
  constexpr sctl::Periodicity PER = static_cast<sctl::Periodicity>(MASK);
  if (periodicity == PER) {
    f(std::integral_constant<sctl::Periodicity, PER>{});
    return;
  }
  if constexpr (MASK + 1 < (1 << DIM)) dispatchPeriodicity<DIM, F, sctl::PeriodicityT(MASK + 1)>(periodicity, f);
  else SCTL_ASSERT_MSG(false, "dispatchPeriodicity: periodicity has bits outside DIM");
}

// The anchor walk in two passes, so a caller that knows (or can bound) the output size can write
// straight into its own buffer -- e.g. pooled scratch -- instead of having the walk allocate one.
// Count pass: fills `offsets` (exclusive scan of the per-pair node counts) and returns the total.
template <Integer DIM, template <class...> class DevVec>
Long anchorWalkCount(DeviceScratch<Long, DevVec>& offsets, const Morton<DIM>* anchors_ptr, Long n, const Morton<DIM>& start_node, const Morton<DIM>& end_target) {
  const Long n_pairs = n + 1;
  const auto pol = scratch_policy<DevVec, Morton<DIM>>();
  DeviceScratch<Long, DevVec> counts(n_pairs);
  const AnchorWalkFunctor<DIM, WalkMode::Count> fc{anchors_ptr, n, start_node, end_target, nullptr, nullptr};
  if constexpr (is_device_vector_v<DevVec<Morton<DIM>>>) {
    thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(n_pairs), counts.begin(), fc);
  } else {  // thrust's host backend is serial, so drive the walk with OpenMP instead
    Long* const cnt = thrust::raw_pointer_cast(counts.data());
    #pragma omp parallel for schedule(static)
    for (Long i = 0; i < n_pairs; i++) cnt[i] = fc(i);
  }
  return scanCounts(pol, counts, offsets, n_pairs);
}

// Write pass: emit the walk into `out`, which must hold the count from anchorWalkCount.
template <Integer DIM, template <class...> class DevVec>
void anchorWalkWrite(Morton<DIM>* out, const Long* offsets, const Morton<DIM>* anchors_ptr, Long n, const Morton<DIM>& start_node, const Morton<DIM>& end_target) {
  const Long n_pairs = n + 1;
  const auto pol = scratch_policy<DevVec, Morton<DIM>>();
  const AnchorWalkFunctor<DIM, WalkMode::Write> fw{anchors_ptr, n, start_node, end_target, offsets, out};
  if constexpr (is_device_vector_v<DevVec<Morton<DIM>>>) {
    thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), n_pairs, fw);
  } else {
    #pragma omp parallel for schedule(static)
    for (Long i = 0; i < n_pairs; i++) fw(i);
  }
}

// The complete preorder tree over [start_node, end_target) with `anchors` as its forced leaves.
template <Integer DIM, template <class...> class DevVec>
void treeFromAnchors(DevVec<Morton<DIM>>& tree, const Morton<DIM>* anchors_ptr, Long n, const Morton<DIM>& start_node, const Morton<DIM>& end_target) {
  DeviceScratch<Long, DevVec> offsets(n + 2);  // n+1 pairs, and the total past them
  const Long total = anchorWalkCount<DIM, DevVec>(offsets, anchors_ptr, n, start_node, end_target);
  resizeDiscard(tree, total);  // the write pass below covers all of it
  anchorWalkWrite<DIM, DevVec>(thrust::raw_pointer_cast(tree.data()), thrust::raw_pointer_cast(offsets.data()), anchors_ptr, n, start_node, end_target);
}

/** Redistribute the sorted `v` so this rank ends up with `Ntgt` of its elements, order preserved:
 *  the device counterpart of `Comm::PartitionN`. Counts are known locally once every rank's size
 *  is. `v` holds `Ntgt` elements on return, whichever way the call goes.
 *
 *  @param[in] pol Thrust execution policy for this backend.
 *  @param[in,out] v Holds this rank's `n` elements at `begin`; holds its `Ntgt` elements, and
 *  nothing else, on return. The stretch may sit inside a longer buffer -- a tree payload whose
 *  ghost slots are filled does -- and is read where it lies, without a copy of its own.
 *  @param[in] begin Index of the first element to move.
 *  @param[in] n Elements to move.
 *  @param[in] Ntgt Elements this rank is to hold; `sum(Ntgt)` over ranks must equal `sum(n)`.
 *  @param[in] comm Communicator. Collective on it.
 *  @param[in] storage_buf Scratch the exchange receives into, swapped with `v` and left holding
 *  what `v` held. Retained across calls, so its contents on entry mean nothing. */
template <class T, template <class...> class DevVec, class Policy>
void partitionN(const Policy& pol, DevVec<T>& v, Long begin, Long n, Long Ntgt, const Comm& comm, DevVec<T>& storage_buf) {
  const Long np = comm.Size(), rank = comm.Rank();
  SCTL_ASSERT_MSG(begin >= 0 && begin + n <= (Long)v.size(), "partitionN: v does not hold n elements at begin.");
  const auto compact = [&pol, &v, &storage_buf, begin, n]() {  // nothing to exchange, but the rest of the buffer must still go
    if (!begin && n == (Long)v.size()) return;
    using It = ScratchIterator<T, DevVec>;
    resizeDiscard(storage_buf, n);
    T* const p = thrust::raw_pointer_cast(v.data());
    thrust::copy(pol, It(p + begin), It(p + begin + n), It(thrust::raw_pointer_cast(storage_buf.data())));
    v.swap(storage_buf);
  };
  if (np == 1) {  // the one rank holds every element, so the target is what it already has
    SCTL_ASSERT_MSG(n == Ntgt, "partitionN: Ntgt does not total the elements the ranks hold.");
    compact();
    return;
  }
#ifdef SCTL_HAVE_MPI
  sctl::ScratchBuf<Long> cnt(np), off(np + 1), tgt(np), toff(np + 1);
  comm.Allgather(sctl::Ptr2ConstItr<Long>(&n, 1), 1, cnt.begin(), 1);
  comm.Allgather(sctl::Ptr2ConstItr<Long>(&Ntgt, 1), 1, tgt.begin(), 1);
  const Long ntot = scanv(off.begin(), cnt.begin(), np), ntgt_tot = scanv(toff.begin(), tgt.begin(), np);
  SCTL_ASSERT(ntot == ntgt_tot);
  { // nothing crosses a rank boundary: the layout already is the target, and n == Ntgt with it
    bool same = true;
    for (Long q = 0; q <= np; q++) same = same && (off[q] == toff[q]);
    if (same) {
      compact();
      return;
    }
  }

  sctl::ScratchBuf<Long> scnt(np), rcnt(np);
  for (Long q = 0; q < np; q++) {  // overlap of my current block with q's target block, and vice versa
    scnt[q] = std::max<Long>(0, std::min(off[rank + 1], toff[q + 1]) - std::max(off[rank], toff[q]));
    rcnt[q] = std::max<Long>(0, std::min(off[q + 1], toff[rank + 1]) - std::max(off[q], toff[rank]));
  }
  exchangePooled(pol, v, begin, n, storage_buf, Ntgt, scnt, rcnt, comm);
  v.swap(storage_buf);
  SCTL_ASSERT((Long)v.size() == Ntgt);  // exchangePooled sized the receive buffer, so the swap already did it
#endif
}

}  // namespace detail

// Tree linearization from sorted Morton codes: single-rank build + the distributed walk stage.
namespace detail_build {
using detail::WalkMode;
using detail::lowerBound;

// A slice of at most M points spanning the whole domain is one leaf: the root. Returns false if the
// caller still has a tree to build.
template <Integer DIM, template <class...> class DevVec>
bool rootOnlyTree(DevVec<Morton<DIM>>& tree, Long N, Long M, const Morton<DIM>& start_bnd, const Morton<DIM>& end_bnd) {
  if (!(N <= M && start_bnd == Morton<DIM>{} && end_bnd == Morton<DIM>{}.Next())) return false;
  tree.resize(1);
  tree[0] = Morton<DIM>{};
  return true;
}

// Split-leaf of pair (pt[i], pt[i+M]): child of their common ancestor holding pt[i+M]. The M-gap
// forces the split: a depth-d box holding both endpoints has M+1 > M particles, so it refines.
template <Integer DIM> struct SplitLeafFunctor {
  const MortonCode<DIM>* pt;
  Long M;
  SCTL_GPU_HD Morton<DIM> operator()(Long i) const {
    uint8_t d = pt[i].CommonAncestor(pt[i + M]).depth;
    if (d < MAX_DEPTH) ++d;
    return pt[i + M].Ancestor(d);
  }
};

// GPU build of the slice [start_bnd, end_bnd) from sorted codes: anchors from the (pt[i], pt[i+M])
// pairs, then the walk between consecutive anchors.
template <Integer DIM, template <class...> class DevVec>
void buildTreeGpu(DevVec<Morton<DIM>>& tree, const DevVec<MortonCode<DIM>>& pt_mid, Long M, Long N, Long base, Morton<DIM> start_bnd, Morton<DIM> end_bnd) {
  using NodeMIDT = Morton<DIM>;

  if (rootOnlyTree<DIM, DevVec>(tree, N, M, start_bnd, end_bnd)) return;

  // Phase 1: anchors from the pairs within pt_mid[base, base+N), then clip to [start_bnd, end_bnd).
  // The boundary leaves need no points from outside: start_bnd is itself the anchor of the pair
  // straddling the lower boundary, and the walk stops at end_bnd.
  const Long N_pairs = std::max<Long>(N - M, 0);
  const auto pol = detail::scratch_policy<DevVec, NodeMIDT>();
  DeviceScratch<NodeMIDT, DevVec> anchors(N_pairs);
  SplitLeafFunctor<DIM> f{thrust::raw_pointer_cast(pt_mid.data()) + base, M};
  auto in = thrust::make_transform_iterator(thrust::counting_iterator<Long>(0), f);
  auto uniq_end = anchors.begin() + detail::local_unique_copy(pol, in, N_pairs, anchors);
  auto a_begin = thrust::lower_bound(pol, anchors.begin(), uniq_end, start_bnd);
  auto a_end   = thrust::lower_bound(pol, a_begin,         uniq_end, end_bnd);
  const NodeMIDT* anchors_ptr = thrust::raw_pointer_cast(anchors.data()) + (a_begin - anchors.begin());
  const Long n_anchors = a_end - a_begin;

  // Phase 2: linearize over the n_anchors+1 gaps (+1 = trailing gap to end_bnd).
  detail::treeFromAnchors<DIM, DevVec>(tree, anchors_ptr, n_anchors, start_bnd, end_bnd);
}


// What the write pass does with each node: store it. The device counts first, so its buffer holds
// the count exactly; the host counts and writes in one pass and hands a sink of its own.
struct StoreNode {};

// Per-chunk anchor walk: walks pt_mid[begin_t, end_t) between chunk-boundary anchors
// (start_bnd / end_bnd at the ends; else the split-leaf of (pt[begin], pt[begin+M])).
template <Integer DIM, WalkMode MODE, class Sink = StoreNode> struct ChunkedWalkFunctor {
  const MortonCode<DIM>* pt_mid;
  Long N, M, nthreads;
  const Long* offsets;  // WalkMode::Write only
  Morton<DIM>* out;     // WalkMode::Write only
  Morton<DIM> start_bnd;  // rank's lower boundary anchor (ROOT on the first rank)
  Morton<DIM> end_bnd;    // rank's upper boundary, exclusive (root.Next() on the last rank)
  Sink* sink = nullptr;   // WalkMode::Write only, and only where `Sink` is not StoreNode

  SCTL_GPU_HD Long operator()(Long tid) const {
    using NodeT = Morton<DIM>;
    const SplitLeafFunctor<DIM> split{pt_mid, M};

    const Long  begin_t      = (N *  tid     ) / nthreads;
    const Long  end_t        = (N * (tid + 1)) / nthreads;
    const bool  is_last      = (tid == nthreads - 1);
    const NodeT start_anchor = (tid == 0) ? start_bnd : split(begin_t);
    const NodeT end_anchor   = (is_last)  ? end_bnd   : split(end_t);
    const Long  idx_start    = (tid == 0) ? 0 : lowerBound(pt_mid, begin_t, begin_t + M, start_anchor.mid);
    const Long  idx_end      = (is_last)  ? N : lowerBound(pt_mid, end_t,   end_t   + M, end_anchor.mid);

    Long count = 0;
    NodeT* w = nullptr;
    if constexpr (MODE == WalkMode::Write) w = out + offsets[tid];

    NodeT m0 = start_anchor;
    // Emit the complete-tree nodes from m0 up to `target`, leaving m0 there.
    const auto walk_to = [&m0, &count, w, this](const NodeT& target) {
      while (m0 != target) {
        if constexpr (MODE == WalkMode::Write) {
          if constexpr (std::is_same<Sink, StoreNode>::value) w[count] = m0;
          else                                               sink->Put(w, count, m0);
        }
        ++count;
        if (m0.isAncestor(target)) m0 = m0.DFD(static_cast<uint8_t>(m0.depth + 1));
        else                       m0 = m0.Next();
      }
    };
    Long pt_idx = idx_start;
    while (pt_idx < idx_end - M) {
      const NodeT m_ = split(pt_idx);
      if (m_ == m0) {  // > M coincident codes: their MAX_DEPTH box cannot split; skip past the run
        pt_idx = lowerBound(pt_mid, pt_idx, idx_end, m0.Next().mid);
        continue;
      }
      walk_to(m_);
      m0 = m_;
      pt_idx = lowerBound(pt_mid, pt_idx, pt_idx + M, m0.mid);
    }
    walk_to(end_anchor);  // tail to end_anchor / sentinel
    return count;
  }
};

// Where the host walk's nodes go: the scratch of the thread, grown with what is written when it is
// full, in place while its chunk has room, and else moved to a larger chunk, which the pool keeps for
// the next build. It is the top-most buffer of the thread's pool, as RequestResize needs, and it is
// written through `buf`, since a move leaves the pointer the walk holds stale.
template <class NodeT> struct HostSink {
  sctl::ScratchBuf<NodeT>* buf;
  Long grow;

  // The walk it is handed to is __host__ __device__, so this has to compile for the device as well,
  // where none of what it does is available. The host path is its only caller.
  SCTL_GPU_HD void Put(NodeT* w, Long i, const NodeT& m) {
    (void)w;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)i;
    (void)m;
#else
    if (i == buf->size()) {
      const Long size = buf->RequestResize(i + grow);
      SCTL_ASSERT(size > i);
    }
    (*buf)[i] = m;
#endif
  }
};

// GPU port of buildTreeCpuChunked: chunked walk (count + exclusive_scan + write) via
// ChunkedWalkFunctor, no anchor materialization.
template <Integer DIM, template <class...> class DevVec>
void buildTreeGpuChunked(DevVec<Morton<DIM>>& tree, const DevVec<MortonCode<DIM>>& pt_mid, Long M, Long N, Long base, Morton<DIM> start_bnd, Morton<DIM> end_bnd) {  // walks pt_mid[base, base+N) (+M halo slack beyond)
  if (rootOnlyTree<DIM, DevVec>(tree, N, M, start_bnd, end_bnd)) return;

  // A chunk's anchor reads pt[begin + M], so M+1 points is the smallest chunk in bounds.
  const Long min_chunk = std::max<Long>(M + 1, 64);
  const Long nthreads  = std::clamp<Long>(N / min_chunk, 1, 65536);

  const auto pol = detail::scratch_policy<DevVec, MortonCode<DIM>>();
  DeviceScratch<Long, DevVec> counts(nthreads), offsets(nthreads + 1);
  ChunkedWalkFunctor<DIM, WalkMode::Count> fc{thrust::raw_pointer_cast(pt_mid.data()) + base, N, M, nthreads, nullptr, nullptr, start_bnd, end_bnd};
  thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(nthreads), counts.begin(), fc);
  const Long total = detail::scanCounts(pol, counts, offsets, nthreads);

  detail::resizeDiscard(tree, total);  // the write pass below covers all of it
  ChunkedWalkFunctor<DIM, WalkMode::Write> fw{
      thrust::raw_pointer_cast(pt_mid.data()) + base, N, M, nthreads, thrust::raw_pointer_cast(offsets.data()),
      thrust::raw_pointer_cast(tree.data()), start_bnd, end_bnd};
  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), nthreads, fw);
}


// One Long per 64-byte cache line — avoids false sharing on per-thread counters.
struct alignas(64) PaddedLong {
  Long v;
  char pad[64 - sizeof(Long)];
};
static_assert(sizeof(PaddedLong) == 64);

// CPU build from sorted codes: each thread walks its pt_mid chunk into a per-thread (NUMA-local)
// ScratchBuf; after a barrier the counts are prefix-summed and slices copied into `tree`.
// Single-pass on purpose: a count-then-rewrite pass would re-read pt_mid cache-cold.
template <Integer DIM, template <class...> class DevVec>
void buildTreeCpuChunked(DevVec<Morton<DIM>>& tree, const DevVec<MortonCode<DIM>>& pt_mid, Long M, Long N, Long base, Morton<DIM> start_bnd, Morton<DIM> end_bnd) {  // walks pt_mid[base, base+N) (+M halo slack beyond)
  using NodeMIDT = Morton<DIM>;
  if (rootOnlyTree<DIM, DevVec>(tree, N, M, start_bnd, end_bnd)) return;

  // Cap threads so each chunk has well over M particles (so `begin + M` stays in-bounds). Inside a
  // parallel region a new team has one thread, so split the work for one rather than for threads
  // that will not be started.
  const Integer max_threads = (SCTL_IN_PARALLEL() ? 1 : SCTL_GET_MAX_THREADS());
  const Long min_chunk = std::max<Long>(4 * M + 1, 1024);
  const Integer nthreads = std::clamp<Integer>(N / min_chunk, 1, max_threads);

  // An estimate, not a bound: ~(MAX_DEPTH+1) nodes/leaf, chunk_size/M leaves/chunk, 4x slack. A split
  // emits all 2^DIM children, so the worst case is 2^DIM*MAX_DEPTH per leaf -- about twice this --
  // and a clump of more than M identical coordinates reaches it, splitting at every level down to
  // MAX_DEPTH because duplicates never separate. `HostSink` grows the scratch past it.
  const Long chunk_size_max = (N + nthreads - 1) / nthreads;
  const Long max_emits = 4 * chunk_size_max * (MAX_DEPTH + 1) / std::max<Long>(1, M) + 4 * (MAX_DEPTH + 1) * (Long(1) << DIM) + 16;  // constant term: boundary anchors can sit at MAX_DEPTH

  // Sized for the team that was asked for, which is an upper bound on the one that arrives.
  sctl::ScratchBuf<PaddedLong> local_sizes(nthreads);  // padded: concurrent per-thread writes
  sctl::ScratchBuf<Long> offsets(nthreads);            // written once by `single`, read-only after
  sctl::ScratchBuf<Long> zero_offsets(nthreads);       // functor reads `offsets[tid] == 0`
  for (Integer t = 0; t < nthreads; ++t) zero_offsets[t] = 0;

  #pragma omp parallel num_threads(nthreads)
  {
    // The cut follows the team that arrived, not the one asked for: each chunk holds scratch of its
    // own until the copy-out below.
    const Integer nt = SCTL_GET_NUM_THREADS();
    const Integer tid = SCTL_GET_THREAD_NUM();
    sctl::ScratchBuf<NodeMIDT> buf(max_emits);  // NUMA-local: first-touched on this thread's node
    HostSink<NodeMIDT> sink{&buf, std::max<Long>(max_emits / 4, 1024)};
    const ChunkedWalkFunctor<DIM, WalkMode::Write, HostSink<NodeMIDT>> fw{
        thrust::raw_pointer_cast(pt_mid.data()) + base, N, M, nt, &zero_offsets[0], &buf[0], start_bnd, end_bnd, &sink};
    const Long count = fw(tid);
    local_sizes[tid].v = count;

    #pragma omp barrier
    #pragma omp single
    {
      std::transform_exclusive_scan(local_sizes.begin(), local_sizes.begin() + nt, offsets.begin(), Long(0), std::plus<Long>(), [](const PaddedLong& s) { return s.v; });
      tree.resize(offsets[nt - 1] + local_sizes[nt - 1].v);
    }

    NodeMIDT* out_ptr = thrust::raw_pointer_cast(tree.data()) + offsets[tid];
    for (Long i = 0; i < count; ++i) out_ptr[i] = buf[i];
  }
}

}  // namespace detail_build

// Splitter selection for the distributed sort.
namespace detail_determineSplitters {
using detail::is_device_vector_v;

// Exact-rank splitters (np-1, into the caller's buffer) for the distributed sort, replicated on
// every rank: seed the cuts from per-rank data boundaries, then iterate probe -> gather candidates
// -> exact global ranks -> refine until each is within tol. Un-splittable cuts (target inside a
// duplicate run wider than tol) are frozen at the nearest achievable endpoint.
template <class Type, template <class...> class DevVec>
void determineSplitters(sctl::ScratchBuf<Type>& splitters, const DevVec<Type>& pt, const Comm& comm, const Long Ng) {
  constexpr Integer MAXIT = 50;
  constexpr Integer budget = 16;
  constexpr Long MAXP = 2 * budget;  // probes per rank per round
  constexpr double tolfrac = 0.02;

  const Long rank = comm.Rank();
  const Long np = comm.Size();

  const Long ns = np - 1;
  SCTL_ASSERT(splitters.size() == ns);
  if (!ns) return;

  const Long Nl = static_cast<Long>(pt.size());
  if (!Ng) return;

  const Long tol = std::max<Long>(1, Long(tolfrac * double(Ng) / double(np)));
  uint64_t rng = uint64_t(rank) * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL;
  const auto next = [&rng]() {
    uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  };

  const auto local_ranks = [&pt]
                           (sctl::Iterator<Long> r, sctl::ConstIterator<Type> q, const Long n, const bool upper = false) {  // batched binary search
    if (!n) return;
    if constexpr (is_device_vector_v<DevVec<Type>>) {  // device: thrust batched binary search
      DeviceScratch<Type, DevVec> q_d(n);
      DeviceScratch<Long, DevVec> r_d(n);
      const auto pol = detail::scratch_policy<DevVec, Type>();
      detail::hostToDevice(q, n, q_d.begin());
      if (upper) thrust::upper_bound(pol, pt.begin(), pt.end(), q_d.begin(), q_d.end(), r_d.begin());
      else       thrust::lower_bound(pol, pt.begin(), pt.end(), q_d.begin(), q_d.end(), r_d.begin());
      thrust::copy(r_d.begin(), r_d.end(), r);
    } else {                                                 // host: omp binary search (thrust host backend is serial)
      const Type* pp = thrust::raw_pointer_cast(pt.data());
      const Long m = (Long)pt.size();
      sctl::omp_par::parallel_for(n, [&](const Long i) { r[i] = (upper ? std::upper_bound(pp, pp + m, q[i]) : std::lower_bound(pp, pp + m, q[i])) - pp; }, false, n > 512);
    }
  };

  sctl::ScratchBuf<Type> bracket(2*ns);
  sctl::ScratchBuf<Long> bracket_rl(2*ns), bracket_rg(2*ns);
  [&comm,np,ns,Nl,Ng,&pt, &bracket,&bracket_rl,&bracket_rg,&local_ranks]() { // Set bracket, bracket_rl, bracket_rg
    sctl::ScratchBuf<Long> rcnt(np), rdsp(np);
    const sctl::StaticArray<Long,1> scnt{Nl ? 2 : 0};
    comm.Allgather(scnt+0, 1, rcnt.begin(), 1);
    std::exclusive_scan(rcnt.begin(), rcnt.end(), rdsp.begin(), Long(0));

    const sctl::StaticArray<Type,2> sbuf{Nl?pt[0]:Type{}, Nl?pt[Nl-1]:Type{}};
    sctl::ScratchBuf<Type> bnd(rdsp[np-1] + rcnt[np-1]), bnd2(rdsp[np-1] + rcnt[np-1]);
    comm.Allgatherv(sbuf+0, scnt[0], bnd.begin(), rcnt.begin(), rdsp.begin());
    sctl::omp_par::merge_sort(bnd.begin(), bnd.end());
    const Long B = sctl::omp_par::dedup_sorted(bnd.begin(), bnd2.begin(), bnd.size());

    sctl::ScratchBuf<Long> lr_b(B), gr_b(B); // each boundary's local then exact global rank
    local_ranks(lr_b.begin(), bnd2.begin(), B);
    comm.Allreduce(lr_b.begin(), gr_b.begin(), B, sctl::CommOp::SUM);

    sctl::omp_par::parallel_for(ns, [&](const Long i) {                // straddling boundary pair for target rank t
      const Long t = (i + 1) * Ng / np;
      const Long up = std::min(B-1, std::max<Long>(1, std::lower_bound(gr_b.begin(), gr_b.begin()+B, t) - gr_b.begin()));
      const Long lo = std::max<Long>(0, up - 1);                 // lo>=0 even when B==1 (degenerate all-equal data)
      bracket[i*2+0] = bnd2[lo];
      bracket_rl[i*2+0] = lr_b[lo];
      bracket_rg[i*2+0] = gr_b[lo];
      bracket[i*2+1] = bnd2[up];
      bracket_rl[i*2+1] = lr_b[up];
      bracket_rg[i*2+1] = gr_b[up];
    }, false, ns > 512);
  }();

  sctl::ScratchBuf<char> state(ns);
  enum CutState : char { ACTIVE = 0, DONE = 1, DONE_UPPER = 2 };
  std::fill(state.begin(), state.end(), (char)ACTIVE);


  const auto gather_pt = [&pt]
                         (sctl::Iterator<Type> out, sctl::ConstIterator<Long> idxs, Long n) {  // out[0,n) = pt[idxs[0,n)]: one gather (+D2H on device)
    if (!n) return;
    DeviceScratch<Long, DevVec> idx_d(n);
    DeviceScratch<Type, DevVec> gv_d(n);
    detail::hostToDevice(idxs, n, idx_d.begin());
    thrust::gather(detail::scratch_policy<DevVec, Type>(), idx_d.begin(), idx_d.end(), pt.begin(), gv_d.begin());
    thrust::copy(gv_d.begin(), gv_d.end(), out);
  };

  // out: idxs (this rank's chosen local indices), local_cand (their point values); returns their
  // count, at most MAXP. budget is constexpr -> no capture.
  const auto probe = [ns,np,Ng,&state,&bracket,&bracket_rl,&bracket_rg,&next,&gather_pt]
                     (sctl::ScratchBuf<Long>& idxs, sctl::ScratchBuf<Type>& local_cand) -> Long {
    const double budget_ = [&state,ns]() {  // concentrate the round's budget onto the shrinking active set
      Long active_cnt = 0;
      for (Long i = 0; i < ns; i++) active_cnt += (state[i] ? 0 : 1);
      return double(budget) * double(ns) / std::max<Long>(1, active_cnt);
    }();

    Long m = 0;
    const Long start = Long(next() % (uint64_t)ns);
    for (Long j = 0; j < ns && m < MAXP; j++) {
      const Long i = (start + j) % ns;
      const Long rl0 = bracket_rl[i*2+0], rl1 = bracket_rl[i*2+1];
      const Long rg0 = bracket_rg[i*2+0], rg1 = bracket_rg[i*2+1];
      if (state[i] || rl1 == rl0) continue;

      const double share = double(rl1 - rl0) / double(rg1 - rg0);
      const double u = double(next() >> 11) * 0x1p-53; // uniform [0,1): top 53 bits scaled by 2^-53
      if (u >= std::min(1.0, double(budget_) * share)) continue;

      const Long opt_rank = (i + 1) * Ng / np;
      const Long idx = rl0 + (rl1 - rl0) * (opt_rank - rg0) / (rg1 - rg0); // interpolate to the target
      idxs[m++] = std::min(rl1 - 1, std::max(rl0, idx));
    }
    gather_pt(local_cand.begin(), idxs.begin(), m);
    return m;
  };

  // in: local_cand[0,mloc) (this rank's probes); out: cand (all ranks' probes ++ active brackets, sorted+deduped). ret: |cand|.
  const auto gather_candidates = [&comm,np,ns,&state,&bracket]
                                 (sctl::ScratchBuf<Type>& cand, const sctl::ScratchBuf<Type>& local_cand, const Long mloc) -> Long {
    sctl::ScratchBuf<Long> cntb(np), dspb(np);
    comm.Allgather(sctl::Ptr2ConstItr<Long>(&mloc,1), 1, cntb.begin(), 1);
    std::exclusive_scan(cntb.begin(), cntb.end(), dspb.begin(), Long(0));
    Long S = dspb[np-1] + cntb[np-1];

    sctl::ScratchBuf<Type> cand_raw(S + 2*ns);  // gather + sort here, then dedup out-of-place into cand
    comm.Allgatherv((mloc ? local_cand.begin() : sctl::NullIterator<Type>()), mloc,
                     cand_raw.begin(), cntb.begin(), dspb.begin());
    for (Long i = 0; i < ns; i++) if (!state[i]) { // append active brackets
      cand_raw[S++] = bracket[i*2+0];
      cand_raw[S++] = bracket[i*2+1];
    }

    SCTL_ASSERT(cand.size() >= S);
    sctl::omp_par::merge_sort(cand_raw.begin(), cand_raw.begin() + S);
    return sctl::omp_par::dedup_sorted(cand_raw.begin(), cand.begin(), S);
  };

  // in: cand, S; out: lr, gr sized S+ns. gr[0,S) = exact global ranks of cand;
  // gr[S+i] = global upper_bound rank of bracket[i*2+0] (end of blo's duplicate run), folded into the same Allreduce.
  const auto global_ranks = [&comm,ns,&local_ranks,&bracket]
                            (sctl::ScratchBuf<Long>& lr, sctl::ScratchBuf<Long>& gr, const sctl::ScratchBuf<Type>& cand, Long S) {
    SCTL_ASSERT(lr.size() >= S+ns);
    SCTL_ASSERT(gr.size() >= S+ns);

    sctl::ScratchBuf<Type> blo(ns);
    for (Long i = 0; i < ns; i++) blo[i] = bracket[i*2+0];
    local_ranks(lr.begin(), cand.begin(), S);
    local_ranks(lr.begin()+S, blo.begin(), ns, /*upper*/true);
    comm.Allreduce(lr.begin(), gr.begin(), S+ns, sctl::CommOp::SUM);
  };

  // in: cand, lr, gr (sized S+ns), S; out: splitters + updated bracket*/state. ret: whether any cut is still active.
  const auto refine = [/*out:*/ &splitters,&state,&bracket,&bracket_rl,&bracket_rg,  /*in:*/ ns,Ng,np,tol]
                      (const sctl::ScratchBuf<Type>& cand, const sctl::ScratchBuf<Long>& lr, const sctl::ScratchBuf<Long>& gr, Long S) -> bool {
    return sctl::omp_par::parallel_reduce(ns, false, [&](const Long i) -> bool { // refine each active bracket toward its target rank; true if still active
      if (state[i]) return false;
      const Long t = (i + 1) * Ng / np;
      const Long up = std::lower_bound(gr.begin(), gr.begin()+S, t) - gr.begin(), lo = up - 1;

      const Long errlo = (lo >= 0) ? t - gr[lo] : t;
      const Long errup = (up < S) ? gr[up] - t : (Ng - t);
      splitters[i] = (errlo <= errup) ? cand[std::max<Long>(0,lo)] : cand[std::min<Long>(S-1,up)];
      if (lo < 0 || up >= S || std::min(errlo,errup) <= tol) {
        state[i] = DONE;
        return false;
      }

      if (gr[up] - gr[lo] < bracket_rg[i*2+1] - bracket_rg[i*2+0]) {  // bracket shrank: tighten toward target
        bracket[i*2+0]    = cand[lo];
        bracket[i*2+1]    = cand[up];
        bracket_rl[i*2+0] = lr[lo];
        bracket_rl[i*2+1] = lr[up];
        bracket_rg[i*2+0] = gr[lo];
        bracket_rg[i*2+1] = gr[up];
        return true;
      }

      // no shrink: cand[lo]==blo. Exact un-splittable test on blo's duplicate run [L,U).
      const Long L = gr[lo], U = gr[S+i];  // L = global lower_bound(blo), U = global upper_bound(blo)
      if (U <= t) return true; // run ends before target -> undersampled this round, keep probing
      // run straddles target: nearest endpoint is the best achievable.
      if (t - L <= U - t) {  // nearer endpoint L: splitter = blo (value in hand)
        splitters[i] = cand[lo];
        state[i] = DONE;
      }
      else                  state[i] = DONE_UPPER;                      // nearer endpoint U: splitter = successor of blo (resolved at loop end)
      return false;
    }, [](const bool a, const bool b) { return a || b; }, ns > 512);
  };

  sctl::ScratchBuf<Long> idxs(MAXP);
  sctl::ScratchBuf<Type> local_cand(MAXP), cand(np * MAXP + 2 * ns);  // cand: every rank's probes plus the active brackets
  for (Integer it = 0; it < MAXIT; it++) { // iterate: [ probe -> gather -> global-rank -> refine ] until every cut is within tol
    const Long mloc = probe(idxs, local_cand);
    const Long S = gather_candidates(cand, local_cand, mloc);
    sctl::ScratchBuf<Long> gr(S+ns), lr(S+ns);
    global_ranks(lr, gr, cand, S);
    if (!refine(cand, lr, gr, S)) break;
  }

  { // resolve upper-side frozen cuts: splitter = successor of blo (smallest global value > blo), one MIN-Allreduce
    Long m = 0;
    sctl::ScratchBuf<Long> up_cuts(ns);
    for (Long i = 0; i < ns; i++) if (state[i] == DONE_UPPER) up_cuts[m++] = i;
    if (m) {
      sctl::ScratchBuf<Long> uidx(m);
      { // uidx <-- local index of first point > blo
        sctl::ScratchBuf<Type> bvals(m);
        for (Long k = 0; k < m; k++) bvals[k] = bracket[up_cuts[k]*2+0];
        local_ranks(uidx.begin(), bvals.begin(), m, /*upper*/true);
      }

      sctl::ScratchBuf<Type> sloc(m);
      { // sloc <-- successor value pt[uidx] (or bhi where this rank has no point > blo)
        sctl::ScratchBuf<Long> gidx(m);
        for (Long k = 0; k < m; k++) gidx[k] = std::min(uidx[k], Nl-1);
        if (Nl > 0) gather_pt(sloc.begin(), gidx.begin(), m);
        for (Long k = 0; k < m; k++) sloc[k] = (Nl > 0 && uidx[k] < Nl) ? sloc[k] : bracket[up_cuts[k]*2+1];
      }

      sctl::ScratchBuf<Type> sglob(m);
      comm.Allreduce<sctl::CommOp::MIN>(sloc.begin(), sglob.begin(), m);
      for (Long k = 0; k < m; k++) splitters[up_cuts[k]] = sglob[k];
    }
  }
}

/** As above, summing the global count `Ng` here. */
template <class Type, template <class...> class DevVec>
void determineSplitters(sctl::ScratchBuf<Type>& splitters, const DevVec<Type>& pt, const Comm& comm) {
  const Long Nl = static_cast<Long>(pt.size());
  Long Ng = 0;
  comm.Allreduce(sctl::Ptr2ConstItr<Long>(&Nl, 1), sctl::Ptr2Itr<Long>(&Ng, 1), 1, sctl::CommOp::SUM);
  determineSplitters(splitters, pt, comm, Ng);
}

}  // namespace detail_determineSplitters

// 2:1 balance closure rule (leaf form of Tree::UpdateRefinement's touching-neighbor rule): every
// same-depth neighbor octant of a non-leaf node must exist, so that neighbor's parent must be
// non-leaf too. Below: the predicates, the boundary complete-tree fill the closure is seeded from,
// and the leaves rebuilt from the closed non-leaf set.
namespace detail_balance21 {
using detail::AnchorWalkFunctor;
using detail::WalkMode;
using detail::scratch_policy;

// Longest possible fill (zero anchors): at most 2^DIM nodes per level.
template <Integer DIM> constexpr Long COMPLETE_TREE_MAX = (Long)MAX_DEPTH * ((Long)1 << DIM) + 1;

// Coarsest complete-tree nodes filling the Morton interval [start_node, end_target). The functor
// returns the node count it wrote.
template <Integer DIM, template <class...> class DevVec>
Long completeTree(Morton<DIM>* out, const Morton<DIM>& start_node, const Morton<DIM>& end_target) {
  const auto pol = scratch_policy<DevVec, Morton<DIM>>();
  DeviceScratch<Long, DevVec> off(1), cnt(1);
  thrust::fill(pol, off.begin(), off.end(), Long(0));
  const AnchorWalkFunctor<DIM, WalkMode::Write> fw{nullptr, 0, start_node, end_target, thrust::raw_pointer_cast(off.data()), out};
  thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(1), cnt.begin(), fw);
  Long n = 0;
  thrust::copy(cnt.begin(), cnt.end(), &n);
  SCTL_ASSERT_MSG(n <= COMPLETE_TREE_MAX<DIM>, "completeTree: output exceeded the fill bound.");
  return n;
}

// True for nodes that have children (the next node in walk order is a descendant).
template <Integer DIM> struct NonLeafPred {
  const Morton<DIM>* tree;
  Long Nn;
  Morton<DIM> next_first;  // walk-order successor of tree[Nn-1]
  SCTL_GPU_HD bool operator()(Long i) const {
    return tree[i].isAncestor((i + 1 < Nn) ? tree[i + 1] : next_first);
  }
};

template <Integer DIM> struct InvalidDepthPred {
  SCTL_GPU_HD bool operator()(const Morton<DIM>& m) const { return m.depth == Morton<DIM>::INVALID_DEPTH; }
};


// First child of a non-leaf node: same mid, one level deeper.
template <Integer DIM> struct FirstChild {
  SCTL_GPU_HD Morton<DIM> operator()(const Morton<DIM>& s) const { return Morton<DIM>(s.mid, (uint8_t)(s.Depth() + 1)); }
};

/** `tree`, this rank's slice, completed to the whole domain by the ancestors of its two boundaries,
 *  sorted. `full` must hold `tree.size() + 2 * COMPLETE_TREE_MAX`; returns the count written. */
template <Integer DIM, template <class...> class DevVec, class Policy>
Long completeSlice(const Policy& pol, const DevVec<Morton<DIM>>& tree, const sctl::ScratchBuf<Morton<DIM>>& mins, Long rank, Long np, Morton<DIM> end_target, DeviceScratch<Morton<DIM>, DevVec>& full) {
  using NodeT = Morton<DIM>;
  constexpr Long BND = COMPLETE_TREE_MAX<DIM>;
  const Long Nn = (Long)tree.size();
  DeviceScratch<NodeT, DevVec> lf(rank > 0 ? BND : 0), rt(rank + 1 < np ? BND : 0);
  Long nl = 0, nr = 0;
  if (rank > 0) nl = completeTree<DIM, DevVec>(thrust::raw_pointer_cast(lf.data()), NodeT{}, mins[rank]);
  if (rank + 1 < np) nr = completeTree<DIM, DevVec>(thrust::raw_pointer_cast(rt.data()), end_target, NodeT{}.Next());
  thrust::copy(pol, lf.begin(), lf.begin() + nl, full.begin());
  thrust::copy(pol, tree.begin(), tree.end(), full.begin() + nl);
  thrust::copy(pol, rt.begin(), rt.begin() + nr, full.begin() + nl + Nn);
  return nl + Nn + nr;
}

/** Leaves of the balanced non-leaf set `S[0,n)`: the walk between the first children of consecutive
 *  non-leaf nodes, within [lo, hi). `S` is sorted, so the first children are too, and those within
 *  [lo, hi) are one run. */
template <Integer DIM, template <class...> class DevVec, class Policy>
void leavesFromNonLeaf(const Policy& pol, DevVec<Morton<DIM>>& tree, const Morton<DIM>* S, Long n, Morton<DIM> lo, Morton<DIM> hi) {
  using It = detail::ScratchIterator<Morton<DIM>, DevVec>;
  DeviceScratch<Morton<DIM>, DevVec> anch(n), bnd(2);
  DeviceScratch<Long, DevVec> pos_d(2);
  thrust::transform(pol, It(const_cast<Morton<DIM>*>(S)), It(const_cast<Morton<DIM>*>(S)) + n, anch.begin(), FirstChild<DIM>{});
  const Morton<DIM> b[2] = {lo, hi};
  detail::hostToDevice(b, 2, bnd.begin());
  thrust::lower_bound(pol, anch.begin(), anch.begin() + n, bnd.begin(), bnd.end(), pos_d.begin());
  Long pos[2];
  detail::deviceToHost(pos_d.data(), 2, pos);
  detail::treeFromAnchors<DIM>(tree, thrust::raw_pointer_cast(anch.data()) + pos[0], pos[1] - pos[0], lo, hi);
}

}  // namespace detail_balance21

// 2:1 balance on either backend: local closure over the sorted non-leaf set (ClosureHash, or
// ClosureFrontier where a node's code does not fit 64 bits), then redistribute by `mins` and dedup,
// then rebuild the leaves. On the device the data never leaves it: MPI reads the device buffers.
namespace detail_balance21_closure {
using detail::local_sort;

// Expand one frontier node: for each distinct parent-neighbor of its 3^DIM same-depth neighbors
// (the p2n map, in device scratch: <= 2^DIM of them), emit it if absent from the sorted non-leaf set S.
template <Integer DIM, sctl::Periodicity PER> struct ParentNbrSearch {
  static constexpr Integer MAX_CHILD = (1u << DIM);
  static constexpr Integer K = sctl::pow<DIM, Integer>(3);
  const Morton<DIM>* F;      // frontier nodes to expand
  const Morton<DIM>* S;      // sorted non-leaf set to search
  Long ns;
  const Integer* p_nbr_lst;  // distinct parent-neighbors per child slot (K stride)
  const Integer* p_nbr_cnt;
  Long base;
  Morton<DIM>* out;          // MAX_CHILD slots per frontier node

  // One thread per (frontier node, slot).
  SCTL_GPU_HD void operator()(Long e) const {
    using NodeT = Morton<DIM>;
    const Long t = base + e / MAX_CHILD;
    const Integer j = (Integer)(e % MAX_CHILD);
    NodeT inv;
    inv.depth = NodeT::INVALID_DEPTH;
    NodeT& w = out[e];
    const NodeT s = F[t];
    const Integer d = s.Depth();
    const Integer p2n = s.Path2Node();
    if (!d || j >= p_nbr_cnt[p2n]) {
      w = inv;
      return;
    }
    const NodeT p = s.Ancestor((uint8_t)(d - 1));
    const NodeT q = p.template NbrList<PER>((uint8_t)(d - 1))[p_nbr_lst[p2n * K + j]];
    if (q.Depth() == NodeT::INVALID_DEPTH) {
      w = inv;
      return;
    }
    const Long lo = detail::lowerBound(S, Long(0), ns, q);
    w = (lo < ns && !(S[lo] < q) && !(q < S[lo])) ? inv : q;
  }
};

// Distinct parent-neighbors per child slot, from sctl's nbr_path table: `pc[i]` of them for child slot `i`, listed
// in `pl[i * 3^DIM, ...)`.
template <Integer DIM, template <class...> class DevVec>
void parentNbrTables(DeviceScratch<Integer, DevVec>& pl_d, DeviceScratch<Integer, DevVec>& pc_d) {
  constexpr Integer K = sctl::pow<DIM, Integer>(3);
  constexpr Integer MAX_CHILD = (1u << DIM);
  sctl::ScratchBuf<Integer> pl(MAX_CHILD * K), pc(MAX_CHILD);
  for (Integer i = 0; i < MAX_CHILD * K; i++) pl[i] = 0;
  for (Integer i = 0; i < MAX_CHILD; i++) pc[i] = 0;
  const auto& tbl = sctl::tree_detail::nbr_path_table<DIM>();
  for (Integer i = 0; i < MAX_CHILD; i++) {
    for (Integer k = 0; k < K; k++) {
      const Integer v = tbl[i][k].p_nbr;
      bool seen = false;
      for (Integer j = 0; j < pc[i]; j++) seen |= (pl[i * K + j] == v);
      if (!seen) pl[i * K + pc[i]++] = v;
    }
  }
  detail::hostToDevice(pl.begin(), pl.end() - pl.begin(), pl_d.begin());
  detail::hostToDevice(pc.begin(), pc.end() - pc.begin(), pc_d.begin());
}

// Expand only the nodes added in the previous round, looking their parent-neighbors up in the
// non-leaf set.
template <Integer DIM, template <class...> class DevVec>
void ClosureFrontier(DevVec<Morton<DIM>>& S, sctl::Periodicity periodicity) {
  using NodeT = Morton<DIM>;
  constexpr Integer K = sctl::pow<DIM, Integer>(3);
  constexpr Integer MAX_CHILD = (1u << DIM);
  const auto pol = detail::scratch_policy<DevVec, NodeT>();
  DeviceScratch<Integer, DevVec> pl_d(MAX_CHILD * K), pc_d(MAX_CHILD);
  parentNbrTables<DIM>(pl_d, pc_d);

  // Per-round buffers come from the scratch pool: `buf`, `add` (at most MAX_CHILD per frontier
  // node) and the merge target. `F` and `S` outlive a round, so they grow geometrically.
  const auto grow = [](DevVec<NodeT>& v, Long need) {  // the caller rewrites the range straight after
    if ((Long)v.size() < need) detail::resizeDiscard(v, std::max<Long>(need, 2 * (Long)v.size()));
  };
  DevVec<NodeT>& F = detail::PersistentBuffer<NodeT, DevVec, detail::Buf::Frontier>();
  detail::resizeDiscard(F, (Long)S.size());
  thrust::copy(pol, S.begin(), S.end(), F.begin());
  Long ns = (Long)S.size(), nf = ns;
  // The rounds are a cap, not the end condition: a round adds the parent-neighbors of what the
  // previous one added, so the requirement moves one level coarser each time and the closure settles
  // within MAX_DEPTH rounds. Reaching the cap means it did not, which would leave the tree
  // unbalanced, so record how the loop ended rather than let the cap end it with nothing said.
  bool settled = false;
  for (Integer round = 0; round < 4 * MAX_DEPTH; round++) {
    if (!nf) {
      settled = true;
      break;
    }
    const Long chunk = std::min<Long>(nf, 4000000 / MAX_CHILD + 1);
    DeviceScratch<NodeT, DevVec> buf(chunk * MAX_CHILD), add(nf * MAX_CHILD);

    Long nadd = 0;
    for (Long c0 = 0; c0 < nf; c0 += chunk) {
      const Long nc = std::min<Long>(chunk, nf - c0);
      detail::dispatchPeriodicity<DIM>(periodicity, [&pol, c0, nc, &F, &S, ns, &pl_d, &pc_d, &buf](auto per_c) {
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), nc * MAX_CHILD, ParentNbrSearch<DIM, decltype(per_c)::value>{
            thrust::raw_pointer_cast(F.data()), thrust::raw_pointer_cast(S.data()), ns,
            thrust::raw_pointer_cast(pl_d.data()), thrust::raw_pointer_cast(pc_d.data()), c0, thrust::raw_pointer_cast(buf.data())});
      });
      const Long nkeep = thrust::remove_if(pol, buf.begin(), buf.begin() + nc * MAX_CHILD, detail_balance21::InvalidDepthPred<DIM>{}) - buf.begin();
      thrust::copy(pol, buf.begin(), buf.begin() + nkeep, add.begin() + nadd);
      nadd += nkeep;
    }
    if (!nadd) {
      settled = true;
      break;
    }
    local_sort(pol, add, nadd);
    nadd = detail::local_unique(pol, add, nadd);

    { // merge S and the new nodes, then hand the result back to S
      DeviceScratch<NodeT, DevVec> m(ns + nadd);
      thrust::merge(pol, S.begin(), S.begin() + ns, add.begin(), add.begin() + nadd, m.begin());
      grow(S, ns + nadd);
      thrust::copy(pol, m.begin(), m.end(), S.begin());
    }
    grow(F, nadd);  // next round expands only the new nodes
    thrust::copy(pol, add.begin(), add.begin() + nadd, F.begin());
    ns += nadd;
    nf = nadd;
  }
  SCTL_ASSERT_MSG(settled, "ClosureFrontier: the 2:1 closure did not settle within the rounds allowed");
  S.resize(ns);
}


using detail::nodeKey;
using detail::hashInsert;
using detail::EMPTY_KEY;

SCTL_GPU_HD inline unsigned long long addU64(unsigned long long* p, unsigned long long v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return atomicAdd(p, v);
#else
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

template <Integer DIM> struct HashInsertAll {
  const Morton<DIM>* S;
  unsigned long long* table;
  std::uint64_t mask;
  SCTL_GPU_HD void operator()(Long i) const { hashInsert(table, mask, nodeKey(S[i])); }
};

// ParentNbrSearch against the hash set: a parent-neighbor of a frontier node that the set lacks goes into it and
// onto the end of `all`, which holds the set's nodes in the order they went in. The frontier is all[base, ...),
// below where the new nodes land.
template <Integer DIM, sctl::Periodicity PER> struct ParentNbrInsert {
  static constexpr Integer MAX_CHILD = (1u << DIM);
  static constexpr Integer K = sctl::pow<DIM, Integer>(3);
  Morton<DIM>* all;
  Long base;
  const Integer* p_nbr_lst;
  const Integer* p_nbr_cnt;
  unsigned long long* table;
  std::uint64_t mask;
  unsigned long long* count;  // nodes in `all`

  // One thread per (frontier node, slot).
  SCTL_GPU_HD void operator()(Long e) const {
    const Morton<DIM> s = all[base + e / MAX_CHILD];
    const Integer j = (Integer)(e % MAX_CHILD);
    const Integer d = s.Depth();
    const Integer p2n = s.Path2Node();
    if (!d || j >= p_nbr_cnt[p2n]) return;
    const Morton<DIM> p = s.Ancestor((uint8_t)(d - 1));
    const Morton<DIM> q = p.template NbrList<PER>((uint8_t)(d - 1))[p_nbr_lst[p2n * K + j]];
    if (q.Depth() == Morton<DIM>::INVALID_DEPTH || !hashInsert(table, mask, nodeKey(q))) return;
    all[addU64(count, 1)] = q;
  }
};

// ClosureFrontier with a hash set of node keys for the membership tests: it also deduplicates what a round adds, so
// a round is one kernel and one count read back, and the set is sorted once at the end.
template <Integer DIM, template <class...> class DevVec>
void ClosureHash(DevVec<Morton<DIM>>& S, sctl::Periodicity periodicity) {
  using NodeT = Morton<DIM>;
  constexpr Integer K = sctl::pow<DIM, Integer>(3);
  constexpr Integer MAX_CHILD = (1u << DIM);
  const auto pol = detail::scratch_policy<DevVec, NodeT>();
  DeviceScratch<Integer, DevVec> pl_d(MAX_CHILD * K), pc_d(MAX_CHILD);
  parentNbrTables<DIM>(pl_d, pc_d);

  Long n = (Long)S.size(), base = 0;
  DevVec<unsigned long long> table;
  DeviceScratch<unsigned long long, DevVec> count(1);
  const unsigned long long n0 = (unsigned long long)n;
  detail::hostToDevice(&n0, 1, count.begin());
  bool settled = false;
  for (Integer round = 0; round < 4 * MAX_DEPTH; round++) {
    const Long nf = n - base;
    if (!nf) {
      settled = true;
      break;
    }
    const Long need = n + nf * MAX_CHILD;
    if (2 * need > (Long)table.size()) {  // at most half full, so a probe always ends
      Long cap = 1024;
      while (cap < 4 * need) cap *= 2;
      detail::resizeDiscard(table, cap);
      thrust::fill(pol, table.begin(), table.end(), EMPTY_KEY);
      thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), n, HashInsertAll<DIM>{thrust::raw_pointer_cast(S.data()), thrust::raw_pointer_cast(table.data()), (std::uint64_t)(cap - 1)});
    }
    if ((Long)S.size() < need) S.resize(need);  // keeps the nodes already there
    detail::dispatchPeriodicity<DIM>(periodicity, [&pol, &S, base, nf, &pl_d, &pc_d, &table, &count](auto per_c) {
      thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), nf * MAX_CHILD, ParentNbrInsert<DIM, decltype(per_c)::value>{
          thrust::raw_pointer_cast(S.data()), base, thrust::raw_pointer_cast(pl_d.data()), thrust::raw_pointer_cast(pc_d.data()),
          thrust::raw_pointer_cast(table.data()), (std::uint64_t)(table.size() - 1), thrust::raw_pointer_cast(count.data())});
    });
    unsigned long long n_new = 0;
    thrust::copy(count.begin(), count.end(), &n_new);
    base = n;
    n = (Long)n_new;
  }
  SCTL_ASSERT_MSG(settled, "ClosureHash: the 2:1 closure did not settle within the rounds allowed");
  S.resize(n);
  local_sort(pol, S, n);
}


// Whole 2:1 balance: extract the non-leaf set, close it, redistribute, rebuild leaves.
template <Integer DIM, template <class...> class DevVec>
void balanceTreeDist(DevVec<Morton<DIM>>& tree, const sctl::ScratchBuf<Morton<DIM>>& mins, const Comm& comm, sctl::Periodicity periodicity) {
  using NodeT = Morton<DIM>;
  const Long rank = comm.Rank(), np = comm.Size();
  const NodeT end_target = (rank + 1 < np) ? mins[rank + 1] : NodeT{}.Next();
  const Long Nn = (Long)tree.size();

  const auto pol = detail::scratch_policy<DevVec, NodeT>();
  DevVec<NodeT>& S = detail::PersistentBuffer<NodeT, DevVec, detail::Buf::Closure>();
  { // extend the slice to the whole domain, then take its non-leaf nodes
    DeviceScratch<NodeT, DevVec> full(Nn + 2 * detail_balance21::COMPLETE_TREE_MAX<DIM>);
    const Long Nf = detail_balance21::completeSlice<DIM, DevVec>(pol, tree, mins, rank, np, end_target, full);
    const detail_balance21::NonLeafPred<DIM> is_nonleaf{thrust::raw_pointer_cast(full.data()), Nf, NodeT{}.Next()};
    if constexpr (detail::is_device_vector_v<DevVec<NodeT>>) {
      DeviceScratch<Long, DevVec> ix(Nf);
      const Long k = thrust::copy_if(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nf), ix.begin(), is_nonleaf) - ix.begin();
      detail::resizeDiscard(S, k);
      thrust::gather(pol, ix.begin(), ix.begin() + k, full.begin(), S.begin());
    } else {  // thrust's OMP copy_if faults when the team is smaller than asked for, so OpenMP directly
      const NodeT* const fp = thrust::raw_pointer_cast(full.data());
      // A count of chunks, not threads: the second pass writes where the first pass's counts say, so
      // the two must cut `full` the same way.
      const Integer nchunk = (SCTL_IN_PARALLEL() ? 1 : SCTL_GET_MAX_THREADS());
      sctl::ScratchBuf<Long> dsp(nchunk + 1);
      dsp[0] = 0;
      #pragma omp parallel for schedule(static) num_threads(nchunk)
      for (Integer c = 0; c < nchunk; c++) {
        Long cnt = 0;
        for (Long i = Nf * c / nchunk; i < Nf * (c + 1) / nchunk; i++) cnt += is_nonleaf(i);
        dsp[c + 1] = cnt;
      }
      std::inclusive_scan(dsp.begin() + 1, dsp.end(), dsp.begin() + 1);
      detail::resizeDiscard(S, dsp[nchunk]);
      NodeT* const sp = thrust::raw_pointer_cast(S.data());
      #pragma omp parallel for schedule(static) num_threads(nchunk)
      for (Integer c = 0; c < nchunk; c++) {
        Long o = dsp[c];
        for (Long i = Nf * c / nchunk; i < Nf * (c + 1) / nchunk; i++) if (is_nonleaf(i)) sp[o++] = fp[i];
      }
    }
  }
  if constexpr (MortonCode<DIM>::IntKeyIsExact) ClosureHash<DIM>(S, periodicity);
  else ClosureFrontier<DIM>(S, periodicity);
  #ifdef SCTL_HAVE_MPI
  if (np > 1) { // redistribute so rank r keeps [mins[r], mins[r+1]); device buffers go straight into MPI (CUDA-aware)
    sctl::ScratchBuf<Long> scnt(np), rcnt(np);
    { // S is sorted, so each rank's block is contiguous: split at the mins
      DeviceScratch<NodeT, DevVec> mins_d(np);
      detail::hostToDevice(mins.begin(), mins.end() - mins.begin(), mins_d.begin());
      detail::sendCounts(scnt.begin(), S, (Long)S.size(), mins_d, np);
    }
    const Long Nrecv = detail::transposeCountsSparse(scnt, rcnt, detail::TAG_CLOSURE_COUNTS, comm);
    DevVec<NodeT>& recv = detail::PersistentBuffer<NodeT, DevVec, detail::Buf::ClosureRecv>();
    detail::exchangePooled(pol, S, Long(0), (Long)S.size(), recv, Nrecv, scnt, rcnt, comm);
    local_sort(pol, recv, Nrecv);  // np sorted runs -> one sorted block
    S.swap(recv);
  }
  #endif
  S.resize(detail::local_unique(pol, S, (Long)S.size()));

  detail_balance21::leavesFromNonLeaf<DIM, DevVec>(pol, tree, thrust::raw_pointer_cast(S.data()), (Long)S.size(), mins[rank], end_target);
}

}  // namespace detail_balance21_closure

// Ghost-layer placeholders (distributed), mirroring Tree::UpdateRefinement's halo scheme: send
// each owned node to every rank whose owned interval meets its coarse neighborhood (NbrList at
// depth d0-halo_size; the self entry keeps the boundary-ancestor chain ghosted). Received ghosts
// are spliced around the owned slice with complete-tree fill -> full-domain tree, coarse outside the halo.
namespace detail_addGhostNodes {
using detail::WalkMode;
using detail::local_sort;
using detail::lowerBound;

template <Integer DIM> struct GhostPair {
  Long p;
  Morton<DIM> m;
  SCTL_GPU_HD bool operator<(const GhostPair& o) const { return p < o.p || (!(o.p < p) && m < o.m); }
};

template <Integer DIM, WalkMode MODE, sctl::Periodicity PER> struct GhostSendFunctor {
  static constexpr Integer K = sctl::pow<DIM, Integer>(3);
  const Morton<DIM>* tree;
  const Morton<DIM>* A;  // partition boundaries: A[r] is rank r's first node, lex order
  Morton<DIM> lo, hi;    // this rank's owned interval [lo, hi)
  Long np, rank;
  Integer halo;
  const Long* offsets;      // WalkMode::Write only
  GhostPair<DIM>* out;      // WalkMode::Write only

  SCTL_GPU_HD Long operator()(Long i) const {
    const Morton<DIM>& X = tree[i];
    const Integer lvl = (Integer(X.depth) > halo ? Integer(X.depth) - halo : 0);
    { // Every neighbor strictly inside [lo, hi) belongs to this rank, so nothing is sent and the
      // 3^DIM list need not be built. Strict on the low side: a neighbor starting exactly at `lo`
      // would make the lower_bound below return `rank`, and `p0 = lb - 1` would reach rank-1.
      Morton<DIM> nb0, nb1;
      X.NbrRange(nb0, nb1, uint8_t(lvl), PER);
      if (lo < nb0 && !(hi < nb1)) return 0;
    }
    const auto nl = X.template NbrList<PER>(uint8_t(lvl));
    Long count = 0;
    GhostPair<DIM>* w = nullptr;
    if constexpr (MODE == WalkMode::Write) w = out + offsets[i];
    for (Integer k = 0; k < K; k++) {
      const Morton<DIM>& m = nl[k];
      if (m.depth == Morton<DIM>::INVALID_DEPTH) continue;
      Long p0 = lowerBound(A, Long(0), np, m.DFD()) - 1;
      if (p0 < 0) p0 = 0;
      const Long p1 = lowerBound(A, Long(0), np, m.Next());
      for (Long p = p0; p < p1; p++) {
        if (p == rank) continue;
        if constexpr (MODE == WalkMode::Write) w[count] = GhostPair<DIM>{p, X};
        ++count;
      }
    }
    return count;
  }
};


template <Integer DIM> struct GhostPairToMid {
  SCTL_GPU_HD Morton<DIM> operator()(const GhostPair<DIM>& gp) const { return gp.m; }
};

// Splice ghost placeholders into `tree`; outputs the [begin, end) index range of the owned nodes
// within the updated list. halo_size < 0 exchanges no neighbor nodes but still splices the coarse
// complete-tree fill, so the list is full-domain on every rank (as in Tree::UpdateRefinement).
template <Integer DIM, template <class...> class DevVec, class Halo>
void addGhostNodes(DevVec<Morton<DIM>>& tree, const sctl::ScratchBuf<Morton<DIM>>& mins, const Comm& comm, Integer halo_size, sctl::Periodicity periodicity, Long& owned_begin, Long& owned_end,
                   Halo* halo) {
  using NodeT = Morton<DIM>;
  const Long rank = comm.Rank();
  const Long np = comm.Size();

  const Long Nn = static_cast<Long>(tree.size());
  owned_begin = 0;
  owned_end = Nn;
  if (np == 1) {  // no peer wants anything, but the halo still has to say so
    if (halo) halo->clear(np);
    return;
  }

  // `mins` is the partition: mins[r] is rank r's first node, in code and depth alike, so the
  // boundaries need no gathering here.
  const NodeT lo = mins[rank], hi = (rank + 1 < np) ? mins[rank + 1] : NodeT{}.Next();
  const auto pol = detail::scratch_policy<DevVec, NodeT>();
  DeviceScratch<NodeT, DevVec> mins_d(np);
  detail::hostToDevice(mins.begin(), mins.end() - mins.begin(), mins_d.begin());
  // halo_size < 0 exchanges no neighbor nodes, so the scan is skipped and `pairs` stays empty. The
  // count and write passes are separate blocks because `pairs` is a pool slice: its size has to be
  // known at construction, and the scan is what produces it.
  const Long Nscan = (halo_size >= 0 ? Nn : 0);
  DeviceScratch<Long, DevVec> offsets(Nscan ? Nscan + 1 : 0);  // and the total past them
  Long npairs_tot = 0;
  if (Nscan) { // how many (dest rank, node) pairs each owned node produces
    DeviceScratch<Long, DevVec> counts(Nn);  // released before `pairs` is taken, so the pool stays LIFO
    detail::dispatchPeriodicity<DIM>(periodicity, [&pol, &tree, &mins_d, lo, hi, np, rank, halo_size, Nn, &counts](auto per_c) {
      const GhostSendFunctor<DIM, WalkMode::Count, decltype(per_c)::value> fc{thrust::raw_pointer_cast(tree.data()), thrust::raw_pointer_cast(mins_d.data()), lo, hi, np, rank, halo_size, nullptr, nullptr};
      thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nn), counts.begin(), fc);
    });
    npairs_tot = detail::scanCounts(pol, counts, offsets, Nn);
  }
  Long npairs = 0;
  DeviceScratch<GhostPair<DIM>, DevVec> pairs(npairs_tot);
  if (Nscan) { // emit the pairs, sort by (dest rank, node), drop duplicates
    detail::dispatchPeriodicity<DIM>(periodicity, [&pol, &tree, &mins_d, lo, hi, np, rank, halo_size, Nn, &offsets, &pairs](auto per_c) {
      const GhostSendFunctor<DIM, WalkMode::Write, decltype(per_c)::value> fw{thrust::raw_pointer_cast(tree.data()), thrust::raw_pointer_cast(mins_d.data()), lo, hi, np, rank, halo_size,
                                                                              thrust::raw_pointer_cast(offsets.data()), thrust::raw_pointer_cast(pairs.data())};
      thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nn), thrust::make_discard_iterator(), fw);
    });
    local_sort(pol, pairs, npairs_tot);
    npairs = detail::local_unique(pol, pairs, npairs_tot);
  }

  Long Nrecv = 0;
  sctl::ScratchBuf<Long> scnt(np), rcnt(np);
  std::fill(scnt.begin(), scnt.end(), Long(0));
  std::fill(rcnt.begin(), rcnt.end(), Long(0));
  DeviceScratch<NodeT, DevVec> send_mid(npairs);
  if (halo_size >= 0) { // per-destination segments and counts; pairs are sorted by (dest rank, node). Without a halo no rank sends anything, and halo_size is the same on every rank.
    sctl::ScratchBuf<GhostPair<DIM>> keys(np);
    for (Long r = 0; r < np; r++) keys[r] = GhostPair<DIM>{r, NodeT{}};
    DeviceScratch<GhostPair<DIM>, DevVec> keys_d(np);
    detail::hostToDevice(keys.begin(), keys.end() - keys.begin(), keys_d.begin());
    detail::sendCounts(scnt.begin(), pairs, npairs, keys_d, np);
    Nrecv = detail::transposeCountsSparse(scnt, rcnt, detail::TAG_GHOST_COUNTS, comm);
    thrust::transform(pol, pairs.begin(), pairs.begin() + npairs, send_mid.begin(), GhostPairToMid<DIM>{});
  }
  DeviceScratch<NodeT, DevVec> ghost(Nrecv);
  if (halo_size >= 0) detail::alltoallv<DevVec>(pol, thrust::raw_pointer_cast(send_mid.data()), thrust::raw_pointer_cast(ghost.data()), scnt, rcnt, sizeof(NodeT), comm);
  // sorted: each source's segment is sorted and source owned-intervals are ordered
  const Long Nsplit = thrust::lower_bound(pol, ghost.begin(), ghost.end(), mins[rank]) - ghost.begin();

  const NodeT* gp = thrust::raw_pointer_cast(ghost.data());
  // each walk's n+1 pairs, and the total past them
  DeviceScratch<Long, DevVec> off_l(rank > 0 ? Nsplit + 2 : 0), off_r(rank + 1 < np ? Nrecv - Nsplit + 2 : 0);
  const Long L = (rank > 0) ? detail::anchorWalkCount<DIM, DevVec>(off_l, gp, Nsplit, NodeT{}, mins[rank]) : 0;
  const Long R = (rank + 1 < np) ? detail::anchorWalkCount<DIM, DevVec>(off_r, gp + Nsplit, Nrecv - Nsplit, mins[rank + 1], NodeT{}.Next()) : 0;
  DeviceScratch<NodeT, DevVec> left(L), right(R);
  if (L) detail::anchorWalkWrite<DIM, DevVec>(thrust::raw_pointer_cast(left.data()), thrust::raw_pointer_cast(off_l.data()), gp, Nsplit, NodeT{}, mins[rank]);
  if (R) detail::anchorWalkWrite<DIM, DevVec>(thrust::raw_pointer_cast(right.data()), thrust::raw_pointer_cast(off_r.data()), gp + Nsplit, Nrecv - Nsplit, mins[rank + 1], NodeT{}.Next());

  // Swapped rather than assigned, so `tree` and this retained buffer trade storage each build
  // instead of one being freed and the other allocated.
  DevVec<NodeT>& merged = detail::PersistentBuffer<NodeT, DevVec, detail::Buf::GhostMerge>();
  detail::resizeDiscard(merged, L + Nn + R);
  thrust::copy(pol, left.begin(), left.end(), merged.begin());
  thrust::copy(pol, tree.begin(), tree.end(), merged.begin() + L);
  thrust::copy(pol, right.begin(), right.end(), merged.begin() + L + Nn);
  tree.swap(merged);
  owned_begin = L;
  owned_end = L + Nn;

  if (halo) {  // the exchange above, with each node sent and received found in the merged list
    halo->scnt.ReInit(np);
    halo->rcnt.ReInit(np);
    std::copy(scnt.begin(), scnt.begin() + np, halo->scnt.begin());
    std::copy(rcnt.begin(), rcnt.begin() + np, halo->rcnt.begin());
    const detail::FindFunctor<NodeT> find{thrust::raw_pointer_cast(tree.data()), (Long)tree.size()};
    halo->sidx.resize(npairs);
    halo->ridx.resize(Nrecv);
    thrust::transform(pol, send_mid.begin(), send_mid.end(), halo->sidx.begin(), find);
    thrust::transform(pol, ghost.begin(), ghost.end(), halo->ridx.begin(), find);
  }
}

}  // namespace detail_addGhostNodes

// Optional per-node flags, mirroring sctl::Tree::GetNodeAttr.
namespace detail_nodeAttr {

// Leaf: no child of this node follows it (sctl's test). Ghost: outside the owned index range.
template <Integer DIM, class AttrT> struct NodeAttrFunctor {
  const Morton<DIM>* tree;
  Long n, owned_begin, owned_end;
  SCTL_GPU_HD AttrT operator()(Long i) const {
    AttrT a{};
    a.Leaf = !(i + 1 < n && tree[i].isAncestor(tree[i + 1]));
    a.Ghost = (i < owned_begin || i >= owned_end);
    return a;
  }
};

}  // namespace detail_nodeAttr

// Optional per-node connectivity, mirroring sctl::Tree::GetNodeLists but structure-of-arrays.
namespace detail_nodeLists {

// Connectivity in one pass, written straight into the caller's arrays: every node looks up its parent,
// its children and its same-level neighbors by key.

// A node's index in the node list, or -1: by its key in a hash table where the key fits a word
// (MortonCode::IntKeyIsExact), by binary search in the sorted list where it does not.
template <Integer DIM> struct NodeIndex {
  const Morton<DIM>* tree;
  Long n;
  const unsigned long long* keys;
  const Long* vals;
  std::uint64_t mask;
  SCTL_GPU_HD Long operator()(const Morton<DIM>& m) const {
    if constexpr (MortonCode<DIM>::IntKeyIsExact) return detail::mapFind(keys, vals, mask, detail::nodeKey(m));
    else return detail::FindFunctor<Morton<DIM>>{tree, n}(m);
  }
};

template <Integer DIM> struct MapInsertAll {
  const Morton<DIM>* tree;
  unsigned long long* keys;
  Long* vals;
  std::uint64_t mask;
  SCTL_GPU_HD void operator()(Long i) const { detail::mapInsert(keys, vals, mask, detail::nodeKey(tree[i]), i); }
};

// The periodicity is consulted by NbrList alone: a wrapped neighbor has the key of the node it wraps to.
template <Integer DIM, sctl::Periodicity PER> struct ListsFunctor {
  static constexpr Integer MAX_CHILD = 1 << DIM;
  static constexpr Integer MAX_NBRS = sctl::pow<DIM, Integer>(3);
  NodeIndex<DIM> find;
  Long* par;
  Long* ch;   // MAX_CHILD per node
  Long* nbr;  // MAX_NBRS per node
  SCTL_GPU_HD void operator()(Long i) const {
    const Morton<DIM> X = find.tree[i];
    const Integer d = X.Depth();
    par[i] = d ? find(X.Ancestor((uint8_t)(d - 1))) : -1;
    if (d < MAX_DEPTH) {
      const auto c = X.Children();
      for (Integer j = 0; j < MAX_CHILD; j++) ch[i * MAX_CHILD + j] = find(c[j]);
    } else {
      for (Integer j = 0; j < MAX_CHILD; j++) ch[i * MAX_CHILD + j] = -1;
    }
    const auto nb = X.template NbrList<PER>((uint8_t)d);
    for (Integer k = 0; k < MAX_NBRS; k++) nbr[i * MAX_NBRS + k] = (nb[k].Depth() == Morton<DIM>::INVALID_DEPTH) ? Long(-1) : find(nb[k]);
  }
};

}  // namespace detail_nodeLists

// The partition from a coarse count tree, after Keller, Cavelan, Cabezon, Mayer and Ciorba,
// "Cornerstone: Octree Construction Algorithms for Scalable Particle Simulations", PASC 2023. Every
// rank holds the same coarse leaves with their global particle counts, refined until no leaf holds
// more than `bucket`, and cuts the leaf sequence into runs of near-equal count. Each cut is then
// moved onto a node of the final tree, so a rank refines its range from its own particles alone.
namespace detail_partition {

/** Global particle counts of `leaves` (sorted, tiling the domain): this rank's by search in its sorted
 *  `keys`, summed over the ranks unless every rank holds every particle. */
template <Integer DIM, template <class...> class DevVec>
void leafCounts(sctl::Vector<Long>& cnt, const sctl::Vector<Morton<DIM>>& leaves, const DevVec<MortonCode<DIM>>& keys, const Comm& comm, bool replicated) {
  const Long L = leaves.Dim();
  sctl::ScratchBuf<MortonCode<DIM>> start(L);
  for (Long i = 0; i < L; i++) start[i] = leaves[i].mid;
  DeviceScratch<MortonCode<DIM>, DevVec> start_d(L);
  DeviceScratch<Long, DevVec> pos_d(L);
  detail::hostToDevice(start.begin(), L, start_d.begin());
  thrust::lower_bound(detail::scratch_policy<DevVec, MortonCode<DIM>>(), keys.begin(), keys.end(), start_d.begin(), start_d.end(), pos_d.begin());
  sctl::ScratchBuf<Long> pos(L + 1), loc(L);
  detail::deviceToHost(pos_d.data(), L, pos.begin());
  pos[L] = (Long)keys.size();
  for (Long i = 0; i < L; i++) loc[i] = pos[i + 1] - pos[i];
  cnt.ReInit(L);
  if (replicated) std::copy(loc.begin(), loc.end(), cnt.begin());
  else comm.Allreduce(loc.begin(), cnt.begin(), L, sctl::CommOp::SUM);
}

/** Every rank's first node, `mins[1..np)`, the same on every rank; `keys` this rank's sorted codes, `M`
 *  the leaf size, `Nglob > M` particles in all. `mins[0]`, the root, is the caller's. Returns the number
 *  of particles in this rank's range, which the cuts, lying on leaf boundaries, give exactly. */
template <Integer DIM, template <class...> class DevVec>
Long partitionFromCounts(sctl::ScratchBuf<Morton<DIM>>& mins, const DevVec<MortonCode<DIM>>& keys, Long Nglob, Long M, const Comm& comm, bool replicated) {
  using NodeT = Morton<DIM>;
  constexpr Long LEAVES_PER_RANK = 100;  // a cut is at most one leaf from even: a hundredth of a share
  const Long np = comm.Size(), share = Nglob / np;
  // At least M, so the final tree refines every coarse leaf's parent; at most a share, so each rank
  // keeps the leaf holding its first particle of an even split.
  const Long bucket = std::min(share, std::max(M, share / LEAVES_PER_RANK));

  sctl::Vector<NodeT> leaves(1);
  leaves[0] = NodeT{};
  sctl::Vector<Long> cnt(1);
  cnt[0] = Nglob;
  for (;;) { // split each leaf over `bucket` down as many levels as its count asks, then count again
    sctl::Vector<NodeT> next;
    bool split = false;
    for (Long i = 0; i < leaves.Dim(); i++) {
      const NodeT& l = leaves[i];
      Integer d = l.Depth();
      for (Long c = cnt[i]; c > bucket && d < MAX_DEPTH; c = (c + (Long(1) << DIM) - 1) >> DIM) d++;
      if (d == l.Depth()) {
        next.PushBack(l);
        continue;
      }
      split = true;
      const NodeT end = l.Next();
      for (NodeT m = l.DFD((uint8_t)d); m.mid < end.mid; m = NodeT(m.Next().mid, (uint8_t)d)) next.PushBack(m);
    }
    if (!split) break;
    leaves.Swap(next);
    leafCounts<DIM, DevVec>(cnt, leaves, keys, comm, replicated);
  }

  const Long L = leaves.Dim();
  sctl::ScratchBuf<Long> before(L + 1);  // particles ahead of each leaf
  before[0] = 0;
  for (Long i = 0; i < L; i++) before[i + 1] = before[i] + cnt[i];
  const auto first = [&leaves](const MortonCode<DIM>& c) {  // the first leaf starting at or after c
    return std::lower_bound(leaves.begin(), leaves.end(), c, [](const NodeT& a, const MortonCode<DIM>& b) { return a.mid < b; }) - leaves.begin();
  };
  const auto count = [&before, &first](const NodeT& n) {  // particles in n, a union of leaves
    return before[first(n.Next().mid)] - before[first(n.mid)];
  };
  for (Long r = 1; r < np; r++) {
    const Long t = r * Nglob / np;  // rank r's first particle of an even split
    NodeT x = leaves[std::upper_bound(before.begin(), before.begin() + L + 1, t) - before.begin() - 1];  // the leaf holding it
    // The cut must not split a leaf of the final tree. Where the leaf's parent holds at most M, the
    // final tree does not refine it, so the cut goes to the coarsest ancestor holding at most M: a
    // leaf of the final tree.
    while (count(x.Ancestor(x.Depth() - 1)) <= M) x = x.Ancestor(x.Depth() - 1);
    // The rank's first node: the coarsest one starting at the cut.
    while (x.Depth() > 0 && !(x.Ancestor(x.Depth() - 1).mid < x.mid)) x = x.Ancestor(x.Depth() - 1);
    mins[r] = x;
    SCTL_ASSERT_MSG(mins[r - 1].mid < x.mid, "GPUTree::UpdateRefinement: more coincident particles than a rank's share; the partition cannot separate them");
  }
  const Long rank = comm.Rank();
  return (rank + 1 < np ? before[first(mins[rank + 1].mid)] : Nglob) - before[first(mins[rank].mid)];
}

}  // namespace detail_partition

// Distributed build: local radix sort, the partition from a coarse count tree (detail_partition),
// one Alltoallv to the owning ranks, re-sort. M is clamped to the per-rank share. Concatenated over
// ranks, the output matches the single-rank build.

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::buildTreeDist(DevVec<Morton<DIM>>& tree, DataView<const Real, DevVec> coord, Long M, const Comm& comm, bool balance21, sctl::Periodicity periodicity, Integer halo_size, Long* owned_range, Morton<DIM>* partition, DevVec<NodeAttr>* node_attr, NodeLists<DevVec>* node_lists, HaloLists* halo, RefineSort* sort, bool replicated) {

  using MortonT = MortonCode<DIM>;
  const auto pol = detail::scratch_policy<DevVec, MortonT>();
  const Long rank = comm.Rank();
  const Long np = comm.Size();

  const Long Nglob = [&coord, &comm, replicated]() {
    sctl::StaticArray<Long,2> N{(Long)coord.size()/DIM, 0};
    if (replicated) return N[0];
    comm.Allreduce<sctl::CommOp::SUM>(N+0, N+1, 1);
    return N[1];
  }();
  sctl::ScratchBuf<Morton<DIM>> mins(np);  // the partition: each rank's first node
  const auto fillOutputs = [&tree, &mins, &pol, periodicity, owned_range, partition, node_attr, node_lists](Long owned_begin, Long owned_end) {
    if (owned_range) {
      owned_range[0] = owned_begin;
      owned_range[1] = owned_end;
    }
    if (partition) std::copy(mins.begin(), mins.end(), partition);
    if (node_attr) {
      const Long Nt = (Long)tree.size();
      node_attr->resize(Nt);
      thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nt),
                        node_attr->begin(),
                        detail_nodeAttr::NodeAttrFunctor<DIM, NodeAttr>{thrust::raw_pointer_cast(tree.data()), Nt, owned_begin, owned_end});
    }
    if (node_lists) {
      constexpr Integer MAX_CHILD = 1 << DIM, MAX_NBRS = sctl::pow<DIM, Integer>(3);
      const Long Nt = (Long)tree.size();
      const Morton<DIM>* const tp = thrust::raw_pointer_cast(tree.data());
      node_lists->parent.resize(Nt);
      node_lists->child.resize(Nt * MAX_CHILD);
      node_lists->nbr.resize(Nt * MAX_NBRS);
      Long* const pp = thrust::raw_pointer_cast(node_lists->parent.data());
      Long* const cp = thrust::raw_pointer_cast(node_lists->child.data());
      Long* const nbp = thrust::raw_pointer_cast(node_lists->nbr.data());
      Long cap = 0;  // the key table, at most half full; none where a node's key does not fit a word
      if constexpr (MortonCode<DIM>::IntKeyIsExact) for (cap = 1; cap < 2 * Nt;) cap *= 2;
      DeviceScratch<unsigned long long, DevVec> keys(cap);
      DeviceScratch<Long, DevVec> vals(cap);
      unsigned long long* const kp = thrust::raw_pointer_cast(keys.data());
      Long* const vp = thrust::raw_pointer_cast(vals.data());
      if constexpr (MortonCode<DIM>::IntKeyIsExact) {
        thrust::fill(pol, keys.begin(), keys.end(), detail::EMPTY_KEY);
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nt, detail_nodeLists::MapInsertAll<DIM>{tp, kp, vp, std::uint64_t(cap - 1)});
      }
      const detail_nodeLists::NodeIndex<DIM> find{tp, Nt, kp, vp, std::uint64_t(cap - 1)};
      detail::dispatchPeriodicity<DIM>(periodicity, [&pol, &find, pp, cp, nbp, Nt](auto per_c) {
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nt, detail_nodeLists::ListsFunctor<DIM, decltype(per_c)::value>{find, pp, cp, nbp});
      });
    }
  };
  if (Nglob <= M) {  // all particles fit one leaf: root-only tree, held by rank 0
    tree.resize(rank == 0 ? 1 : 0);
    if (rank == 0) tree[0] = Morton<DIM>{};
    for (Long r = 0; r < np; r++) mins[r] = (r == 0 ? Morton<DIM>{} : Morton<DIM>{}.Next());
    if (halo) halo->clear(np);
    fillOutputs(0, (Long)tree.size());
    return;
  }

  // Double-buffered: `pt_mid` is replaced below by the exchange or by this rank's run. Swapping with
  // a second retained buffer recycles the storage instead of freeing it and taking a fresh block.
  DevVec<MortonT>& pt_mid = detail::PersistentBuffer<MortonT, DevVec, detail::Buf::PtMid>();
  DevVec<MortonT>& alt = detail::PersistentBuffer<MortonT, DevVec, detail::Buf::PtAlt>();
  const Long Nloc = (Long)coord.size() / DIM;
  const Real* const cp = thrust::raw_pointer_cast(coord.data());
  detail::resizeDiscard(pt_mid, Nloc);
  // The codes sorted with their source positions, kept for a particle group over the same
  // coordinates (PtTree::AddParticles).
  DevVec<Long>& pre = sort ? sort->pre : detail::PersistentBuffer<Long, DevVec, detail::Buf::PtPerm>();
  { // Encode coords -> Morton, then local sort (device radix / host omp_par).
    if constexpr (detail::is_device_vector_v<DevVec<Real>>) {
      thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nloc), pt_mid.begin(), detail::MakeMortonFunctor<Real, DIM>{cp});
    } else {
      MortonT* mp = thrust::raw_pointer_cast(pt_mid.data());
      #pragma omp parallel for schedule(static)
      for (Long i = 0; i < Nloc; ++i) mp[i] = MortonT(cp + i * DIM);
    }
    detail::resizeDiscard(pre, Nloc);
    thrust::sequence(pol, pre.begin(), pre.end(), Long(0));
    detail::local_sort_by_key(pol, pt_mid, pre, Nloc);
    if (sort) {
      sort->post.resize(0);
      sort->scnt.ReInit(0);
      sort->rcnt.ReInit(0);
    }
  }

  mins[0] = Morton<DIM>{};
  if (np > 1) { // the partition, the same on every rank, then each particle to the rank owning it
    M = std::min<Long>(M, Nglob / np);
    SCTL_ASSERT_MSG(M >= 1, "GPUTree::UpdateRefinement: fewer particles than ranks; every rank needs at least one");
    const Long Nrecv = detail_partition::partitionFromCounts<DIM, DevVec>(mins, pt_mid, Nglob, M, comm, replicated);
    if (replicated) { // every rank sorted every particle: keep this rank's run
      SCTL_ASSERT_MSG(!sort, "GPUTree::buildTreeDist: a replicated build moves no particles to report");
      const Long b = thrust::lower_bound(pol, pt_mid.begin(), pt_mid.end(), mins[rank].mid) - pt_mid.begin();
      const Long e = (rank + 1 < np) ? thrust::lower_bound(pol, pt_mid.begin(), pt_mid.end(), mins[rank + 1].mid) - pt_mid.begin() : (Long)pt_mid.size();
      detail::resizeDiscard(alt, e - b);
      thrust::copy(pol, pt_mid.begin() + b, pt_mid.begin() + e, alt.begin());
      pt_mid.swap(alt);
    } else {
      sctl::ScratchBuf<MortonT> spl_h(np - 1);
      for (Long r = 1; r < np; r++) spl_h[r - 1] = mins[r].mid;
      DeviceScratch<MortonT, DevVec> spl_d(np - 1);
      detail::hostToDevice(spl_h.begin(), np - 1, spl_d.begin());
      sctl::ScratchBuf<Long> scnt(np), rcnt(np);
      detail::sendCounts(scnt.begin(), pt_mid, Nloc, spl_d, np);
      // The coordinates cross the network, not the codes: the codes are recomputed on arrival, and the
      // particle group takes its coordinates from `sort`, so each particle crosses once.
      DeviceScratch<Real, DevVec> xs(Nloc * DIM), xr(Nrecv * DIM);
      Real* const xrp = thrust::raw_pointer_cast(xr.data());
      detail::localMove<DevVec>(pol, cp, thrust::raw_pointer_cast(xs.data()), pre, Nloc, Long(DIM));
      detail::exchangeKnownTotal<DevVec>(pol, thrust::raw_pointer_cast(xs.data()), scnt, xrp, Nrecv, rcnt, DIM * (Long)sizeof(Real), comm);
      detail::resizeDiscard(alt, Nrecv);
      thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nrecv), alt.begin(), detail::MakeMortonFunctor<Real, DIM>{xrp});
      // np sorted runs -> one sorted block, recording where each code arrived for the particle group
      DevVec<Long>& post = sort ? sort->post : detail::PersistentBuffer<Long, DevVec, detail::Buf::PtPost>();
      detail::resizeDiscard(post, Nrecv);
      thrust::sequence(pol, post.begin(), post.end(), Long(0));
      detail::local_sort_by_key(pol, alt, post, Nrecv);
      pt_mid.swap(alt);
      if (sort) {
        sort->scnt.ReInit(np);
        sort->rcnt.ReInit(np);
        std::copy(scnt.begin(), scnt.end(), sort->scnt.begin());
        std::copy(rcnt.begin(), rcnt.end(), sort->rcnt.begin());
        detail::resizeDiscard(sort->coord, Nrecv * DIM * (Long)sizeof(Real));
        detail::localMove<DevVec>(pol, xrp, (Real*)thrust::raw_pointer_cast(sort->coord.data()), post, Nrecv, Long(DIM));
      }
    }
  } else if (sort) {  // one rank: the local sort alone puts the coordinates in node order
    detail::resizeDiscard(sort->coord, Nloc * DIM * (Long)sizeof(Real));
    detail::localMove<DevVec>(pol, cp, (Real*)thrust::raw_pointer_cast(sort->coord.data()), pre, Nloc, Long(DIM));
  }

  { // the linear tree of this rank's range, from its own particles: the range starts and ends on nodes
    const Morton<DIM> end_bnd = (rank + 1 < np) ? mins[rank + 1] : Morton<DIM>{}.Next();
    const Long n = (Long)pt_mid.size();
    if constexpr (detail::is_device_vector_v<DevVec<Real>>) {
      // anchor build wins for small slices, chunked for large; the choice depends only on local size.
      constexpr Long kChunkedThreshold = 128 * 1024;
      if (n * M < kChunkedThreshold) detail_build::buildTreeGpu<DIM>(tree, pt_mid, M, n, 0, mins[rank], end_bnd);
      else detail_build::buildTreeGpuChunked<DIM>(tree, pt_mid, M, n, 0, mins[rank], end_bnd);
    } else {
      detail_build::buildTreeCpuChunked<DIM>(tree, pt_mid, M, n, 0, mins[rank], end_bnd);
    }
  }
  if (sort) sort->keys.swap(pt_mid);

  if (balance21) detail_balance21_closure::balanceTreeDist<DIM>(tree, mins, comm, periodicity);

  Long owned_begin = 0, owned_end = Long(tree.size());
  detail_addGhostNodes::addGhostNodes<DIM>(tree, mins, comm, halo_size, periodicity, owned_begin, owned_end, halo);

  fillOutputs(owned_begin, owned_end);
}

// Stateful interface: the tree, the partition and any named per-node data live in the object, so a
// rebuild can carry the data across. `buildTreeDist` above does the building; everything here is
// bookkeeping around it, mirroring sctl::Tree.

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::GetOwnedRange(Long& begin, Long& end) const {
  begin = owned_begin_;
  end = owned_end_;
}

template <class Real, Integer DIM, template <class...> class DevVec>
GPUTree<Real, DIM, DevVec>::GPUTree(const Comm& comm, bool seed) : comm_(comm) {
  if (!seed) return;
  // The coarsest uniform tree with at least one leaf per rank, as sctl::Tree builds it: one point
  // per cell of an n0^DIM grid, dealt out evenly, refined to one point per leaf. Every rank then
  // owns a non-empty range before any particle is added -- where a root-only tree would leave all
  // but the first owning nothing, so the first AddParticles would land the whole global particle
  // set on rank 0. An unrefined tree is still a valid one, so data can be attached immediately.
  // Every rank builds from the whole grid, so the build exchanges nothing.
  const Long np = comm_.Size();
  Long n0 = 1;
  while (sctl::pow<DIM, Long>(n0) < np) n0++;
  const Long N = sctl::pow<DIM, Long>(n0);
  sctl::ScratchBuf<Real> h(N * DIM);
  for (Long i = 0; i < N; i++) {
    Long idx = i;
    for (Integer k = 0; k < DIM; k++) {
      h[i * DIM + k] = (Real)(idx % n0) / (Real)n0;
      idx /= n0;
    }
  }
  DevVec<Real> coord(h.size());
  thrust::copy(h.begin(), h.end(), coord.begin());
  mins_.ReInit(np);
  Long owned[2] = {0, 0};
  buildTreeDist(node_mid_, coord, 1, comm_, false, sctl::Periodicity::NONE, -1, owned, &mins_[0], &node_attr_, &node_lists_, &halo_, nullptr, true);
  owned_begin_ = owned[0];
  owned_end_ = owned[1];
}

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::UpdateRefinement(DataView<const Real, DevVec> coord, Long M, bool balance21, sctl::Periodicity periodicity, Integer halo_size) {
  const Long np = comm_.Size(), rank = comm_.Rank();
  const auto pol = detail::scratch_policy<DevVec, Morton<DIM>>();

  // This rank's owned nodes before the rebuild, kept on the device for the search below; at
  // np > 1 they round-trip through the host once, for PartitionS.
  DevVec<Morton<DIM>>& old_mid = detail::PersistentBuffer<Morton<DIM>, DevVec, detail::Buf::OldMid>();
  const auto base_moved = [this](const std::string& name) { return !data_moved_by_derived_.count(name); };
  // Whether any data set is moved here, and the ranks agreeing on which ones: that answer decides
  // which collectives below this rank enters, so a rank holding different names has to be reported
  // rather than left to stop in one the others are not in. Shared with sctl::Tree, which decides
  // the same way.
  const bool any_base = sctl::tree_detail::assert_same_data_names(comm_, node_data_, data_moved_by_derived_, "GPUTree::UpdateRefinement");
  const bool remap = any_base && mins_.Dim();
  detail::resizeDiscard(old_mid, remap ? owned_end_ - owned_begin_ : 0);
  if (remap) thrust::copy(pol, node_mid_.begin() + owned_begin_, node_mid_.begin() + owned_end_, old_mid.begin());
  const Long old_begin = owned_begin_, old_end = owned_end_;

  { // rebuild
    mins_.ReInit(np);
    Long owned[2] = {0, 0};
    refine_.pre.clear();
    buildTreeDist(node_mid_, coord, M, comm_, balance21, periodicity, halo_size, owned,
                  &mins_[0], &node_attr_, &node_lists_, &halo_, &refine_);  // np >= 1
    owned_begin_ = owned[0];
    owned_end_ = owned[1];
    ancestor_plan_.stale = true;
    // a root-only tree sorts nothing
    refine_coord_ = ((Long)refine_.pre.size() * DIM == coord.size() && coord.size()) ? coord.data() : nullptr;
    refine_coord_n_ = coord.size();
  }
  if (!any_base) return;

  sctl::ScratchBuf<Long> range((Long)node_mid_.size() + 1);
  Long No = 0;
  { // move the old owned nodes to whoever owns their range now, then find the old nodes each new node absorbs
    if (np > 1) {  // PartitionS is a host operation, so the nodes round-trip for it alone
      sctl::Vector<Morton<DIM>> h((Long)old_mid.size());
      detail::deviceToHost(old_mid.data(), h.Dim(), h.begin());
      comm_.PartitionS(h, mins_[rank]);
      old_mid.resize(h.Dim());
      detail::hostToDevice(h.begin(), h.end() - h.begin(), old_mid.begin());
    }
    No = (Long)old_mid.size();
    { // per new node, [range[i], range[i+1]) into old_mid: searched where the nodes live, so only range crosses the bus
      const Long Nn = (Long)node_mid_.size();
      range[Nn] = No;
      if constexpr (detail::is_device_vector_v<DevVec<Morton<DIM>>>) {
        DeviceScratch<Long, DevVec> r(Nn);
        thrust::lower_bound(pol, old_mid.begin(), old_mid.begin() + No, node_mid_.begin(), node_mid_.begin() + Nn, r.begin());
        detail::deviceToHost(r.data(), Nn, range.begin());
      } else {  // thrust's host backend is serial unless built for OMP, so parallelize it here
        const Morton<DIM>* o = thrust::raw_pointer_cast(old_mid.data());
        const Morton<DIM>* n = thrust::raw_pointer_cast(node_mid_.data());
        #pragma omp parallel for schedule(static)
        for (Long i = 0; i < Nn; i++) range[i] = std::lower_bound(o, o + No, n[i]) - o;
      }
    }
  }

  for (auto& kv : node_data_) {
    const std::string& name = kv.first;
    if (!base_moved(name)) continue;
    DevVec<char>& data = kv.second;
    NodeCounts& c = node_cnt_[name];
    const sctl::Vector<Long>& cnt = hostCounts_(c);  // the counts move by PartitionN, on the host

    const Long dof = node_width_.at(name);  // bytes per item
    sctl::Vector<Long> cnt_new((Long)node_mid_.size());
    Long Ndata = 0;  // items after the aggregation
    { // counts follow the nodes, then aggregate onto the new nodes
      sctl::Vector<Long> cnt_tmp(old_end - old_begin, (sctl::Iterator<Long>)cnt.begin() + old_begin);  // a copy: PartitionN moves it
      if (np > 1) comm_.PartitionN(cnt_tmp, No);
      #pragma omp parallel for schedule(static) reduction(+ : Ndata)
      for (Long i = 0; i < (Long)node_mid_.size(); i++) {
        Long sum = 0;
        for (Long j = range[i]; j < range[i + 1]; j++) sum += cnt_tmp[j];
        cnt_new[i] = sum;
        Ndata += sum;
      }
    }
    { // the payload follows the same movement, on the device
      DevVec<char>& own = detail::PersistentBuffer<char, DevVec, detail::Buf::MigData>();
      detail::resizeDiscard(own, c.owned * dof);
      thrust::copy(pol, data.begin() + c.before * dof, data.begin() + (c.before + c.owned) * dof, own.begin());
      detail::partitionN(pol, own, Long(0), (Long)own.size(), Ndata * dof, comm_, detail::PersistentBuffer<char, DevVec, detail::Buf::DataRecv>());
      data.swap(own);
    }
    c = uploadCounts_(cnt_new);
  }
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::AddData(const std::string& name, const DevVec<ValueType>& data, const sctl::Vector<Long>& cnt) {
  const Long dof = detail::globalDof((Long)data.size(), sctl::omp_par::reduce(cnt.begin(), cnt.Dim()), comm_);
  addData_(name, dof * (Long)sizeof(ValueType), uploadCounts_(cnt));
  DevVec<char>& dst = NodeData_(name);
  using It = detail::ScratchIterator<char, DevVec>;
  const It src(const_cast<char*>((const char*)thrust::raw_pointer_cast(data.data())));
  thrust::copy(src, src + (Long)dst.size(), dst.begin());
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::AddData(const std::string& name, Long dof, const sctl::Vector<Long>& cnt) {
  sctl::tree_detail::assert_same_dof(comm_, dof, "GPUTree::AddData");
  addData_(name, dof * (Long)sizeof(ValueType), uploadCounts_(cnt));
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::AddData(const std::string& name, Long dof, View<const Long> cnt) {
  sctl::tree_detail::assert_same_dof(comm_, dof, "GPUTree::AddData");
  SCTL_ASSERT_MSG(cnt.size() == (Long)node_mid_.size(), "GPUTree::AddData: one count per tree node.");
  NodeCounts c;
  c.dev.resize(cnt.size());
  using It = detail::ScratchIterator<Long, DevVec>;
  const It src(const_cast<Long*>(cnt.data()));
  thrust::copy(detail::scratch_policy<DevVec, Long>(), src, src + cnt.size(), c.dev.begin());
  sumCounts_(c);
  addData_(name, dof * (Long)sizeof(ValueType), std::move(c));
}

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::addData_(const std::string& name, Long width, NodeCounts&& cnt) {
  node_data_[name].resize(cnt.total * width);
  node_cnt_[name] = std::move(cnt);
  node_width_[name] = width;
}

template <class Real, Integer DIM, template <class...> class DevVec>
typename GPUTree<Real, DIM, DevVec>::NodeCounts GPUTree<Real, DIM, DevVec>::uploadCounts_(const sctl::Vector<Long>& cnt) const {
  SCTL_ASSERT_MSG(cnt.Dim() == (Long)node_mid_.size(), "GPUTree::AddData: one count per tree node.");
  NodeCounts c;
  c.dev.resize(cnt.Dim());
  detail::hostToDevice(cnt.begin(), cnt.Dim(), c.dev.data());
  c.before = sctl::omp_par::reduce(cnt.begin(), owned_begin_);
  c.owned = sctl::omp_par::reduce(cnt.begin() + owned_begin_, owned_end_ - owned_begin_);
  c.total = sctl::omp_par::reduce(cnt.begin(), cnt.Dim());
  c.host = cnt;
  c.host_stale = false;
  return c;
}

namespace detail {
/** A count array summed ahead of the owned nodes, over them, and over all of them. */
struct CountSums {
  Long before, owned, total;
};
struct CountSumsPlus {
  SCTL_GPU_HD CountSums operator()(const CountSums& a, const CountSums& b) const { return {a.before + b.before, a.owned + b.owned, a.total + b.total}; }
};
struct CountSplit {
  const Long* cnt;
  Long ob, oe;
  SCTL_GPU_HD CountSums operator()(Long i) const { return {i < ob ? cnt[i] : 0, (ob <= i && i < oe) ? cnt[i] : 0, cnt[i]}; }
};
}  // namespace detail

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::sumCounts_(NodeCounts& c) const {
  const Long n = (Long)c.dev.size();
  const Long* const p = thrust::raw_pointer_cast(c.dev.data());
  if constexpr (detail::is_device_vector_v<DevVec<Long>>) {
    const detail::CountSums s = thrust::transform_reduce(detail::scratch_policy<DevVec, Long>(), thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(n),
                                                         detail::CountSplit{p, owned_begin_, owned_end_}, detail::CountSums{0, 0, 0}, detail::CountSumsPlus{});
    c.before = s.before;
    c.owned = s.owned;
    c.total = s.total;
  } else {  // sctl's own reductions on the host, as scanOffsets uses sctl's scan
    c.before = sctl::omp_par::reduce(p, owned_begin_);
    c.owned = sctl::omp_par::reduce(p + owned_begin_, owned_end_ - owned_begin_);
    c.total = sctl::omp_par::reduce(p, n);
  }
  c.host_stale = true;
}

template <class Real, Integer DIM, template <class...> class DevVec>
const sctl::Vector<Long>& GPUTree<Real, DIM, DevVec>::hostCounts_(const NodeCounts& c) const {
  if (c.host_stale) {
    c.host.ReInit((Long)c.dev.size());
    detail::deviceToHost(c.dev.data(), (Long)c.dev.size(), c.host.begin());
    c.host_stale = false;
  }
  return c.host;
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::GetData(View<ValueType>& data, sctl::Vector<Long>& cnt, const std::string& name) {
  data = dataView<ValueType>(name);
  const sctl::Vector<Long>& h = hostCounts_(NodeCnt_(name));
  cnt.ReInit(h.Dim(), (sctl::Iterator<Long>)h.begin(), false);
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::GetData(View<const ValueType>& data, sctl::Vector<Long>& cnt, const std::string& name) const {
  data = dataView<const ValueType>(name);
  const sctl::Vector<Long>& h = hostCounts_(NodeCnt_(name));
  cnt.ReInit(h.Dim(), (sctl::Iterator<Long>)h.begin(), false);
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::GetData(View<ValueType>& data, View<const Long>& cnt, const std::string& name) {
  data = dataView<ValueType>(name);
  const NodeCounts& c = NodeCnt_(name);
  cnt = View<const Long>{thrust::raw_pointer_cast(c.dev.data()), (Long)c.dev.size()};
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::GetData(View<const ValueType>& data, View<const Long>& cnt, const std::string& name) const {
  data = dataView<const ValueType>(name);
  const NodeCounts& c = NodeCnt_(name);
  cnt = View<const Long>{thrust::raw_pointer_cast(c.dev.data()), (Long)c.dev.size()};
}

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::GetItemCounts(const std::string& name, Long& before_owned, Long& owned, Long& total) const {
  const NodeCounts& c = NodeCnt_(name);
  before_owned = c.before;
  owned = c.owned;
  total = c.total;
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class VT>
typename GPUTree<Real, DIM, DevVec>::template View<VT> GPUTree<Real, DIM, DevVec>::dataView(const std::string& name) const {
  const auto d = node_data_.find(name);
  SCTL_ASSERT_MSG(d != node_data_.end(), "GPUTree::GetData: unknown name.");
  SCTL_ASSERT(d->second.size() % sizeof(VT) == 0);
  return View<VT>{(VT*)thrust::raw_pointer_cast(d->second.data()), (Long)d->second.size() / (Long)sizeof(VT)};
}


namespace detail_bcast {

/** One whole block per call: `dst[dstoff[i]*w + j] = src[srcoff[i]*w + j]` for `j < len[i]*w`. */
template <class T> struct BlockCopyFunctor {
  const T* src;
  T* dst;
  const Long* srcoff;
  const Long* dstoff;
  const Long* len;
  Long w;
  SCTL_GPU_HD void operator()(Long i) const {
    const T* const s = src + srcoff[i] * w;
    T* const d = dst + dstoff[i] * w;
    for (Long j = 0; j < len[i] * w; j++) d[j] = s[j];
  }
};

/** The address of block `i`, `base + off[i] * w`. */
template <class P> struct BlockPtr {
  P* base;
  const Long* off;
  Long w;
  SCTL_GPU_HD P* operator()(Long i) const { return base + off[i] * w; }
};

/** The size of block `i` in bytes. */
struct BlockBytes {
  const Long* len;
  Long item_bytes;
  SCTL_GPU_HD Long operator()(Long i) const { return len[i] * item_bytes; }
};

/**
 * Copy `nb` variable-length blocks: `dst[dstoff[i]*w + j] = src[srcoff[i]*w + j]` for `j < len[i]*w`.
 * `nitems` is the sum of the block lengths. Destination elements no block covers are left alone.
 *
 * The bounds are in backend memory. Naming each element's source and destination outright would
 * instead cost an eight-byte pair for every element moved, which is many times the traffic of the
 * copy it is arranging. CUB and hipCUB spread the blocks' bytes over the device with a batched memcpy.
 */
template <template <class...> class DevVec, class Policy, class T>
void blockCopy(const Policy& pol, T* dst, const T* src, const Long* srcoff, const Long* dstoff, const Long* len, Long nb, Long w, Long nitems) {
  if (nb <= 0 || nitems == 0) return;
  if constexpr (!detail::is_device_vector_v<DevVec<char>>) {
    sctl::omp_par::parallel_for(nb, [&](const Long i) { std::memcpy(dst + dstoff[i] * w, src + srcoff[i] * w, len[i] * w * sizeof(T)); }, false, nb > 256);
    return;
  }
#if defined(__HIPCC__) || defined(__CUDACC__)
  const thrust::counting_iterator<Long> blocks(0);
  const auto from = thrust::make_transform_iterator(blocks, BlockPtr<const T>{src, srcoff, w});
  const auto to = thrust::make_transform_iterator(blocks, BlockPtr<T>{dst, dstoff, w});
  const Long item_bytes = w * (Long)sizeof(T);
  const auto bytes = thrust::make_transform_iterator(blocks, BlockBytes{len, item_bytes});
#if defined(__HIPCC__)
  using DeviceMemcpy = hipcub::DeviceMemcpy;
  constexpr auto success = hipSuccess;
  // rocPRIM uses 32-bit counts and per-block byte sizes. Only large batches need a device reduction.
  constexpr Long limit = std::numeric_limits<std::uint32_t>::max();
  const bool fits = nb <= limit && (nitems * item_bytes <= limit ||
                                    thrust::reduce(pol, bytes, bytes + nb, Long(0), thrust::maximum<Long>()) <= limit);
#else
  using DeviceMemcpy = cub::DeviceMemcpy;
  constexpr auto success = cudaSuccess;
  constexpr bool fits = true;
#endif
  if (fits) {
    std::size_t tmp_bytes = 0;
    SCTL_ASSERT(DeviceMemcpy::Batched(nullptr, tmp_bytes, from, to, bytes, nb) == success);
    DeviceScratch<char, DevVec> tmp(std::max<std::size_t>(tmp_bytes, 1));  // a null buffer would mean a size query
    SCTL_ASSERT(DeviceMemcpy::Batched(thrust::raw_pointer_cast(tmp.data()), tmp_bytes, from, to, bytes, nb) == success);
    return;
  }
#endif
  // A byte at a time would leave most of the memory path idle, so regroup the copy into words
  // where the widths and both bases allow it. Callers pass byte buffers, hence `sizeof(T) == 1`.
  using Word = std::uint64_t;
  if constexpr (sizeof(T) == 1) {
    const bool aligned = !(w % (Long)sizeof(Word)) && !((std::uintptr_t)dst % sizeof(Word)) && !((std::uintptr_t)src % sizeof(Word));
    if (aligned) {
      thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), nb, BlockCopyFunctor<Word>{
          (const Word*)src, (Word*)dst, srcoff, dstoff, len, w / (Long)sizeof(Word)});
      return;
    }
  }
  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), nb, BlockCopyFunctor<T>{src, dst, srcoff, dstoff, len, w});
}

/**
 * The received blocks are sorted by node (`key`), with `perm` giving each block's original position.
 * Only the first block of a run handles that node. Its threads own disjoint coefficients and each
 * visits the contributing blocks in order, skipping empty ones.
 */
template <class T> struct RunAddFunctor {
  const Long* key;
  const Long* perm;
  const Long* rdcnt;  // items per received block
  const Long* rddsp;  // offset of each received block, in items
  const Long* cnt;    // items per node
  const Long* dsp;    // offset of each node's block, in items
  const T* src;
  T* dst;
  Long n;
  Long w;
  int log_stride;
  SCTL_GPU_HD void operator()(Long i) const {
    const Long k = i >> log_stride;
    const Long node = key[k];
    if ((k && key[k - 1] == node) || node < 0) return;
    const Long stride = Long(1) << log_stride;
    const Long first = i & (stride - 1);
    const Long len = cnt[node] * w;
    if (first >= len) return;
    T* const d = dst + dsp[node] * w;
    for (Long q = k; q < n && key[q] == node; q++) {
      if (!rdcnt[perm[q]]) continue;
      const T* const s = src + rddsp[perm[q]] * w;
      for (Long j = first; j < len; j += stride) d[j] += s[j];
    }
  }
};

/** Each node sent: its items and where they lie in the data, or none for a node not held. */
struct SendBlockFunctor {
  const Long* sidx;
  const Long* cnt;
  const Long* dsp;
  Long* sdcnt;
  Long* soff;
  SCTL_GPU_HD void operator()(Long i) const {
    const Long k = sidx[i];
    sdcnt[i] = (k >= 0 ? cnt[k] : 0);
    soff[i] = (k >= 0 ? dsp[k] : 0);
  }
};

/** A scan over a node list, at the list's rank boundaries: `out[p] = off[bnd[p]]`. */
struct AtBoundaries {
  const Long* off;
  const Long* bnd;
  Long* out;
  SCTL_GPU_HD void operator()(Long p) const { out[p] = off[bnd[p]]; }
};

/** `dst[i] = dsp[ridx[i]]`: where each received block goes, in items. */
struct GatherOffsets {
  const Long* ridx;
  const Long* dsp;
  Long* dst;
  SCTL_GPU_HD void operator()(Long i) const { dst[i] = dsp[ridx[i]]; }
};

/** `*differs = 1` if a received block's count is not the count its node holds. */
struct CountDiffers {
  const Long* rdcnt;
  const Long* ridx;
  const Long* cnt;
  Long* differs;
  SCTL_GPU_HD void operator()(Long i) const { if (rdcnt[i] != cnt[ridx[i]]) *differs = 1; }
};

/** `*bad = 1` if a non-empty received block is for a node this rank does not hold, or of another count. */
struct ReduceMismatch {
  const Long* rdcnt;
  const Long* ridx;
  const Long* cnt;
  Long* bad;
  SCTL_GPU_HD void operator()(Long i) const { if (rdcnt[i] && (ridx[i] < 0 || cnt[ridx[i]] != rdcnt[i])) *bad = 1; }
};

/** Counts of the nodes outside this rank's own `[ob, oe)` set to zero. */
struct KeepOwned {
  Long* cnt;
  Long ob, oe;
  SCTL_GPU_HD void operator()(Long i) const { if (i < ob || oe <= i) cnt[i] = 0; }
};

/** `cnt[ridx[i]] = rdcnt[i]`. A ghost has one owner, so no two blocks write one node. */
struct ScatterCounts {
  const Long* rdcnt;
  const Long* ridx;
  Long* cnt;
  SCTL_GPU_HD void operator()(Long i) const { cnt[ridx[i]] = rdcnt[i]; }
};

/**
 * The plan for sending rank p the nodes `smid[sndsp[p], sndsp[p+1])`, with each node found in `nodes` on
 * both sides. It depends only on the tree, so it serves every exchange until the next rebuild.
 */
template <Integer DIM, template <class...> class DevVec, class Plan>
void planBlocks(const Comm& comm, sctl::ConstIterator<Morton<DIM>> smid, Long Ns, sctl::ConstIterator<Long> sncnt,
                const DevVec<Morton<DIM>>& nodes, Plan& plan) {
  const Long np = comm.Size();
  plan.scnt.ReInit(np);
  plan.rcnt.ReInit(np);
  for (Long p = 0; p < np; p++) plan.scnt[p] = sncnt[p];
  detail::transposeCountsSparse(plan.scnt, plan.rcnt, detail::TAG_PLAN_COUNTS, comm);
  sctl::ScratchBuf<Long> sndsp(np + 1), rndsp(np + 1);
  detail::scanv(sndsp.begin(), plan.scnt.begin(), np);
  const Long Nr = detail::scanv(rndsp.begin(), plan.rcnt.begin(), np);
  sctl::ScratchBuf<Morton<DIM>> rmid(Nr);
  comm.Alltoallv(smid, plan.scnt.begin(), sndsp.begin(), rmid.begin(), plan.rcnt.begin(), rndsp.begin());
  { // searched where the node list lives, where the indices stay
    sctl::ScratchBuf<Morton<DIM>> key(Ns + Nr);
    std::copy(smid, smid + Ns, key.begin());
    std::copy(rmid.begin(), rmid.begin() + Nr, key.begin() + Ns);
    DeviceScratch<Morton<DIM>, DevVec> key_d(Ns + Nr);
    detail::hostToDevice(key.begin(), Ns + Nr, key_d.begin());
    const auto pol = detail::scratch_policy<DevVec, Morton<DIM>>();
    const detail::FindFunctor<Morton<DIM>> find{thrust::raw_pointer_cast(nodes.data()), (Long)nodes.size()};
    detail::resizeDiscard(plan.sidx, Ns);
    detail::resizeDiscard(plan.ridx, Nr);
    thrust::transform(pol, key_d.begin(), key_d.begin() + Ns, plan.sidx.begin(), find);
    thrust::transform(pol, key_d.begin() + Ns, key_d.end(), plan.ridx.begin(), find);
  }
  plan.stale = false;
}

/**
 * Send each rank its nodes of `plan` with their `cnt` items of `w` bytes out of `data` (`dsp` the scan of
 * `cnt`, all in backend memory), and receive the same. Everything per node stays in backend memory; the
 * host reads back the items each rank sends and receives, which MPI needs, in two transfers, the first
 * after the sends are counted and the second after the receives are. `check(Nr, rdcnt, out)` may queue work
 * writing one value to the zeroed word `out`, which comes back with the second transfer. `consume` then
 * gets the received blocks: their item counts and offsets in the packed bytes, the bytes, the items
 * received from each rank, scanned (np+1), and the checked value.
 */
template <template <class...> class DevVec, class Policy, class Plan, class Check, class Consume>
void exchangeBlocks(const Policy& pol, const Comm& comm, const Plan& plan, const Long* cnt, const Long* dsp,
                    const DevVec<char>& data, Long w, Check&& check, Consume&& consume) {
  const Long np = comm.Size(), Ns = (Long)plan.sidx.size(), Nr = (Long)plan.ridx.size();
  sctl::ScratchBuf<Long> bnd(2 * (np + 1));  // the rank boundaries in the send list, then the receive list
  detail::scanv(bnd.begin(), plan.scnt.begin(), np);
  detail::scanv(bnd.begin() + np + 1, plan.rcnt.begin(), np);
  DeviceScratch<Long, DevVec> bnd_d(2 * (np + 1)), sdcnt(Ns), soff(Ns), sddsp(Ns + 1), rdcnt(Nr), rddsp(Nr + 1);
  DeviceScratch<Long, DevVec> back_d(2 * (np + 1) + 1);  // items sent per rank, scanned; the same received; the check
  detail::hostToDevice(bnd.begin(), 2 * (np + 1), bnd_d.begin());
  const Long* const sb = thrust::raw_pointer_cast(bnd_d.data());
  Long* const back = thrust::raw_pointer_cast(back_d.data());
  sctl::ScratchBuf<Long> tot(2 * (np + 1) + 1);  // `back` on the host

  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Ns, SendBlockFunctor{thrust::raw_pointer_cast(plan.sidx.data()), cnt, dsp,
                                                                                    thrust::raw_pointer_cast(sdcnt.data()), thrust::raw_pointer_cast(soff.data())});
  detail::scanOffsets<DevVec>(pol, thrust::raw_pointer_cast(sdcnt.data()), thrust::raw_pointer_cast(sddsp.data()), Ns);
  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), np + 1, AtBoundaries{thrust::raw_pointer_cast(sddsp.data()), sb, back});
  detail::deviceToHost(back_d.data(), np + 1, tot.begin());
  DeviceScratch<char, DevVec> sbuf(tot[np] * w);
  blockCopy<DevVec>(pol, thrust::raw_pointer_cast(sbuf.data()), thrust::raw_pointer_cast(data.data()), thrust::raw_pointer_cast(soff.data()),
                    thrust::raw_pointer_cast(sddsp.data()), thrust::raw_pointer_cast(sdcnt.data()), Ns, w, tot[np]);
  detail::exchange<DevVec>(pol, (const Long*)thrust::raw_pointer_cast(sdcnt.data()), thrust::raw_pointer_cast(rdcnt.data()), plan.scnt, plan.rcnt, Long(1), comm);

  detail::scanOffsets<DevVec>(pol, thrust::raw_pointer_cast(rdcnt.data()), thrust::raw_pointer_cast(rddsp.data()), Nr);
  thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), np + 1, AtBoundaries{thrust::raw_pointer_cast(rddsp.data()), sb + np + 1, back + np + 1});
  thrust::fill_n(pol, back_d.begin() + 2 * (np + 1), 1, Long(0));
  check(Nr, (const Long*)thrust::raw_pointer_cast(rdcnt.data()), back + 2 * (np + 1));
  detail::deviceToHost(back_d.data() + np + 1, np + 2, tot.begin() + np + 1);
  DeviceScratch<char, DevVec> rbuf(tot[2 * np + 1] * w);
  sctl::ScratchBuf<Long> sbc(np), rbc(np);  // bytes per rank
  for (Long p = 0; p < np; p++) {
    sbc[p] = (tot[p + 1] - tot[p]) * w;
    rbc[p] = (tot[np + 2 + p] - tot[np + 1 + p]) * w;
  }
  detail::alltoallv<DevVec>(pol, thrust::raw_pointer_cast(sbuf.data()), thrust::raw_pointer_cast(rbuf.data()), sbc, rbc, Long(1), comm);
  consume(Nr, (const Long*)thrust::raw_pointer_cast(rdcnt.data()), (const Long*)thrust::raw_pointer_cast(rddsp.data()),
          (const char*)thrust::raw_pointer_cast(rbuf.data()), (sctl::ConstIterator<Long>)tot.begin() + np + 1, tot[2 * (np + 1)]);
}

}  // namespace detail_bcast

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::Broadcast(const std::string& name) {
  const Long np = comm_.Size(), rank = comm_.Rank();
  if (np == 1) return;
#ifdef SCTL_HAVE_MPI
  const detail::StageTimer<DevVec> prof{comm_};
  prof.tic("GPUTree::Broadcast", 6);
  const auto pol = detail::scratch_policy<DevVec, char>();
  DevVec<char>& data = NodeData_(name);
  NodeCounts& c = NodeCnt_(name);
  const Long Nn = (Long)node_mid_.size();
  SCTL_ASSERT((Long)c.dev.size() == Nn);
  Long* const cp = thrust::raw_pointer_cast(c.dev.data());
  const Long* const rp = thrust::raw_pointer_cast(halo_.ridx.data());
  DeviceScratch<Long, DevVec> dsp(Nn + 1);
  detail::scanOffsets<DevVec>(pol, cp, thrust::raw_pointer_cast(dsp.data()), Nn);
  const Long w = node_width_.at(name);  // bytes per item; Broadcast only copies

  const Long ob = owned_begin_, oe = owned_end_;
  detail_bcast::exchangeBlocks<DevVec>(pol, comm_, halo_, cp, thrust::raw_pointer_cast(dsp.data()), data, w,
      [&pol, cp, rp](Long Nr, const Long* rdcnt, Long* differs) {
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr, detail_bcast::CountDiffers{rdcnt, rp, cp, differs});
      },
      [&pol, &data, &c, &dsp, cp, rp, Nn, w, ob, oe, np, rank](Long Nr, const Long* rdcnt, const Long* rddsp, const char* rbuf, sctl::ConstIterator<Long> ritems, Long differs) {
        Long* const dp = thrust::raw_pointer_cast(dsp.data());
        DeviceScratch<Long, DevVec> dst(Nr);  // where each received block goes, in items
        Long* const tp = thrust::raw_pointer_cast(dst.data());
        const Long nrecv = ritems[np];
        // Nothing moves when every ghost slot gets back the count it already had: no received count
        // differs, and the ghosts hold no items besides the ones arriving.
        if (!differs && nrecv == c.total - c.owned) {
          thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr, detail_bcast::GatherOffsets{rp, dp, tp});
          detail_bcast::blockCopy<DevVec>(pol, thrust::raw_pointer_cast(data.data()), rbuf, rddsp, (const Long*)tp, rdcnt, Nr, w, nrecv);
          return;
        }
        // Rebuild the array: only my own nodes keep what they held, every ghost comes from its owner. A
        // rank sends only its own nodes, so what comes from lower ranks lies below mine, and the rest above.
        const Long before = ritems[rank];
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nn, detail_bcast::KeepOwned{cp, ob, oe});
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr, detail_bcast::ScatterCounts{rdcnt, rp, cp});
        detail::scanOffsets<DevVec>(pol, cp, dp, Nn);
        DevVec<char>& out = detail::PersistentBuffer<char, DevVec, detail::Buf::BcastOut>();
        detail::resizeDiscard(out, (c.owned + nrecv) * w);
        thrust::copy(pol, data.begin() + c.before * w, data.begin() + (c.before + c.owned) * w, out.begin() + before * w);
        thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr, detail_bcast::GatherOffsets{rp, dp, tp});
        detail_bcast::blockCopy<DevVec>(pol, thrust::raw_pointer_cast(out.data()), rbuf, rddsp, (const Long*)tp, rdcnt, Nr, w, nrecv);
        data.swap(out);
        c.before = before;
        c.total = c.owned + nrecv;
        c.host_stale = true;
      });
  prof.toc();
#endif
}

template <class Real, Integer DIM, template <class...> class DevVec>
template <class ValueType>
void GPUTree<Real, DIM, DevVec>::ReduceBroadcast(const std::string& name) {
  const Long np = comm_.Size(), rank = comm_.Rank();
  if (np == 1) return;
#ifdef SCTL_HAVE_MPI
  const detail::StageTimer<DevVec> prof{comm_};
  prof.tic("GPUTree::ReduceBroadcast", 6);
  const auto pol = detail::scratch_policy<DevVec, ValueType>();
  DevVec<char>& data = NodeData_(name);
  const NodeCounts& c = NodeCnt_(name);
  const Long Nn = (Long)node_mid_.size();
  SCTL_ASSERT((Long)c.dev.size() == Nn);
  if (ancestor_plan_.stale) { // the ancestors of my first node are shared with earlier ranks
    const Long Ns = mins_[rank].Depth();
    sctl::ScratchBuf<Morton<DIM>> smid(Ns);
    for (Long d = 0; d < Ns; d++) smid[d] = mins_[rank].Ancestor(d);
    sctl::ScratchBuf<Long> sncnt(np);
    for (Long p = 0; p < np; p++) {
      const Long a = std::lower_bound(smid.begin(), smid.begin() + Ns, mins_[p]) - smid.begin();
      const Long b = std::lower_bound(smid.begin(), smid.begin() + Ns, (p + 1 == np ? Morton<DIM>().Next() : mins_[p + 1])) - smid.begin();
      sncnt[p] = b - a;
    }
    detail_bcast::planBlocks<DIM, DevVec>(comm_, smid.begin(), Ns, sncnt.begin(), node_mid_, ancestor_plan_);
  }
  const Long* const cp = thrust::raw_pointer_cast(c.dev.data());
  const Long* const rp = thrust::raw_pointer_cast(ancestor_plan_.ridx.data());
  DeviceScratch<Long, DevVec> dsp(Nn + 1);
  detail::scanOffsets<DevVec>(pol, cp, thrust::raw_pointer_cast(dsp.data()), Nn);
  const Long dof = node_width_.at(name) / (Long)sizeof(ValueType);

  { // send them my partial values
    detail_bcast::exchangeBlocks<DevVec>(pol, comm_, ancestor_plan_, cp, thrust::raw_pointer_cast(dsp.data()), data, dof * (Long)sizeof(ValueType),
        [&pol, cp, rp](Long Nr, const Long* rdcnt, Long* bad) {
          thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr, detail_bcast::ReduceMismatch{rdcnt, rp, cp, bad});
        },
        [&pol, &data, &dsp, cp, rp, dof, np](Long Nr, const Long* rdcnt, const Long* rddsp, const char* rbuf, sctl::ConstIterator<Long> ritems, Long bad) {
          SCTL_ASSERT_MSG(!bad, "GPUTree::ReduceBroadcast: a received node is not held here, or its item count differs from the sender's");
          if (!ritems[np]) return;
          // Several ranks can send the same shared ancestor, so the blocks are grouped by node first.
          DeviceScratch<Long, DevVec> key(Nr), perm(Nr);
          using It = detail::ScratchIterator<Long, DevVec>;
          thrust::copy(pol, It(const_cast<Long*>(rp)), It(const_cast<Long*>(rp)) + Nr, key.begin());
          thrust::sequence(pol, perm.begin(), perm.end(), Long(0));
          detail::local_sort_by_key(pol, key, perm, Nr);
          // On the GPU round the average number of coefficients per block down to a power of two
          // so adjacent threads add adjacent coefficients. The host keeps one worker per block.
          int log_stride = 0;
          if constexpr (detail::is_device_vector_v<DevVec<ValueType>>) {
            for (Long avg = ritems[np] * dof / Nr; avg > 1; avg >>= 1) ++log_stride;
          }
          thrust::for_each_n(pol, thrust::counting_iterator<Long>(0), Nr << log_stride, detail_bcast::RunAddFunctor<ValueType>{
              thrust::raw_pointer_cast(key.data()), thrust::raw_pointer_cast(perm.data()), rdcnt, rddsp, cp, thrust::raw_pointer_cast(dsp.data()),
              (const ValueType*)rbuf, (ValueType*)thrust::raw_pointer_cast(data.data()), Nr, dof, log_stride});
        });
  }
  Broadcast(name);
  prof.toc();
#endif
}

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::WriteTreeVTK(std::string fname, bool show_ghost) const {
  using VTKReal = typename sctl::VTUData::VTKReal;
  sctl::VTUData vtu_data;
  if (DIM <= 3) {  // one cell per leaf, its 2^DIM corners as points
    static constexpr Integer Ncorner = (1u << DIM);
    const Long Nn = (Long)node_mid_.size();
    sctl::ScratchBuf<Morton<DIM>> mid(Nn);
    detail::deviceToHost(node_mid_.data(), Nn, mid.begin());
    sctl::ScratchBuf<NodeAttr> attr(Nn);
    detail::deviceToHost(node_attr_.data(), Nn, attr.begin());

    sctl::Vector<VTKReal>& coord = vtu_data.coord;
    sctl::Vector<int32_t>& connect = vtu_data.connect;
    sctl::Vector<int32_t>& offset = vtu_data.offset;
    sctl::Vector<uint8_t>& types = vtu_data.types;

    sctl::StaticArray<VTKReal, DIM> c;
    Long point_cnt = coord.Dim() / 3;
    Long connect_cnt = connect.Dim();
    for (Long nid = 0; nid < Nn; nid++) {
      if (!show_ghost && attr[nid].Ghost) continue;
      if (!attr[nid].Leaf) continue;

      mid[nid].Coord((sctl::Iterator<VTKReal>)c);
      const VTKReal s = sctl::pow<VTKReal>(0.5, mid[nid].Depth());
      for (Integer j = 0; j < Ncorner; j++) {
        for (Integer i = 0; i < DIM; i++) coord.PushBack(c[i] + ((j & (1u << i)) ? 1 : 0) * s);
        for (Integer i = DIM; i < 3; i++) coord.PushBack(0);
        connect.PushBack(point_cnt);
        connect_cnt++;
        point_cnt++;
      }
      offset.PushBack(connect_cnt);
      if (DIM == 2) types.PushBack(8);
      else if (DIM == 3) types.PushBack(11);
      else types.PushBack(4);
    }
  }
  vtu_data.WriteVTK(fname, comm_);
}

template <class Real, Integer DIM, template <class...> class DevVec>
void GPUTree<Real, DIM, DevVec>::DeleteData(const std::string& name) {
  SCTL_ASSERT_MSG(node_data_.find(name) != node_data_.end(), "GPUTree::DeleteData: unknown name.");
  node_data_.erase(name);
  node_cnt_.erase(name);
  node_width_.erase(name);
  data_moved_by_derived_.erase(name);
}

// Particle bookkeeping. The particles' codes, their order and the moves between caller and tree
// order live in a `SortScatter` per group (sort-scatter.hpp); the tree only maps them to nodes.
namespace detail_ptTree {

/**
 * A node's code, for comparing nodes against particles. Sound because a particle sits at MAX_DEPTH:
 * if its code differs from the node's the codes decide, and if it matches, the particle is the
 * deeper of the two and sorts after -- which is exactly where comparing codes alone places it.
 */
template <Integer DIM> struct NodeToCodeFunctor {
  SCTL_GPU_HD MortonCode<DIM> operator()(const Morton<DIM>& m) const { return m.mid; }
};

/**
 * a - b. Deliberately not `thrust::minus`. With CCCL older than 3.2 on sm_120 (Blackwell workstation and
 * consumer) GPUs, that functor makes CUB run this transform with its bulk-copy kernel, which contains a
 * call into the CUDA driver. The driver can't tell how much stack that call needs, so launching the kernel
 * raises the per-thread stack limit to about 14.6 KB for the rest of the process, tying up roughly 4 GiB of
 * GPU memory. CUB doesn't recognise a functor of our own and uses its plain kernel instead. Fixed upstream
 * in CCCL 3.2.0 (NVIDIA/cccl#6362); this can go once we require that.
 */
struct Difference {
  SCTL_GPU_HD Long operator()(Long a, Long b) const { return a - b; }
};

/** The partition as codes: `SortScatter`'s splitters. */
template <Integer DIM> void partitionCodes(sctl::Vector<MortonCode<DIM>>& codes, const sctl::Vector<Morton<DIM>>& mins) {
  if (codes.Dim() != mins.Dim()) codes.ReInit(mins.Dim());
  for (Long r = 0; r < mins.Dim(); r++) codes[r] = mins[r].mid;
}

}  // namespace detail_ptTree

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
PtTree<Real, DIM, DevVec, BaseTree>::PtTree(const Comm& comm, bool seed) : BaseTree(comm, seed) {
  detail_ptTree::partitionCodes<DIM>(partition_codes_, this->GetPartitionMID());
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
typename BaseTree::NodeCounts PtTree<Real, DIM, DevVec, BaseTree>::nodeCounts(const std::string& name) const {
  const auto pol = detail::scratch_policy<DevVec, MortonCode<DIM>>();
  const auto& node_mid = this->GetNodeMID();
  const auto& pm = groups_.find(name)->second.SortedKeys();
  const Long Nn = (Long)node_mid.size(), Npt = (Long)pm.size();
  DeviceScratch<Long, DevVec> pos(Nn + 1);
  const auto nc0 = thrust::make_transform_iterator(node_mid.begin(), detail_ptTree::NodeToCodeFunctor<DIM>{});
  thrust::lower_bound(pol, pm.begin(), pm.begin() + Npt, nc0, nc0 + Nn, pos.begin());
  thrust::fill(pol, pos.begin() + Nn, pos.begin() + Nn + 1, Npt);
  typename BaseTree::NodeCounts c;
  c.dev.resize(Nn);
  thrust::transform(pol, pos.begin() + 1, pos.begin() + Nn + 1, pos.begin(), c.dev.begin(), detail_ptTree::Difference{});
  c.owned = c.total = Npt;
  return c;
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::AddParticles(const std::string& name, DataView<const Real, DevVec> coord) {
  const detail::StageTimer<DevVec> prof{this->GetComm()};
  prof.tic("PtTree::AddParticles", 6);
  const auto pol = detail::scratch_policy<DevVec, MortonCode<DIM>>();
  const Long Nloc = (Long)coord.size() / DIM;
  SCTL_ASSERT((Long)coord.size() == Nloc * DIM);

  // The key is the bare MortonCode, not the Morton: every particle sits at MAX_DEPTH, so the depth
  // would only double the key and the exchange volume (NodeToCodeFunctor: why codes alone order them).
  auto& group = groups_.try_emplace(name, this->GetComm()).first->second;
  typename BaseTree::RefineSort s;
  const bool refined = this->takeRefinementSort(coord, s);  // the refinement's exchange put these particles on their owners
  if (refined) {
    group.Init(std::move(s.keys), std::move(s.pre), std::move(s.scnt), std::move(s.rcnt), std::move(s.post));
  } else {
    DeviceScratch<MortonCode<DIM>, DevVec> key(Nloc);
    thrust::transform(pol, thrust::counting_iterator<Long>(0), thrust::counting_iterator<Long>(Nloc), key.begin(),
                      detail::MakeMortonFunctor<Real, DIM>{thrust::raw_pointer_cast(coord.data())});
    group.Init(DataView<const MortonCode<DIM>, DevVec>{thrust::raw_pointer_cast(key.data()), Nloc}, &partition_codes_[this->GetComm().Rank()]);
  }
  for (auto& kv : pt_data_) {  // an existing group's data sets no longer match its particles: emptied, storage kept
    if (kv.second.particle_name == name && kv.first != name) {
      this->NodeData_(kv.first).resize(0);
      auto& c = this->NodeCnt_(kv.first);
      thrust::fill(pol, c.dev.begin(), c.dev.end(), Long(0));
      c.before = c.owned = c.total = 0;
      c.host_stale = true;
      kv.second.dof = 0;
    }
  }
  if (refined) {  // the refinement brought the coordinates in node order, and the counts, from the group's own keys, cover exactly them
    AddParticleData(name, name, Long(DIM));
    SCTL_ASSERT(this->NodeData_(name).size() == s.coord.size());
    this->NodeData_(name).swap(s.coord);
  } else {
    AddParticleData(name, name, coord, DIM);
  }
  prof.toc();
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::AddParticleData(const std::string& data_name, const std::string& particle_name, DataView<const Real, DevVec> data) {
  const auto it = groups_.find(particle_name);
  SCTL_ASSERT_MSG(it != groups_.end(), "PtTree::AddParticleData: unknown particle group.");
  AddParticleData(data_name, particle_name, data, detail::globalDof((Long)data.size(), it->second.LocalCount(), this->GetComm()));
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::AddParticleData(const std::string& data_name, const std::string& particle_name, DataView<const Real, DevVec> data, Long dof) {
  const auto it = groups_.find(particle_name);
  SCTL_ASSERT_MSG(it != groups_.end(), "PtTree::AddParticleData: unknown particle group.");
  SCTL_ASSERT_MSG((Long)data.size() == dof * it->second.LocalCount(), "PtTree::AddParticleData: data must hold dof values per particle.");
  AddParticleData(data_name, particle_name, dof);
  // The items are this rank's own, so they go in the owned window. The counts come from the particle
  // group, whose ghost slots a Broadcast may have filled; those slots stay unwritten here, as they
  // hold their owner's values and only a Broadcast of this data set brings them.
  const Long begin = this->NodeCnt_(data_name).before * dof;
  // the forward scatter reads the caller's array and writes the stored buffer, so neither end is copied
  it->second.ScatterForward((Real*)thrust::raw_pointer_cast(this->NodeData_(data_name).data()) + begin, (const Real*)thrust::raw_pointer_cast(data.data()), dof);
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::AddParticleData(const std::string& data_name, const std::string& particle_name, Long dof) {
  SCTL_ASSERT_MSG(groups_.find(particle_name) != groups_.end(), "PtTree::AddParticleData: unknown particle group.");
  sctl::tree_detail::assert_same_dof(this->GetComm(), dof, "PtTree::AddParticleData");
  // the group's own coordinates are counted from its particles; any other set takes the group's
  // counts, ghost slots and all, so the layouts stay in step
  this->addData_(data_name, dof * (Long)sizeof(Real), data_name == particle_name ? nodeCounts(particle_name) : typename BaseTree::NodeCounts(this->NodeCnt_(particle_name)));
  this->data_moved_by_derived_.insert(data_name);
  pt_data_[data_name] = PtData{particle_name, dof};
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
Long PtTree<Real, DIM, DevVec, BaseTree>::particleDataDof(const std::string& data_name, DataView<const Real, DevVec>& raw) const {
  const auto it = pt_data_.find(data_name);
  SCTL_ASSERT_MSG(it != pt_data_.end(), "PtTree::GetParticleData: unknown data name.");
  DataView<const Long, DevVec> cnt;
  this->GetData(raw, cnt, data_name);
  SCTL_ASSERT(raw.size() == this->NodeCnt_(data_name).total * it->second.dof);
  return it->second.dof;
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::scatterParticleData(const std::string& data_name, DataView<const Real, DevVec> raw, Long dof, Real* out) const {
  if (dof == 0) return;  // an emptied set: nothing to scatter
  // the reverse scatter reads the stored buffer and writes the output, so the payload is touched once
  const auto& g = groups_.find(pt_data_.find(data_name)->second.particle_name)->second;
  const auto& c = this->NodeCnt_(data_name);  // a Broadcast may have filled the ghost slots; the owned items scatter back
  SCTL_ASSERT_MSG(c.owned == g.SortedCount(), "PtTree::GetParticleData: the owned items do not match the group's sorted keys.");
  g.ScatterReverse(out, raw.data() + c.before * dof, dof);
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::GetParticleData(DevVec<Real>& data, const std::string& data_name) const {
  DataView<const Real, DevVec> raw;
  const Long dof = particleDataDof(data_name, raw);
  data.resize(groups_.find(pt_data_.find(data_name)->second.particle_name)->second.LocalCount() * dof);
  scatterParticleData(data_name, raw, dof, thrust::raw_pointer_cast(data.data()));
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::GetParticleData(DataView<Real, DevVec> data, const std::string& data_name) const {
  DataView<const Real, DevVec> raw;
  const Long dof = particleDataDof(data_name, raw);
  SCTL_ASSERT_MSG(data.size() == groups_.find(pt_data_.find(data_name)->second.particle_name)->second.LocalCount() * dof, "PtTree::GetParticleData: data must hold dof * Nlocal values.");
  scatterParticleData(data_name, raw, dof, data.data());
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
Long PtTree<Real, DIM, DevVec, BaseTree>::ParticleDataSize(const std::string& data_name) const {
  DataView<const Real, DevVec> raw;
  const Long dof = particleDataDof(data_name, raw);
  return groups_.find(pt_data_.find(data_name)->second.particle_name)->second.LocalCount() * dof;
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::DeleteParticleData(const std::string& data_name) {
  const auto it = pt_data_.find(data_name);
  SCTL_ASSERT_MSG(it != pt_data_.end(), "PtTree::DeleteParticleData: unknown data name.");
  const std::string particle_name = it->second.particle_name;
  if (data_name == particle_name) {  // deleting the group takes every data set on it
    std::vector<std::string> lst;
    for (const auto& kv : pt_data_) if (kv.second.particle_name == particle_name && kv.first != particle_name) lst.push_back(kv.first);
    for (const auto& x : lst) DeleteParticleData(x);
    groups_.erase(particle_name);
  }
  this->DeleteData(data_name);
  pt_data_.erase(data_name);
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::UpdateRefinement(DataView<const Real, DevVec> coord, Long M, bool balance21, sctl::Periodicity periodicity, Integer halo_size) {
  const Comm& comm = this->GetComm();
  const auto pol = detail::scratch_policy<DevVec, char>();
  BaseTree::UpdateRefinement(coord, M, balance21, periodicity, halo_size);
  detail_ptTree::partitionCodes<DIM>(partition_codes_, this->GetPartitionMID());

  for (auto& kv : groups_) {  // payloads follow their keys' re-cut; per-node counts come from the particles
    const std::string& group = kv.first;
    kv.second.Repartition(&partition_codes_[comm.Rank()]);
    const typename BaseTree::NodeCounts cnt_new = nodeCounts(group);

    std::vector<std::string> names;
    for (const auto& p : pt_data_) if (p.second.particle_name == group) names.push_back(p.first);
    for (const auto& name : names) {
      DevVec<char>& raw = this->NodeData_(name);
      auto& cnt = this->NodeCnt_(name);  // still as the payload is laid out against the old node list
      const Long w = pt_data_.at(name).dof * (Long)sizeof(Real);  // bytes per item
      // A Broadcast may have filled the ghost slots; the re-cut reads the owned stretch out of the
      // buffer where it lies and leaves `raw` holding only what it produced. The keys are globally
      // sorted, so their re-cut moves the payload the same way their block sizes do.
      detail::partitionN(pol, raw, cnt.before * w, cnt.owned * w, kv.second.SortedCount() * w, comm,
                         detail::PersistentBuffer<char, DevVec, detail::Buf::SwapOut>());
      cnt = cnt_new;
    }
  }
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::WriteParticleVTK(std::string fname, std::string data_name, bool show_ghost) const {
  using VTKReal = typename sctl::VTUData::VTKReal;
  const auto it = pt_data_.find(data_name);
  SCTL_ASSERT_MSG(it != pt_data_.end(), "PtTree::WriteParticleVTK: unknown data name.");
  const std::string& particle_name = it->second.particle_name;

  sctl::Vector<Long> pt_cnt, val_cnt;
  DataView<const Real, DevVec> pt_d, val_d;
  this->GetData(pt_d, pt_cnt, particle_name);
  this->GetData(val_d, val_cnt, data_name);
  sctl::ScratchBuf<Real> pt(pt_d.size()), val(val_d.size());
  detail::deviceToHost(pt_d.begin(), pt_d.size(), pt.begin());
  detail::deviceToHost(val_d.begin(), val_d.size(), val.begin());

  const Long Nn = (Long)this->GetNodeMID().size();
  sctl::ScratchBuf<typename BaseTree::NodeAttr> attr(Nn);
  detail::deviceToHost(this->GetNodeAttr().data(), Nn, attr.begin());
  const Long npt = sctl::omp_par::reduce(pt_cnt.begin(), pt_cnt.Dim());
  const Long vdof = (npt ? val.size() / npt : 0);

  sctl::VTUData vtu_data;
  Long pt_idx = 0;
  for (Long i = 0; i < Nn; i++) {
    const bool skip = (!show_ghost && attr[i].Ghost);
    for (Long j = 0; j < pt_cnt[i]; j++, pt_idx++) {
      if (skip) continue;
      for (Integer k = 0; k < DIM; k++) vtu_data.coord.PushBack((VTKReal)pt[pt_idx * DIM + k]);
      for (Integer k = DIM; k < 3; k++) vtu_data.coord.PushBack(0);
      for (Long k = 0; k < vdof; k++) vtu_data.value.PushBack((VTKReal)val[pt_idx * vdof + k]);
      vtu_data.connect.PushBack(vtu_data.offset.Dim());
      vtu_data.offset.PushBack(vtu_data.connect.Dim());
      vtu_data.types.PushBack(1);  // VTK_VERTEX
    }
  }
  vtu_data.WriteVTK(fname, this->GetComm());
}

template <class Real, Integer DIM, template <class...> class DevVec, class BaseTree>
void PtTree<Real, DIM, DevVec, BaseTree>::test() {
  const Comm& comm = Comm::World();
  const Long N = 100000;  // particles on this rank

  std::mt19937_64 rng(comm.Rank());
  std::uniform_real_distribution<Real> U(0, 1);
  std::vector<Real> x(N * DIM), f(N);
  for (auto& v : x) v = U(rng);
  for (Long i = 0; i < N; i++) f[i] = x[i * DIM];  // any per-particle value
  const DevVec<Real> xd(x.begin(), x.end()), fd(f.begin(), f.end());

  PtTree tree(comm);
  tree.UpdateRefinement(xd, 64, true);  // leaves hold at most 64 particles; 2:1 balanced
  tree.AddParticles("pt", xd);          // sorted into node order and distributed by the partition
  tree.AddParticleData("f", "pt", fd);  // follows the particles

  { // work on the stored data in place: the view aliases the tree's storage, in node order
    // cnt[i]: particles in node i
    DataView<Real, DevVec> v;
    sctl::Vector<Long> cnt;
    tree.GetData(v, cnt, "f");
    thrust::transform(v.begin(), v.end(), v.begin(), 2.0 * thrust::placeholders::_1);
  }

  DevVec<Real> out;
  tree.GetParticleData(out, "f");  // back in the caller's order: out[i] == 2 * f[i]
  std::vector<Real> h(out.size());
  thrust::copy(out.begin(), out.end(), h.begin());
  Long bad = 0;
  for (Long i = 0; i < N; i++) bad += (h[i] != 2 * f[i]);

  Long b, e;
  tree.GetOwnedRange(b, e);
  printf("rank %d: %ld particles, %ld nodes of which %ld owned, %ld values wrong\n",
         (int)comm.Rank(), (long)N, (long)tree.GetNodeMID().size(), (long)(e - b), (long)bad);
  SCTL_ASSERT_MSG(bad == 0, "PtTree::test: values came back wrong");
}

}  // namespace gpu_tree

#include "sctl/experimental/sort-scatter.txx"  // uses the detail helpers above

#endif  // _SCTL_EXPERIMENTAL_GPU_TREE_TXX_
