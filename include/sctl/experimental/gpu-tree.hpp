// Copyright (C) 2017-2026 The Simons Foundation, Inc. and the SCTL authors (see NOTICE)
// Author: Dhairya Malhotra
// SPDX-License-Identifier: Apache-2.0

/**
 * @file gpu-tree.hpp
 * Definition of the GPUTree class (experimental).
 *
 * Header-only, host + device, single-rank or distributed. MortonCode and Morton (the node type)
 * live in sctl/morton.hpp.
 */

#ifndef _SCTL_EXPERIMENTAL_GPU_TREE_HPP_
#define _SCTL_EXPERIMENTAL_GPU_TREE_HPP_

#include <map>
#include <set>
#include <string>

#include "sctl/morton.hpp"
#include "sctl/comm.hpp"    // Comm::Self() default, and the partition helpers the data layer uses
#include "sctl/vector.hpp"  // per-node counts stay host-side, as in sctl::Tree
#include "sctl/experimental/gpu-vector.hpp"  // HostVector, DeviceVector, DataView
#include "sctl/experimental/sort-scatter.hpp"

namespace gpu_tree {

using sctl::Integer;
using sctl::Long;
using sctl::Comm;
using sctl::Morton;
using sctl::MortonCode;

/**
 * Morton-order linear tree on a thrust backend, with the node set of `sctl::Tree` for the same
 * inputs. The object retains the tree, the partition and any named per-node data;
 * `UpdateRefinement` is a full rebuild, as in `sctl::Tree`, that remaps the data onto the new nodes.
 *
 * The one input on which the two node sets differ is a box where more than `M` particles share a
 * single Morton code: no refinement separates them, so the box stays over `M` however deep it goes,
 * and the two libraries stop at different depths -- this one at `MAX_DEPTH`, `sctl::Tree` as soon as
 * the run is alone in a box. Both are leaves that splitting cannot make smaller, so neither is
 * wrong; only the node count differs, and only for such runs.
 *
 * @tparam Real Data type for the particle coordinates.
 * @tparam DIM Number of spatial dimensions.
 * @tparam DevVec Container template for the tree and its data: `HostVector` or `DeviceVector`.
 */
template <class Real, Integer DIM, template <class...> class DevVec = HostVector> class GPUTree {
  static_assert(DIM > 0, "GPUTree: DIM must be positive");

 public:

  /**
   * Structure for storing attributes of a tree node.
   */
  struct NodeAttr {
    unsigned char Leaf : 1,   ///< no child of this node is in the tree
                  Ghost : 1;  ///< outside this rank's owned range
  };

  /**
   * Node lists, one array per kind (structure of arrays, unlike `sctl::Tree`): how the build
   * produces them and how a kernel reads them. Indices are into the node list; `-1` means absent
   * (no parent at the root, no children at a leaf, no same-level neighbor across a domain face or
   * where the tree is coarser). `p2n` is `GetNodeMID()[i].Path2Node()`.
   */
  template <template <class...> class Vec> struct NodeLists {
    Vec<Long> parent;  ///< `N`: index of the parent
    Vec<Long> child;   ///< `N * 2^DIM`, row-major: indices of the children
    Vec<Long> nbr;     ///< `N * 3^DIM`, row-major: indices of the same-level neighbors
  };

  /**
   * @return The number of spatial dimensions.
   */
  static constexpr Integer Dim() { return DIM; }

  /**
   * Constructs a GPUTree object.
   *
   * @param comm_ Communicator.
   * @param seed Build the coarse starting tree that lets data be attached before any refinement.
   *        Without it the tree is empty until the first `UpdateRefinement`, which must then come
   *        before any other call; for callers that refine at once.
   */
  explicit GPUTree(const Comm& comm_ = Comm::Self(), bool seed = true);

  /**
   * @return Vector of Morton IDs partitioning the processor domains.
   */
  const sctl::Vector<Morton<DIM>>& GetPartitionMID() const { return mins_; }

  /**
   * @return Vector of Morton IDs of tree nodes.
   */
  const DevVec<Morton<DIM>>& GetNodeMID() const { return node_mid_; }

  /**
   * @return Vector of attributes of tree nodes.
   */
  const DevVec<NodeAttr>& GetNodeAttr() const { return node_attr_; }

  /**
   * @return Node-lists of tree nodes.
   */
  const NodeLists<DevVec>& GetNodeLists() const { return node_lists_; }

  /**
   * @return The communicator.
   */
  const Comm& GetComm() const { return comm_; }

  /**
   * This rank's own nodes within `GetNodeMID()`; the rest are ghosts. Equivalent to scanning
   * `GetNodeAttr()` for the non-ghost run, which the build already knows.
   *
   * @param[out] begin Index of this rank's first owned node.
   * @param[out] end One past its last owned node.
   */
  void GetOwnedRange(Long& begin, Long& end) const;

  /**
   * Update tree refinement and repartition node data among the new tree nodes.
   *
   * @param[in] coord Particle coordinates in [0,1]^DIM, `DIM` values per point with the points in
   *        sequence: a `DevVec<Real>`, or a view of `n * DIM` values in backend memory.
   * @param[in] M Maximum number of particles per tree node.
   * @param[in] balance21 Whether to do level-restriction (2:1 balance refinement).
   * @param[in] periodicity Per-axis periodicity bitmask (e.g. `Periodicity::X | Periodicity::Y`, or `all_periodic(DIM)`).
   * @param[in] halo_size 2^halo_size neighboring boxes will be included in the halo region. Default value of -1 means no halo region.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void UpdateRefinement(DataView<const Real, DevVec> coord, Long M = 1, bool balance21 = 0, sctl::Periodicity periodicity = sctl::Periodicity::NONE, Integer halo_size = -1);

  /**
   * Add named data to the tree nodes.
   *
   * @param[in] name Name for the data; an existing set of the name is replaced, reusing its
   * storage when the new size fits.
   * @param[in] data Contiguous data for all nodes, concatenated in node
   * order. Must satisfy `data.size() == dof * sum(cnt)` for some `dof >= 0`.
   * @param[in] cnt Number of data elements per node (length = number of tree nodes). Host-side, as
   * in `sctl::Tree`; the tree keeps its own copy on the device. The payload stays on the device and is
   * never copied to the host.
   *
   * @note Collective; must be called from all processes.
   *
   * @warning Storage is type-erased. `GetData` with a `View<U>` for this `name` only
   * round-trips when `U` matches the `ValueType` used here.
   */
  template <class ValueType> void AddData(const std::string& name, const DevVec<ValueType>& data, const sctl::Vector<Long>& cnt);

  /**
   * Add named data without values: `cnt[i] * dof` unwritten elements for node i, to be filled in
   * place through the view `GetData` fills. No data moves; every rank gives the same `dof`. An
   * existing set of the name is replaced, reusing its storage when the new size fits.
   *
   * @note Collective; must be called from all processes.
   */
  template <class ValueType> void AddData(const std::string& name, Long dof, const sctl::Vector<Long>& cnt);

  /** Non-owning view of a data set's storage on this backend; see `DataView`. */
  template <class T> using View = DataView<T, DevVec>;

  /** `AddData` without values, with the counts in backend memory; they never pass through the host. */
  template <class ValueType> void AddData(const std::string& name, Long dof, View<const Long> cnt);

  /**
   * Get node data as views of the stored buffers, as `sctl::Tree::GetData` does: `data` over the
   * payload, `cnt` over the per-node counts. Neither owns; both are valid until the set is
   * reallocated (`UpdateRefinement`, `Broadcast`, `ReduceBroadcast`, `DeleteData`). A const tree yields a
   * const view.
   *
   * @param[out] data View of the stored data for this name.
   * @param[out] cnt View of the number of data items per node (length = number of tree nodes); not to be
   * modified. The counts live on the device; this is a host copy, made on the first call after they change.
   * @param[in] name Name of the data.
   *
   * @warning `ValueType` must match the type used in the corresponding
   * `AddData`; otherwise the bytes are silently reinterpreted.
   */
  template <class ValueType> void GetData(View<ValueType>& data, sctl::Vector<Long>& cnt, const std::string& name);
  template <class ValueType> void GetData(View<const ValueType>& data, sctl::Vector<Long>& cnt, const std::string& name) const;

  /** `GetData` with the counts as a view of the stored device array, with the same lifetime as `data`. */
  template <class ValueType> void GetData(View<ValueType>& data, View<const Long>& cnt, const std::string& name);
  template <class ValueType> void GetData(View<const ValueType>& data, View<const Long>& cnt, const std::string& name) const;

  /**
   * A data set's item counts summed: over the nodes ahead of this rank's own (`GetOwnedRange`), over
   * its own, and over all of them. Kept on the host, so no device work is involved.
   */
  void GetItemCounts(const std::string& name, Long& before_owned, Long& owned, Long& total) const;

  /**
   * Delete data from the tree nodes.
   *
   * @param[in] name Name of the data.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void DeleteData(const std::string& name);

  /**
   * Sum the partial values of nodes shared between processors, then fill the ghost copies with the
   * result. The ghost nodes themselves come from `UpdateRefinement`'s halo; only their data changes.
   *
   * @param[in] name Name of the data.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  template <class ValueType> void ReduceBroadcast(const std::string& name);

  /**
   * Fill the ghost copies of nodes with their owner's data. The ghost nodes themselves come from
   * `UpdateRefinement`'s halo; only their data changes.
   *
   * @param[in] name Name of the data.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void Broadcast(const std::string& name);

  /**
   * Write VTK visualization.
   *
   * @param[in] fname Filename for the output.
   * @param[in] show_ghost Whether to show ghost nodes.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void WriteTreeVTK(std::string fname, bool show_ghost = false) const;

 protected:

  /**
   * The stored buffers themselves, for a derived class that has to reallocate a data set in place
   * (`PtTree::UpdateRefinement` swaps in the re-cut payload), which the view from `GetData` cannot
   * do. `sctl::Tree` exposes the same seam as `GetData_`.
   */
  DevVec<char>& NodeData_(const std::string& name) { return node_data_.at(name); }
  const DevVec<char>& NodeData_(const std::string& name) const { return node_data_.at(name); }

  /** A data set's items per node, on the device, with the sums the host needs: the items ahead of the
   *  owned nodes, in them, and in all. `host` is a copy of `dev` for the host-count `GetData`, made on the
   *  first call after `dev` changes. */
  struct NodeCounts {
    DevVec<Long> dev;
    Long before = 0, owned = 0, total = 0;
    mutable sctl::Vector<Long> host;
    mutable bool host_stale = true;
  };
  NodeCounts& NodeCnt_(const std::string& name) { return node_cnt_.at(name); }
  const NodeCounts& NodeCnt_(const std::string& name) const { return node_cnt_.at(name); }

  /** Makes `cnt` the counts of `name`, with unwritten storage for them at `width` bytes per item. */
  void addData_(const std::string& name, Long width, NodeCounts&& cnt);

  /** Sets the sums of `cnt.dev`, by one reduction read back. */
  void sumCounts_(NodeCounts& cnt) const;

  std::set<std::string> data_moved_by_derived_;  ///< payloads a derived class moves itself after a rebuild; UpdateRefinement skips them

  /** How `UpdateRefinement` moved its particles to the partition: this rank's codes in order after the
   *  exchange and their coordinates (`DIM` Reals each, as bytes) in the same order, the local sorts
   *  before (`pre`) and after (`post`) it, and its counts. On one rank there is no exchange, so `post`,
   *  `scnt` and `rcnt` are empty. */
  struct RefineSort {
    DevVec<MortonCode<DIM>> keys;
    DevVec<char> coord;
    DevVec<Long> pre, post;
    sctl::Vector<Long> scnt, rcnt;
  };

  /** The last `UpdateRefinement`'s sort and exchange, if `coord` is the array it sorted; handed over once. */
  bool takeRefinementSort(DataView<const Real, DevVec> coord, RefineSort& s) {
    if (!refine_coord_ || coord.data() != refine_coord_ || coord.size() != refine_coord_n_) return false;
    s.keys.swap(refine_.keys);
    s.coord.swap(refine_.coord);
    s.pre.swap(refine_.pre);
    s.post.swap(refine_.post);
    s.scnt.Swap(refine_.scnt);
    s.rcnt.Swap(refine_.rcnt);
    refine_coord_ = nullptr;
    return true;
  }

 private:

  /** The halo as the build exchanges it: per rank, how many of my nodes it ghosts and how many of its nodes I
   *  ghost, and the index in the node list of each node sent and received, in exchange order. */
  struct HaloLists {
    sctl::Vector<Long> scnt, rcnt;
    DevVec<Long> sidx, ridx;
    void clear(Long np) {
      scnt.ReInit(np);
      rcnt.ReInit(np);
      scnt.SetZero();
      rcnt.SetZero();
      sidx.resize(0);
      ridx.resize(0);
    }
  };

  /**
   * The build step of `UpdateRefinement`, into caller-owned vectors: `tree` is this rank's full
   * linear tree slice (`(code, depth)` order, complete over the domain, coarse outside the halo),
   * `owned_range` its own [begin,end) within it, `partition` the first node of each rank (np
   * entries, caller-allocated), `node_attr` the Leaf/Ghost flags, `node_lists` the connectivity,
   * `halo` the halo exchange the build performed, `sort` how the particles were sorted and moved,
   * with their coordinates in node order.
   * Each output pointer may be null. Collective. When all particles fit one leaf, rank 0 holds the
   * root alone and every other rank an empty tree. `replicated`: every rank passes the same,
   * complete particle set, so the partition is worked out locally and nothing is exchanged unless
   * `balance21` or a halo asks for it.
   */
  static void buildTreeDist(DevVec<Morton<DIM>>& tree, DataView<const Real, DevVec> coord, Long M, const Comm& comm, bool balance21, sctl::Periodicity periodicity, Integer halo_size, Long* owned_range, Morton<DIM>* partition, DevVec<NodeAttr>* node_attr, NodeLists<DevVec>* node_lists, HaloLists* halo, RefineSort* sort, bool replicated = false);

  /** The view behind the `GetData` overloads; `VT` may be const. */
  template <class VT> View<VT> dataView(const std::string& name) const;

  /** Host counts as a data set's counts: copied to the device, with their sums. */
  NodeCounts uploadCounts_(const sctl::Vector<Long>& cnt) const;

  /** `cnt.host`, copied from the device first if `cnt.dev` changed since it was made. */
  const sctl::Vector<Long>& hostCounts_(const NodeCounts& cnt) const;

  sctl::Vector<Morton<DIM>> mins_;
  DevVec<Morton<DIM>> node_mid_;
  HaloLists halo_;  ///< also Broadcast's plan

  /** ReduceBroadcast's plan, shaped as `HaloLists`: the shared ancestors sent to and received from each
   *  rank, and my index of each node sent and received (-1 if not held). */
  struct BlockPlan {
    sctl::Vector<Long> scnt, rcnt;
    DevVec<Long> sidx, ridx;
    bool stale = true;
  };
  BlockPlan ancestor_plan_;
  DevVec<NodeAttr> node_attr_;
  NodeLists<DevVec> node_lists_;
  Long owned_begin_ = 0, owned_end_ = 0;

  RefineSort refine_;                    ///< the refinement's sort and exchange, until a group takes it
  const Real* refine_coord_ = nullptr;   ///< the coordinates they were sorted from, or null once taken
  Long refine_coord_n_ = 0;

  std::map<std::string, DevVec<char>> node_data_;  ///< payload, type-erased to bytes
  std::map<std::string, NodeCounts> node_cnt_;
  std::map<std::string, Long> node_width_;  ///< bytes per item, as the set was added: an empty rank cannot divide for it

  Comm comm_;
};

/**
 * Class template representing a point tree in a specified dimension, built on the device.
 *
 * Particle groups are named, sorted into the tree's node order, and their data follows the tree
 * through `UpdateRefinement`. `GetParticleData` scatters back to the caller's original ordering.
 *
 * @tparam Real Data type for the coordinates and values of points.
 * @tparam DIM Dimensionality of the point tree.
 * @tparam DevVec Container template for the tree and its data: `HostVector` or `DeviceVector`.
 * @tparam BaseTree Base class for the point tree. Defaults to GPUTree<Real,DIM,DevVec>.
 */
template <class Real, Integer DIM, template <class...> class DevVec = HostVector, class BaseTree = GPUTree<Real, DIM, DevVec>>
class PtTree : public BaseTree {
 public:

  /**
   * Constructor for PtTree.
   *
   * @param comm Communication object for distributed computing. Defaults to Comm::Self().
   * @param seed As for `GPUTree`: without the starting tree, `UpdateRefinement` must come first.
   */
  explicit PtTree(const Comm& comm = Comm::Self(), bool seed = true);

  /**
   * Update refinement of the point tree based on given coordinates.
   *
   * @param coord Coordinates of the points, `DIM` values per point with the points in sequence: a
   *        `DevVec<Real>`, or a view of `n * DIM` values in backend memory.
   * @param M Maximum number of points per box for refinement.
   * @param balance21 Flag indicating whether to construct a level-restricted
   *        tree with neighboring boxes within one level of each other.
   * @param periodicity Per-axis periodicity bitmask (e.g. `Periodicity::X | Periodicity::Y`, or `all_periodic(DIM)`).
   * @param[in] halo_size 2^halo_size neighboring boxes will be included in the halo region
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void UpdateRefinement(DataView<const Real, DevVec> coord, Long M = 1, bool balance21 = 0, sctl::Periodicity periodicity = sctl::Periodicity::NONE, Integer halo_size = -1);

  /**
   * Add particles to the point tree. An existing group of the name is replaced in place; the data
   * sets attached to it are emptied (size zero, storage kept) and must be added again.
   *
   * @param name Name of the particle group.
   * @param coord Coordinates of the particles, `DIM` values per particle with the particles in
   *        sequence: a `DevVec<Real>`, or a view of backend memory. `Nlocal = coord.size() / DIM`
   *        particles on this rank, in the caller's order.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void AddParticles(const std::string& name, DataView<const Real, DevVec> coord);

  /**
   * Add particle data to the point tree.
   *
   * @param data_name Name of the data; an existing set of the name is replaced, whatever group it was attached to.
   * @param particle_name Name of an existing particle group from `AddParticles`.
   * @param data Local data values, sized `dof * Nlocal[particle_name]` for some implicit `dof`, in
   *        the caller's particle order: a `DevVec<Real>`, or a view of backend memory. Reordered to
   *        match the particle group.
   *
   * @note Collective; must be called from all processes. Finding `dof` takes a reduction over the
   *       ranks, which the overload below avoids.
   */
  void AddParticleData(const std::string& data_name, const std::string& particle_name, DataView<const Real, DevVec> data);

  /** As above, with `dof` given, the same on every rank; `data` holds `dof * Nlocal[particle_name]` values. */
  void AddParticleData(const std::string& data_name, const std::string& particle_name, DataView<const Real, DevVec> data, Long dof);

  /**
   * Add particle data without values: `dof` unwritten values per particle of `particle_name`, in
   * the group's tree order, to be filled in place through the view `GetData` fills;
   * `GetParticleData` maps that order back to the caller's. Local, no communication.
   */
  void AddParticleData(const std::string& data_name, const std::string& particle_name, Long dof);

  /**
   * Get particle data from the point tree. The data scattered back to
   * the original ordering of the particles.
   *
   * @param data Vector to store the data values.
   * @param data_name Name of the data.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void GetParticleData(DevVec<Real>& data, const std::string& data_name) const;

  /**
   * Get particle data from the point tree into memory the caller owns. The data is scattered back
   * to the original ordering of the particles.
   *
   * @param data View of backend memory the values are written to. Must hold `dof * Nlocal` values:
   *        `Nlocal` the number of particles this rank passed to `AddParticles` for the group the
   *        data set is attached to (the caller's count, not the count after the sort into tree
   *        order), `dof` the values per particle given to `AddParticleData`.
   * @param data_name Name of the data.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void GetParticleData(DataView<Real, DevVec> data, const std::string& data_name) const;

  /**
   * Number of values `GetParticleData` writes on this rank for a data set: `dof * Nlocal`, with
   * `Nlocal` the number of particles this rank passed to `AddParticles` for the group the data set
   * is attached to (the caller's count, not the count after the sort into tree order) and `dof` the
   * values per particle given to `AddParticleData`.
   *
   * @param data_name Name of the data.
   */
  Long ParticleDataSize(const std::string& data_name) const;

  /**
   * Delete particle data from the point tree. Deleting a particle group also deletes every data
   * set attached to it.
   *
   * @param data_name Name of the data to delete.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void DeleteParticleData(const std::string& data_name);

  /**
   * Write particle data to a VTK file.
   *
   * @param fname Filename for the VTK file.
   * @param data_name Name of the data to write.
   * @param show_ghost Flag indicating whether to include ghost particles in the visualization.
   *
   * @note This is a collective operation and must be called from all processes in the communicator.
   */
  void WriteParticleVTK(std::string fname, std::string data_name, bool show_ghost = false) const;

  /**
   * Minimal example on `Comm::World()`: build a tree over random particles, attach a value per
   * particle, scale it in place through a view of the node data, and read it back in the caller's
   * order. Validation against `sctl::Tree` lives in `src/test-gpu-tree.cu`.
   */
  static void test();

 private:

  /** Particles of `name` falling in each node of `GetNodeMID()`. They all fall in owned nodes. */
  typename BaseTree::NodeCounts nodeCounts(const std::string& name) const;

  /** A data set's stored values and dof. */
  Long particleDataDof(const std::string& data_name, DataView<const Real, DevVec>& raw) const;

  /** The owned values of a data set back to the group's caller order, `dof` per particle, into `out`. */
  void scatterParticleData(const std::string& data_name, DataView<const Real, DevVec> raw, Long dof, Real* out) const;

  sctl::Vector<MortonCode<DIM>> partition_codes_;  ///< partition mins as codes: the SortScatter splitters; set with each partition
  std::map<std::string, SortScatter<MortonCode<DIM>, DevVec>> groups_;  ///< per particle group: codes in tree order, maps to/from caller order
  struct PtData {
    std::string particle_name;
    Long dof;
  };
  std::map<std::string, PtData> pt_data_;  ///< particle group and dof of each particle data set
};

}  // namespace gpu_tree

#include "sctl/experimental/gpu-tree.txx"

#endif  // _SCTL_EXPERIMENTAL_GPU_TREE_HPP_
