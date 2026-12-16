#pragma once
// Network-level direct solver for the slab Jacobian of a pipe network. WP L1-E (#44).
//
// Unknown layout (element-blocked, ADR 0011), global vector of size():
//   [ pipe 0: elements 0..K_0-1 | pipe 1 | ... | node 0 | node 1 | ... | globals ]
// Pipes carry the DG element coefficients (block size b_p = m (N_p+1)^2). A "node" is a small
// group of interface unknowns: a junction state, a 0D volume, or the ghost/boundary unknowns of
// a pipe end. "globals" are scalars coupled to everything, e.g. the point-kinetics unknowns
// (D9).
//
// Matrix structure (T1 Prop. 5.2 and Rem. 5.5):
//   - per pipe: block-tridiagonal with low-rank face couplings (BlockLine; periodic pipes also
//     have the wrap couplings);
//   - an attachment couples the first or last element of a pipe to a node: d R_elem / d u_node
//     (attach_in, b x n_j) and d R_node / d u_elem (attach_out, n_j x b);
//   - border(): a dense block over [nodes, globals] (node-node and node-global couplings);
//   - global_col(p) / global_row(p): dense couplings of every element of pipe p to and from the
//     globals.
//
// Solver (NetworkSolver): Schur complement on the border unknowns,
//   [ T  C ] [x_T]   [r_T]      S = A_BB - R T^{-1} C   (dense, LU with partial pivoting),
//   [ R  A_BB ] [x_B] = [r_B],   T = diag(line_p) factored per pipe (BlockLine).
// The border holds the node unknowns, the globals (bordered system for the kinetics) and, for
// each periodic pipe, its last element: the cyclic correction of T1 Rem. 5.5 (iii) is the same
// Schur complement with a border of b unknowns. Without periodic pipes the Schur size equals
// the number of node unknowns plus the number of globals, independent of the pipe lengths.
// C and R are kept in factored form, so S costs rank(C) line solves per pipe (n_j per attached
// node, g for the globals, at most 2 m(N+1) for the wrap of a periodic pipe).

#include <span>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/precond/block_line.hpp"

namespace stdg::precond {

enum class PipeEnd { left, right };

/// Topology and block sizes of a network Jacobian. The network layout (L1-C) produces it.
struct NetworkStructure {
  struct Pipe {
    index_t elements = 0;    ///< K
    index_t block_size = 0;  ///< b = m (N+1)^2
    index_t face_rank = -1;  ///< rank of the face couplings (< 0: dense, b)
    bool periodic = false;   ///< wrap couplings; no attachments allowed
  };
  struct Node {
    index_t size = 0;  ///< number of interface unknowns of the node
  };
  struct Attachment {
    index_t pipe = 0;
    PipeEnd end = PipeEnd::left;  ///< left: element 0, right: element K-1
    index_t node = 0;
  };
  std::vector<Pipe> pipes;
  std::vector<Node> nodes;
  std::vector<Attachment> attachments;
  index_t globals = 0;  ///< global scalar unknowns (bordered system)
};

class NetworkMatrix {
public:
  NetworkMatrix() = default;
  explicit NetworkMatrix(NetworkStructure s);

  [[nodiscard]] const NetworkStructure& structure() const noexcept { return s_; }
  [[nodiscard]] index_t size() const noexcept { return n_; }
  [[nodiscard]] index_t pipe_offset(index_t p) const;
  [[nodiscard]] index_t node_offset(index_t j) const;  ///< global index of the node's first unknown
  [[nodiscard]] index_t global_offset() const noexcept { return n_ - s_.globals; }
  /// Node unknowns + globals (dimension of border()).
  [[nodiscard]] index_t border_size() const noexcept { return nb_; }
  /// Element index of an attachment (0 or K-1).
  [[nodiscard]] index_t attachment_element(index_t a) const;

  [[nodiscard]] BlockLine& pipe(index_t p);
  [[nodiscard]] const BlockLine& pipe(index_t p) const;
  /// d R_elem / d u_node of attachment a: row-major b x n_j.
  [[nodiscard]] std::span<real> attach_in(index_t a);
  [[nodiscard]] std::span<const real> attach_in(index_t a) const;
  /// d R_node / d u_elem of attachment a: row-major n_j x b.
  [[nodiscard]] std::span<real> attach_out(index_t a);
  [[nodiscard]] std::span<const real> attach_out(index_t a) const;
  /// Dense border block over [nodes, globals]: row-major border_size()^2.
  [[nodiscard]] std::span<real> border() noexcept { return border_; }
  [[nodiscard]] std::span<const real> border() const noexcept { return border_; }
  /// d R_pipe / d u_globals: row-major (K b) x g.
  [[nodiscard]] std::span<real> global_col(index_t p);
  [[nodiscard]] std::span<const real> global_col(index_t p) const;
  /// d R_globals / d u_pipe: row-major g x (K b).
  [[nodiscard]] std::span<real> global_row(index_t p);
  [[nodiscard]] std::span<const real> global_row(index_t p) const;

  void set_zero() noexcept;
  /// y <- M x.
  void apply(std::span<const real> x, std::span<real> y) const;
  /// M <- diag(row) M diag(col), both of size().
  void scale(std::span<const real> row, std::span<const real> col);
  /// Max-abs of every row and every column (low-rank faces are expanded).
  void row_col_max(std::span<real> rowmax, std::span<real> colmax) const;
  /// y <- |M| x, entrywise absolute values (low-rank faces are expanded). With x = U this is
  /// T = |J| U of the D17 scaling (PLAN.md D17).
  void abs_apply(std::span<const real> x, std::span<real> y) const;
  /// Dense row-major size() x size() copy (tests and studies; O(size()^2) memory).
  [[nodiscard]] std::vector<real> to_dense() const;

private:
  /// Calls f(row, col, value) for every stored entry (low-rank faces expanded).
  template <class F>
  void for_each_entry(F&& f) const;

  NetworkStructure s_;
  index_t n_ = 0, nb_ = 0;
  std::vector<BlockLine> pipes_;
  std::vector<index_t> pipe_off_, node_off_;
  std::vector<std::vector<real>> ain_, aout_, gcol_, grow_;
  std::vector<real> border_;
};

/// Diagonal scaling M -> diag(row) M diag(col).
struct Scaling {
  std::vector<real> row, col;
};

/// Ruiz' iterative max-norm equilibration (D. Ruiz, "A scaling algorithm to equilibrate both
/// rows and columns norms in matrices", RAL-TR-2001-034), applied to M in place; returns the
/// cumulative scales. Row and column max-norms of the result tend to 1. Scales are rounded to
/// powers of two, so that scaling introduces no rounding error.
Scaling equilibrate_ruiz(NetworkMatrix& M, int iterations = 4);

struct NetworkSolverOptions {
  /// Steps of iterative refinement against the unfactored matrix (0: none). One step restores
  /// a backward error of O(eps) when block growth occurs (Skeel 1980; Higham 2002, Ch. 12).
  int refine_steps = 0;
};

struct NetworkStats {
  FactorStats lines;               ///< worst growth / pivot ratio over all pipes; summed flops
  index_t schur_size = 0;          ///< dimension of the Schur complement
  real schur_pivot_ratio = 0.0;    ///< pivot ratio of the Schur LU
  double schur_flops = 0.0;        ///< assembly (line solves, products) + LU of S
  index_t failed_pipe = -1;        ///< pipe whose line factorization failed, or -1
  bool schur_failed = false;       ///< zero/non-finite pivot in the Schur complement
};

/// Direct solve of NetworkMatrix + diag(shift) by per-pipe line factorization and a Schur
/// complement on the border. Keeps a reference to the matrix (and stores the line factors in
/// its BlockLine objects); the matrix must outlive the solver and must not be modified between
/// factorize() and solve_in_place(). Not thread-safe (internal workspace).
class NetworkSolver {
public:
  NetworkSolver() = default;
  explicit NetworkSolver(NetworkMatrix& M, NetworkSolverOptions opt = {});

  /// Factorize M + diag(shift) (shift empty or of size M.size()). false on failure (stats()).
  bool factorize(std::span<const real> shift = {});
  [[nodiscard]] bool factorized() const noexcept { return factorized_; }
  /// v <- (M + diag(shift))^{-1} v, including the configured refinement steps.
  void solve_in_place(std::span<real> v) const;
  [[nodiscard]] index_t schur_size() const noexcept { return ns_; }
  [[nodiscard]] const NetworkStats& stats() const noexcept { return stats_; }
  [[nodiscard]] NetworkSolverOptions& options() noexcept { return opt_; }

  /// Border columns coupled into one pipe: C = P Q, P (line rows x rank), Q (rank x ncols).
  struct ColCoupling {
    index_t col0 = 0, ncols = 0, rank = 0;
    std::vector<real> P;  ///< column-major: rank columns of length (active line size)
    std::vector<real> Q;  ///< row-major rank x ncols; empty: identity (rank == ncols)
    std::vector<real> W;  ///< T^{-1} P, same layout as P
  };
  /// Border rows coupled to one pipe: R = P Q, P (nrows x rank), Q (rank x line cols).
  struct RowCoupling {
    index_t row0 = 0, nrows = 0, rank = 0;
    std::vector<real> P;  ///< row-major nrows x rank; empty: identity (rank == nrows)
    std::vector<real> Q;  ///< row-major rank x (active line size)
    index_t q_begin = 0, q_end = 0;  ///< nonzero column range of Q
  };

private:
  void solve_once(std::span<real> v) const;

  NetworkMatrix* M_ = nullptr;
  NetworkSolverOptions opt_;
  index_t ns_ = 0;
  std::vector<index_t> border_to_global_;
  std::vector<index_t> periodic_border_;  // border offset of each pipe's last element, or -1
  std::vector<std::vector<ColCoupling>> cols_;
  std::vector<std::vector<RowCoupling>> rows_;
  std::vector<real> S_, shift_;
  std::vector<index_t> spiv_;
  mutable std::vector<real> xs_, tmp_, v0_, res_;
  NetworkStats stats_;
  bool factorized_ = false;
};

}  // namespace stdg::precond
