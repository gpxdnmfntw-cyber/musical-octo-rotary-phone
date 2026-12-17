// The M1 flow model (WP-S1, issue #89). See model.hpp.

#include <chrono>
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include "stdg/cheb/cheb.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/euler/state.hpp"
#include "stdg/heat/materials.hpp"
#include "stdg/jct/network.hpp"
#include "stdg/jct/pipe_sources.hpp"
#include "water.hpp"

namespace stdg::apr1400 {

namespace {

constexpr std::size_t N = 4;
using Eos = WaterEos;
using Law = dg::EulerSourceLaw<Eos, WaterViscosity, TubeWallSlot>;
using Th = jct::GenericThermo<Eos>;
using Net = jct::EulerNetwork<Eos, N, Law, Th>;
using Sys = steady::NetworkSteady<Net>;

// Case data that targets.json classes as input (steady-state.md s2.1, s2.6): A1, A3..A5, A9, A11, F4.
constexpr real P_core = 3983e6;       // A1
constexpr real A9 = 20991.2469005556; // kg/s
constexpr real bypass_fraction = 0.03;
constexpr real F4 = 6.89475729316836e6;  // Pa
constexpr real U9_argument = 2.3003;
constexpr real g0 = 9.80665;

// theta indices
enum Theta : int { k_sg = 0, k_byp, k_c1, k_c2, k_c3, k_c4, h_sec, n_theta };

const char* const parameter_names[n_theta] = {"K_SG_PRIMARY", "K_BYPASS",   "K_VESSEL_C1", "K_VESSEL_C2",
                                             "K_VESSEL_C3",  "K_VESSEL_C4", "H_SECONDARY"};

}  // namespace

struct M1Model::Impl {
  M1Options opt;
  const PlantData& plant;
  net::Network nw;
  WaterTable table;
  Eos eos;
  SgTubeWall wall;
  CoreHeat core;
  std::vector<real> theta;  // storage read by the pipe laws (fixed size)
  std::unique_ptr<Net> net;
  std::unique_ptr<Sys> sys;
  std::vector<std::size_t> tube_pipes;
  std::size_t p_core = 0, p_byp = 0, p_surge = 0, p_uhp = 0, n_uh = 0;
  std::vector<std::string> stagnant_pipes;
  real T_sat_F4 = 0, T_res = 0, p_res = 0;
  real g = g0;
  // connections whose losses carry the class C parameters
  std::vector<std::size_t> c_sg_in, c_sg_out, c_c1, c_c2, c_c4;

  Impl(const M1Options& o, const PlantData& pl, const std::string& table_path, real h_factor)
      : opt(o),
        plant(pl),
        nw(load_m1_network(o.net_path, o.degree, h_factor)),
        table(table_path),
        eos(table),
        wall(make_wall(pl, nw)),
        core(P_core, pl.number("core.active_length"), U9_argument),
        theta(n_theta, 0.0) {
    build();
  }

  static SgTubeWall make_wall(const PlantData& pl, const net::Network& nw) {
    const net::Pipe& t = nw.pipes.at(nw.pipe_index("TUBES1"));
    const real L = t.length(), heated = pl.number("sg.tube_average_active_length");
    const real unheated = 0.5 * (L - heated);
    const real r_o = 0.5 * pl.number("sg.tube_outside_diameter"), r_i = 0.5 * pl.number("sg.tube_inside_diameter");
    const real Ts = eos::if97::Tsat(F4);
    return SgTubeWall({r_i, r_o, pl.number("sg.tubes"), unheated, L - unheated}, heat::materials::alloy690(), Ts);
  }

  [[nodiscard]] std::size_t pipe(const std::string& name) const {
    const std::size_t i = nw.pipe_index(name);
    if (i == net::npos) throw std::runtime_error("M1 model: no pipe '" + name + "'");
    return i;
  }
  [[nodiscard]] std::size_t node(const std::string& name) const {
    const std::size_t i = nw.node_index(name);
    if (i == net::npos) throw std::runtime_error("M1 model: no node '" + name + "'");
    return i;
  }

  /// rho(p, T) of the trial EOS: secant on T(rho, e(rho, p)) = T from IF97 region 1.
  [[nodiscard]] real density_pT(real p, real T) const {
    const auto st = eos::if97::evaluate_pT(eos::if97::Equation::region1, p, T);
    real r0 = st ? st->props.rho : 700.0;
    auto f = [&](real r) { return eos.temperature(r, eos.internal_energy(r, p)) - T; };
    real r1 = r0 * 1.001, f0 = f(r0), f1 = f(r1);
    for (int k = 0; k < 50 && std::isfinite(f1) && std::abs(f1) > 1e-12 * T; ++k) {
      const real r2 = r1 - f1 * (r1 - r0) / (f1 - f0);
      r0 = r1;
      f0 = f1;
      r1 = r2;
      f1 = f(r1);
    }
    if (!std::isfinite(f1)) throw std::runtime_error("M1 model: density(p, T) failed");
    return r1;
  }

  void build() {
    p_core = pipe("CORE");
    p_byp = pipe("BYP");
    p_surge = pipe("SURGE");
    p_uhp = pipe("UHP");
    n_uh = node("UH");
    for (const char* t : {"TUBES1", "TUBES2"}) tube_pipes.push_back(pipe(t));
    T_sat_F4 = eos::if97::Tsat(F4);
    const net::Node& pz = nw.nodes.at(node("PZR"));
    T_res = pz.params.at("T").value(0);
    p_res = pz.params.at("p").value(0);
    const real D_tube = plant.number("sg.tube_inside_diameter");

    // ---- sources
    std::vector<jct::PipeSources<1>> src(nw.pipes.size());
    for (auto& s : src) s.wall = [](std::size_t, real) { return std::array<real, 1>{0.0}; };
    // K_BYPASS: uniform over BYP, referred to its own area (ADR 0071 §1); C3 uniform over CORE.
    src[p_byp].losses.push_back({1.0, nw.pipes[p_byp].mesh.area.front(), 0.0, -1.0});
    src[p_core].losses.push_back({1.0, nw.pipes[p_core].mesh.area.front(), 0.0, -1.0});
    src[p_core].heat_rate = [this](std::size_t, real s) { return core.linear_rate(s); };
    for (const std::size_t t : tube_pipes)
      src[t].wall = [this, t](std::size_t e, real) {
        const auto& br = nw.pipes[t].mesh.breaks;
        return std::array<real, 1>{wall.heated(0.5 * (br[e] + br[e + 1])) ? 1.0 : 0.0};
      };

    heat::NusseltOptions nu;
    nu.correlation = heat::TurbulentCorrelation::dittus_boelter;
    nu.prandtl_exponent = 0.3;  // U31: tube side of the steam generator
    jct::PipeModel<Law, N> pm;
    pm.law = [this, nu, D_tube](std::size_t p) {
      Law l;
      l.base.eos = eos;
      l.viscosity = WaterViscosity{eos};
      l.wall = TubeWallSlot{&wall, nu, D_tube};
      l.wall_friction = true;
      l.theta = theta.data();
      l.parameters.wall_value[0] = 7.5407337169987105;
      if (p == p_byp) l.parameters.loss = k_byp;
      if (p == p_core) l.parameters.loss = k_c3;
      for (const std::size_t t : tube_pipes)
        if (p == t) l.parameters.wall[0] = h_sec;
      return l;
    };
    pm.fields = jct::source_field_model<Law, N>(nw, src);

    jct::NetworkOptions jo;
    jo.density_from_temperature = [this](real p, real T) { return density_pT(p, T); };

    const real rho_ref = density_pT(15.5e6, 573.0);
    net = std::make_unique<Net>(nw, eos, Th(eos, rho_ref, 15.5e6), std::move(pm), jo);

    // ---- connections of the class C port losses (ADR 0023 §2, ADR 0071 §2)
    c_c1 = {nw.pipes[pipe("DC")].conn_start};
    c_c2 = {nw.pipes[p_core].conn_start};
    c_c4 = {nw.pipes[pipe("HL1")].conn_start, nw.pipes[pipe("HL2A")].conn_start};
    for (const char* t : {"TUBES1", "TUBES2"}) {
      c_sg_in.push_back(nw.pipes[pipe(t)].conn_start);
      c_sg_out.push_back(nw.pipes[pipe(t)].conn_end);
    }

    // ---- steady system with the declared stagnant branches (ADR 0070)
    steady::NetworkSteadyOptions so;
    so.stagnant.push_back({"U34 SURGE", {p_surge}, {}, T_res});
    so.stagnant.push_back({"U35 UHP/UH", {p_uhp}, {n_uh}, opt.T_A5});
    stagnant_pipes = {"SURGE", "UHP"};
    so.temperature = [this](real rho, real rhoe) {
      const real e = rhoe / rho;
      const auto st = eos.state<real>(rho, e);
      // T(rho, E), E = rho e: dT/drho|_E = T_rho - T_e e/rho, dT/dE = T_e/rho.
      return std::array<real, 3>{st.T, st.T_rho - st.T_e * e / rho, st.T_e / rho};
    };
    so.temperature_operation_count = Eos::operation_count;
    so.set_parameters = [this](std::span<const real> th) { apply_theta(th); };
    auto sum_cols = [this](std::vector<std::pair<std::size_t, real>> cs) -> steady::NetworkParameterColumn {
      return [this, cs = std::move(cs)](std::span<const real> U, std::span<real> dR) {
        std::vector<real> kin(dR.size()), kout(dR.size());
        std::fill(dR.begin(), dR.end(), 0.0);
        for (const auto& [conn, w] : cs) {
          net->loss_derivative(U, conn, kin, kout);
          for (std::size_t i = 0; i < dR.size(); ++i) dR[i] += w * (kin[i] + kout[i]);
        }
      };
    };
    // theta_SG sets K/2 at each tube inlet and K/2 at each tube outlet port.
    std::vector<std::pair<std::size_t, real>> sg;
    for (const auto c : c_sg_in) sg.emplace_back(c, 0.5);
    for (const auto c : c_sg_out) sg.emplace_back(c, 0.5);
    so.columns.resize(n_theta);
    so.columns[k_sg] = sum_cols(sg);
    so.columns[k_byp] = steady::network_source_column(*net, k_byp);
    so.columns[k_c1] = sum_cols({{c_c1[0], 1.0}});
    so.columns[k_c2] = sum_cols({{c_c2[0], 1.0}});
    so.columns[k_c3] = steady::network_source_column(*net, k_c3);
    so.columns[k_c4] = sum_cols({{c_c4[0], 1.0}, {c_c4[1], 1.0}});
    so.columns[h_sec] = steady::network_source_column(*net, h_sec);
    sys = std::make_unique<Sys>(*net, std::move(so));
  }

  /// theta -> the places where the network reads it (D83: set_port_loss for the ports).
  void apply_theta(std::span<const real> th) {
    for (int k = 0; k < n_theta; ++k) theta[static_cast<std::size_t>(k)] = th[static_cast<std::size_t>(k)];
    for (const auto c : c_sg_in) net->set_port_loss(c, 0.5 * th[k_sg], 0.5 * th[k_sg]);
    for (const auto c : c_sg_out) net->set_port_loss(c, 0.5 * th[k_sg], 0.5 * th[k_sg]);
    net->set_port_loss(c_c1[0], th[k_c1], th[k_c1]);
    net->set_port_loss(c_c2[0], th[k_c2], th[k_c2]);
    for (const auto c : c_c4) net->set_port_loss(c, th[k_c4], th[k_c4]);
  }

  // ------------------------------------------------------------------------- states

  [[nodiscard]] Station at(std::span<const real> w, std::size_t p, std::size_t e, real xi) const {
    const auto q = sys->point(w, p, e, xi);
    const auto a = net->pipe(p).fields_at(static_cast<index_t>(e), xi);
    Station st;
    st.A = a[0];
    st.z = a[1] / g;
    st.rho = q[0] / st.A;
    st.u = q[1] / q[0];
    st.e = q[2] / q[0] - 0.5 * st.u * st.u;
    const auto P = eos.pressure(st.rho, st.e);
    st.p = P.p;
    st.T = eos.temperature(st.rho, st.e);
    st.h = st.e + st.p / st.rho;
    st.mdot = q[1];
    const auto& br = nw.pipes[p].mesh.breaks;
    st.s = br[e] + 0.5 * (br[e + 1] - br[e]) * (1 + xi);
    return st;
  }
  [[nodiscard]] Station at_s(std::span<const real> w, std::size_t p, real s) const {
    const auto& br = nw.pipes[p].mesh.breaks;
    std::size_t e = 0;
    while (e + 2 < br.size() && s > br[e + 1]) ++e;
    const real xi = std::clamp(2 * (s - br[e]) / (br[e + 1] - br[e]) - 1, -1.0, 1.0);
    return at(w, p, e, xi);
  }
  [[nodiscard]] Station at_end(std::span<const real> w, std::size_t p, bool end) const {
    const std::size_t K = nw.pipes[p].num_elements();
    return end ? at(w, p, K - 1, 1.0) : at(w, p, 0, -1.0);
  }

  // ------------------------------------------------------------------------- initial state

  std::vector<real> initial_state_vector() {
    // Mass flows of the DCD state (A9 shares) and temperatures A4/A5 per segment.
    const real TA4 = opt.T_A4, TA5 = opt.T_A5;
    struct Seg {
      real mdot, T0, T1;  // temperature at the pipe start and end
    };
    std::map<std::string, Seg> seg;
    const real m_loop = 0.5 * A9, m_cl = 0.25 * A9;
    seg["HL1"] = {m_loop, TA5, TA5};
    seg["HL2A"] = {m_loop, TA5, TA5};
    seg["HL2B"] = {m_loop, TA5, TA5};
    seg["TUBES1"] = {m_loop, TA5, TA4};
    seg["TUBES2"] = {m_loop, TA5, TA4};
    for (const char* n : {"SL1A", "SL1B", "SL2A", "SL2B", "CL1A", "CL1B", "CL2A", "CL2B"}) seg[n] = {m_cl, TA4, TA4};
    seg["DC"] = {A9, TA4, TA4};
    seg["CORE"] = {A9 * (1 - bypass_fraction), TA4, TA5};
    seg["BYP"] = {A9 * bypass_fraction, TA4, TA4};
    seg["UHP"] = {0.0, TA5, TA5};
    seg["SURGE"] = {0.0, T_res, T_res};
    const real rho_s = density_pT(p_res, T_res);
    const real phi_ref = g * 6.08;  // the reservoir sits at z = 6.08 m
    const real p_ref = p_res + rho_s * phi_ref;
    auto p_of = [&](real rho, real phi) { return p_ref - rho * phi; };
    net->set_dt(2.0);
    net->set_initial(
        [&](std::size_t p, real s, const dg::svec<2>& a) {
          const auto& sg = seg.at(nw.pipes[p].name);
          const real f = s / nw.pipes[p].length();
          const real T = sg.T0 + (sg.T1 - sg.T0) * f;
          const real rho0 = density_pT(15.5e6, T);
          const real rho = density_pT(p_of(rho0, a[1]), T);
          const real u = sg.mdot / (rho * a[0]);
          return euler::to_conservative(eos, rho, u, p_of(rho, a[1]), a[0]);
        },
        [&](std::size_t j) {
          static const std::map<std::string, real> T_node = {
              {"RV_IN", opt.T_A4}, {"LP", opt.T_A4}, {"UP", opt.T_A5}, {"UH", opt.T_A5}, {"SG1_IN", opt.T_A5},
              {"SG2_IN", opt.T_A5}, {"SG1_OUT", opt.T_A4}, {"SG2_OUT", opt.T_A4}, {"JSURGE", opt.T_A5}};
          const std::string& nm = net->node(j).name;
          const auto it = T_node.find(nm);
          const real T = it != T_node.end() ? it->second : opt.T_A4;  // pumps: suction/discharge A4
          const real rho0 = density_pT(15.5e6, T);
          const real phi = net->node(j).phi;
          const real rho = density_pT(p_of(rho0, phi), T);
          return std::array<real, 2>{rho, p_of(rho, phi)};
        });
    std::vector<real> U(net->size());
    net->initial_guess(U);
    std::vector<real> w(static_cast<std::size_t>(sys->size()));
    sys->restrict(U, w);
    return w;
  }
};

// ------------------------------------------------------------------------------ public API

M1Model::M1Model(const M1Options& opt, const PlantData& plant, const std::string& eos_table, real h_max_factor)
    : impl_(std::make_unique<Impl>(opt, plant, eos_table, h_max_factor)) {}
M1Model::~M1Model() = default;

const net::Network& M1Model::network() const noexcept { return impl_->nw; }
std::size_t M1Model::unknowns() const noexcept { return static_cast<std::size_t>(impl_->sys->size()); }
std::vector<std::string> M1Model::parameter_ids() { return {parameter_names, parameter_names + n_theta}; }
std::string M1Model::counter_report(const std::vector<real>& w, const std::vector<real>& theta) const {
  std::vector<real> G(w.size());
  impl_->sys->reset_junction_statistics();
  const auto t0 = std::chrono::steady_clock::now();
  impl_->sys->residual(w, theta, G);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  char b[64];
  std::snprintf(b, sizeof b, "one residual %.2f s; ", sec);
  return b + impl_->sys->junction_report();
}

double M1Model::time_residual(const std::vector<real>& w, const std::vector<real>& theta, int reps) const {
  std::vector<real> G(w.size());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) impl_->sys->residual(w, theta, G);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
}

long M1Model::operation_count() const noexcept { return impl_->sys->operation_count(); }
const std::vector<std::string>& M1Model::stagnant_pipe_names() const noexcept { return impl_->stagnant_pipes; }

std::vector<real> M1Model::initial_theta() const {
  std::vector<real> t(n_theta, 0.0);
  t[h_sec] = 7.5407337169987105;  // registry magnitude (ADR 0071 §6)
  return t;
}

std::vector<steady::Parameter> M1Model::parameters(const std::vector<real>& theta) const {
  std::vector<steady::Parameter> ps;
  for (int k = 0; k < n_theta; ++k) {
    steady::Parameter p;
    p.id = parameter_names[k];
    p.value = theta.at(static_cast<std::size_t>(k));
    p.magnitude = k == h_sec ? 7.5407337169987105 : 1.0;
    p.lower = 0.0;
    p.lower_closed = k != h_sec;  // h > 0 (open), K >= 0 (closed): D28
    p.upper = std::numeric_limits<real>::infinity();
    p.upper_closed = false;
    p.expected_sign = (k == k_sg || k == k_byp || k == h_sec) ? -1 : 1;
    ps.push_back(p);
  }
  return ps;
}

std::vector<real> M1Model::initial_state() { return impl_->initial_state_vector(); }

M1Model::Stage1 M1Model::stage1(solver::Context& ctx, std::vector<real> w, const std::vector<real>& theta) {
  steady::SteadyDriver drv(ctx, *impl_->sys, {}, parameters(theta));
  Stage1 r;
  r.report = drv.continuation(w);
  r.w = std::move(w);
  return r;
}

M1Model::Stage1 M1Model::stage1_chunked(
    solver::Context& ctx, std::vector<real> w, const std::vector<real>& theta, long chunk,
    const std::function<void(const std::vector<real>&, const steady::ContinuationReport&)>& on_chunk) {
  Stage1 total;
  for (;;) {
    steady::SteadyDriver drv(ctx, *impl_->sys, {}, parameters(theta));
    steady::ContinuationOptions co;
    co.max_pseudo_steps = chunk;
    auto rep = drv.continuation(w, co);
    const bool capped = rep.status == steady::Status::failed && rep.message == "max_pseudo_steps reached";
    const auto keep = total.report.counts;
    const long ps = total.report.pseudo_steps, rj = total.report.rejected_steps;
    total.report = rep;
    total.report.counts.add(keep);
    total.report.pseudo_steps += ps;
    total.report.rejected_steps += rj;
    if (on_chunk) on_chunk(w, total.report);
    if (!capped) break;
  }
  total.w = std::move(w);
  return total;
}

std::string M1Model::cost_report(const std::vector<real>& w, const std::vector<real>& theta, int reps) const {
  auto& S = *impl_->sys;
  precond::NetworkMatrix M(S.structure());
  std::vector<real> v(w.size(), 1.0), y(w.size());
  auto clock = [] { return std::chrono::steady_clock::now(); };
  auto sec = [&](auto t0) { return std::chrono::duration<double>(clock() - t0).count() / reps; };
  S.reset_junction_statistics();
  auto t0 = clock();
  for (int i = 0; i < reps; ++i) {
    M.set_zero();
    S.jacobian(w, theta, M);
  }
  const double tj = sec(t0);
  const std::string jr = S.junction_report();
  precond::NetworkSolver ns(M);
  t0 = clock();
  for (int i = 0; i < reps; ++i) ns.factorize();
  const double tf = sec(t0);
  t0 = clock();
  for (int i = 0; i < reps; ++i) M.apply(v, y);
  const double ta = sec(t0);
  t0 = clock();
  for (int i = 0; i < reps; ++i) {
    std::fill(y.begin(), y.end(), 1.0);
    ns.solve_in_place(y);
  }
  const double ts = sec(t0);
  char b[400];
  std::snprintf(b, sizeof b,
                "Jacobian assembly %.3f s, factorization %.3f s, Jv %.5f s, preconditioner solve %.5f s (mean of %d); "
                "Krylov iteration = Jv + solve = %.5f s\nassembly counters (all reps): ",
                tj, tf, ta, ts, reps, ta + ts);
  return b + jr;
}

void M1Model::assemble_loop(const std::vector<real>& w, const std::vector<real>& theta, int reps) const {
  precond::NetworkMatrix M(impl_->sys->structure());
  for (int i = 0; i < reps; ++i) {
    M.set_zero();
    impl_->sys->jacobian(w, theta, M);
  }
}

namespace {
struct StationRef {
  const char* pipe;
  int kind;  // 0: middle, 1: start, 2: end
};
struct TargetSpec {
  const char* id;
  std::vector<StationRef> stations;
  std::function<real(const std::vector<Station>&, real g)> f;  // native units of targets.json
  real target, scale;
};
}  // namespace

std::vector<steady::Target> M1Model::targets() const {
  const Impl* m = impl_.get();
  auto irr = [](const Station& a, const Station& b, real g) {
    const real rho_m = 0.5 * (a.rho + b.rho);
    return (a.q_total() - b.q_total() - rho_m * g * (b.z - a.z)) / 1e3;  // kPa
  };
  // Stations in the order of the lists. Targets: steady-state.md s4.3 class C (targets.json, M1).
  const std::vector<TargetSpec> specs = {
      {"A9", {{"DC", 0}}, [](const std::vector<Station>& s, real) { return s[0].mdot; }, 20991.246900555558, 20991.246900555558},
      {"A11", {{"BYP", 0}, {"DC", 0}}, [](const std::vector<Station>& s, real) { return s[0].mdot / s[1].mdot; }, 0.03, 0.03},
      {"C1", {{"CL1A", 2}, {"DC", 1}}, [irr](const std::vector<Station>& s, real g) { return irr(s[0], s[1], g); },
       53.089631157396376, 53.089631157396376},
      {"C2", {{"DC", 1}, {"CORE", 1}}, [irr](const std::vector<Station>& s, real g) { return irr(s[0], s[1], g); },
       103.4213593975254, 103.4213593975254},
      {"C3", {{"CORE", 1}, {"CORE", 2}}, [irr](const std::vector<Station>& s, real g) { return irr(s[0], s[1], g); },
       137.20567013405037, 137.20567013405037},
      {"C4", {{"CORE", 2}, {"HL1", 1}}, [irr](const std::vector<Station>& s, real g) { return irr(s[0], s[1], g); },
       117.90034971317898, 117.90034971317898},
      {"A4", {{"CL1A", 0}, {"CL1B", 0}, {"CL2A", 0}, {"CL2B", 0}},
       [](const std::vector<Station>& s, real) { return 0.25 * (s[0].T + s[1].T + s[2].T + s[3].T); }, 563.7055555555556,
       60.0 * 5.0 / 9.0},
  };
  std::vector<steady::Target> out;
  for (const auto& sp : specs) {
    auto stations = [m, sp](std::span<const real> w) {
      std::vector<Station> st;
      for (const auto& r : sp.stations) {
        const std::size_t p = m->pipe(r.pipe);
        st.push_back(r.kind == 0 ? m->at_s(w, p, 0.5 * m->nw.pipes[p].length()) : m->at_end(w, p, r.kind == 2));
      }
      return st;
    };
    steady::Target t;
    t.id = sp.id;
    t.target = sp.target;
    t.scale = sp.scale;
    t.value = [stations, sp, m](std::span<const real> w, std::span<const real>) { return sp.f(stations(w), m->g); };
    t.gradient = [stations, sp, m](std::span<const real> w, std::span<const real>, std::span<real> dw, std::span<real>) {
      std::vector<real> x(w.begin(), w.end());
      const std::size_t bs = Sys::bs;
      for (const auto& r : sp.stations) {
        const std::size_t p = m->pipe(r.pipe);
        const auto& br = m->nw.pipes[p].mesh.breaks;
        std::size_t e = 0;
        if (r.kind == 0) {
          const real s = 0.5 * m->nw.pipes[p].length();
          while (e + 2 < br.size() && s > br[e + 1]) ++e;
        } else if (r.kind == 2) {
          e = m->nw.pipes[p].num_elements() - 1;
        }
        const std::size_t o = m->sys->pipe_offset(p) + e * bs;
        real big = 0;
        for (std::size_t i = 0; i < bs; ++i) big = std::max(big, std::abs(w[o + i]));
        for (std::size_t i = 0; i < bs; ++i) {
          if (dw[o + i] != 0) continue;  // element already done (a pipe read twice)
          const real h = 1e-6 * std::max(std::abs(w[o + i]), 1e-3 * big);
          if (!(h > 0)) continue;
          x[o + i] = w[o + i] + h;
          const real fp = sp.f(stations(x), m->g);
          x[o + i] = w[o + i] - h;
          const real fm = sp.f(stations(x), m->g);
          x[o + i] = w[o + i];
          dw[o + i] = (fp - fm) / (2 * h);
        }
      }
    };
    out.push_back(std::move(t));
  }
  return out;
}

steady::CalibrationReport M1Model::calibrate(solver::Context& ctx, std::vector<real>& w, const std::vector<real>& theta) {
  steady::SteadyDriver drv(ctx, *impl_->sys, {}, parameters(theta), targets());
  auto rep = drv.calibrate(w);
  return rep;
}

steady::NetworkCertificate M1Model::certify(solver::Context& ctx, std::vector<real>& w,
                                            const std::vector<real>& theta) {
  return impl_->sys->certify(ctx, w, {}, parameters(theta));
}

std::vector<RankEvidence> M1Model::rank(solver::Context& ctx, const std::vector<real>& w,
                                        const std::vector<real>& theta, bool as_drawn) {
  std::vector<RankEvidence> out;
  {
    steady::SteadyDriver drv(ctx, *impl_->sys, {}, parameters(theta));
    RankEvidence e;
    e.what = "solved system (SURGE and UHP/UH energy rows replaced, ADR 0070 s3)";
    e.dimension = static_cast<std::size_t>(impl_->sys->size());
    e.report = drv.rank_check(w);
    out.push_back(std::move(e));
  }
  if (as_drawn) {
    steady::NetworkSteadyOptions plain = impl_->sys->options();
    plain.stagnant.clear();
    const Sys unmodified(*impl_->net, std::move(plain));
    steady::SteadyDriver drv(ctx, unmodified, {}, parameters(theta));
    RankEvidence e;
    e.what = "system as drawn (unmodified residual, no declared branch)";
    e.dimension = static_cast<std::size_t>(unmodified.size());
    e.report = drv.rank_check(w);
    out.push_back(std::move(e));
  }
  return out;
}

Station M1Model::station(const std::vector<real>& w, const std::string& pipe, real s) const {
  return impl_->at_s(w, impl_->pipe(pipe), s);
}
Station M1Model::station_end(const std::vector<real>& w, const std::string& pipe, bool at_end) const {
  return impl_->at_end(w, impl_->pipe(pipe), at_end);
}

std::vector<std::pair<std::string, real>> M1Model::pipe_max_velocity(const std::vector<real>& w) const {
  std::vector<std::pair<std::string, real>> out;
  const auto& x = cheb::cgl_nodes<N>();
  for (std::size_t p = 0; p < impl_->nw.pipes.size(); ++p) {
    real m = 0;
    for (std::size_t e = 0; e < impl_->nw.pipes[p].num_elements(); ++e)
      for (std::size_t j = 0; j <= N; ++j) m = std::max(m, std::abs(impl_->at(w, p, e, x[j]).u));
    out.emplace_back(impl_->nw.pipes[p].name, m);
  }
  return out;
}

std::string M1Model::eos_description() const {
  if (impl_->table.closed_form())
    return "closed-form stand-in EOS (stiffened gas with a temperature, water.hpp): TOPOLOGY EVIDENCE, NOT GATE EVIDENCE";
  const auto& t = impl_->table.file();
  std::string s = "trial EOS: candidate (B) of table format v1, data/eos/if97_surrogate_B.txt";
  const auto it = t.meta.find("sha256");
  if (it != t.meta.end()) s += ", sha256 " + it->second;
  return s;
}

std::string M1Model::layout_report() const {
  std::ostringstream o;
  for (std::size_t p = 0; p < impl_->nw.pipes.size(); ++p)
    o << impl_->nw.pipes[p].name << ": offset " << impl_->sys->pipe_offset(p) << ", "
      << impl_->nw.pipes[p].num_elements() << " elements\n";
  return o.str();
}

std::string M1Model::budget_report(const std::vector<real>& w) const {
  std::string out;
  char b[400];
  for (std::size_t p = 0; p < impl_->nw.pipes.size(); ++p) {
    const auto& pp = impl_->nw.pipes[p];
    const Station st[3] = {impl_->at_end(w, p, false), impl_->at_s(w, p, 0.5 * pp.length()), impl_->at_end(w, p, true)};
    for (int k = 0; k < 3; ++k) {
      std::snprintf(b, sizeof b, "BUD %-7s %-5s s %8.3f z %8.3f p %.1f rho %.3f u %9.4f T %.3f ptot %.1f A %.5f\n", pp.name.c_str(),
                    k == 0 ? "start" : (k == 1 ? "mid" : "end"), st[k].s, st[k].z, st[k].p, st[k].rho, st[k].u, st[k].T,
                    st[k].q_total(), st[k].A);
      out += b;
    }
  }
  return out;
}

std::string M1Model::state_report(const std::vector<real>& w) const {
  std::ostringstream o;
  char b[256];
  for (const auto& [name, u] : pipe_max_velocity(w)) {
    const std::size_t p = impl_->pipe(name);
    const Station a = impl_->at_end(w, p, false), z = impl_->at_end(w, p, true);
    std::snprintf(b, sizeof b, "  %-7s max|u| %10.4e m/s  start p %.6e Pa T %8.3f K mdot %10.3f | end p %.6e Pa T %8.3f K mdot %10.3f\n",
                  name.c_str(), u, a.p, a.T, a.mdot, z.p, z.T, z.mdot);
    o << b;
  }
  return o.str();
}

std::vector<std::pair<std::string, real>> M1Model::quantities(const std::vector<real>& w,
                                                              const std::vector<real>& theta) const {
  const Impl& m = *impl_;
  std::vector<std::pair<std::string, real>> q;
  auto add = [&](const char* id, real v) { q.emplace_back(id, v); };
  auto mid = [&](const char* pipe) {
    const std::size_t p = m.pipe(pipe);
    return m.at_s(w, p, 0.5 * m.nw.pipes[p].length());
  };
  const Station hl = mid("HL1"), cl = mid("CL1A"), dc = mid("DC"), core = mid("CORE"), byp = mid("BYP"),
                tb1 = mid("TUBES1"), tb2 = mid("TUBES2");
  const Station core_in = m.at_end(w, m.p_core, false), core_out = m.at_end(w, m.p_core, true);
  const Station sl_end = m.at_end(w, m.pipe("SL1A"), true), cl_start = m.at_end(w, m.pipe("CL1A"), false);
  const Station tb_in = m.at_end(w, m.pipe("TUBES1"), false), tb_out = m.at_end(w, m.pipe("TUBES1"), true);
  // A4: mean of the four cold-leg mid temperatures; A5: hot leg mid (ADR 0071 s5).
  real T4 = 0;
  for (const char* c : {"CL1A", "CL1B", "CL2A", "CL2B"}) T4 += mid(c).T / 4;
  const real T5 = hl.T;
  add("A4", T4);
  add("A5", T5);
  add("A6", 0.5 * (T4 + T5));
  add("A7", core_out.T);
  add("A8", core_out.h - core_in.h);
  add("A9", dc.mdot);
  add("A10", dc.mdot / dc.rho);
  add("A11", byp.mdot / dc.mdot);
  add("A12", core.mdot);
  add("A13", core_in.mdot / core_in.rho);
  add("A14", hl.mdot);
  add("A15", cl.mdot);
  add("A16", core.mdot / core.A);
  add("A17", core.u);
  add("A18", 0.975 * P_core / m.plant.number("core.heat_transfer_area"));
  add("A19", 0.975 * P_core / (m.plant.number("core.fuel_rod_locations") * m.plant.number("core.active_length")));
  add("B2.T", tb1.T);
  add("B7.T", tb2.T);
  add("B2.w", tb1.mdot);
  add("B7.w", tb2.mdot);
  add("B2.Q", tb1.mdot / tb1.rho);
  add("B7.Q", tb2.mdot / tb2.rho);
  add("B3.T", sl_end.T);
  add("B3.w", sl_end.mdot);
  add("B3.Q", sl_end.mdot / sl_end.rho);
  add("B4.T", cl_start.T);
  add("B4.w", cl_start.mdot);
  add("B4.Q", cl_start.mdot / cl_start.rho);
  add("B4.p", cl_start.p);
  add("B6.p", hl.p);
  add("B6.T", T5);
  add("B6.w", hl.mdot);
  add("B6.Q", hl.mdot / hl.rho);
  add("B5.w", dc.mdot);
  add("B5.p", core.p);
  add("B5.T", core.T);
  add("B5.Q", dc.mdot / core.rho);  // vessel flow at the vessel midpoint (core mid), as B5.T and B5.p
  add("B2.p", tb1.p);
  add("B7.p", tb2.p);
  add("B3.p", sl_end.p);
  add("F2.in", tb_in.T);
  add("F2.out", tb_out.T);
  add("F3", tb1.mdot);
  add("F1", tb1.mdot * (tb_in.h - tb_out.h));
  // Irrecoverable losses (ADR 0071 s2): total-pressure drop minus the hydrostatic head between
  // the stations of each segment, with p + rho u^2/2 and the mean density of the stations.
  auto irr = [&](const Station& a, const Station& b) {
    const real rho_m = 0.5 * (a.rho + b.rho);
    return a.q_total() - b.q_total() - rho_m * m.g * (b.z - a.z);
  };
  const Station cl_end = m.at_end(w, m.pipe("CL1A"), true), dc_in = m.at_end(w, m.pipe("DC"), false),
                dc_out = m.at_end(w, m.pipe("DC"), true), hl_in = m.at_end(w, m.pipe("HL1"), false);
  const real c1 = irr(cl_end, dc_in), c2 = irr(dc_in, core_in), c3 = irr(core_in, core_out), c4 = irr(core_out, hl_in);
  (void)dc_out;
  add("C1", c1);
  add("C2", c2);
  add("C3", c3);
  add("C4", c4);
  add("C5", c1 + c2 + c3 + c4);
  (void)theta;
  // Units of the results file: the si_unit of each quantity in targets.json.
  for (auto& [id, v] : q) {
    if (id == "A8" || id == "A18" || id == "A19" || id[0] == 'C') v /= 1e3;  // kJ/kg, kW/m2, kW/m, kPa
    else if (id.size() > 2 && id[0] == 'B' && id.substr(2) == ".p") v /= 1e6;  // MPa
    else if (id == "F1") v /= 1e6;                                             // MW
  }
  return q;
}

}  // namespace stdg::apr1400
