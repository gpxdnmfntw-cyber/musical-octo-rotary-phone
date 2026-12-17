# Network input format `stdg-net 1` (WP L1-C, issue #45)

Plain text, one statement per line, `#` starts a comment, tokens are separated by white
space, keys are case sensitive. The first statement must be the header `stdg-net 1`; another
version is rejected (`unsupported format version N`). Names match `[A-Za-z_][A-Za-z0-9_.-]*`;
pipes, nodes and valves have separate name spaces. SI units throughout. Parsing collects all
syntax errors and reports them together as `source:line: message`; `build_network` reports
cross-reference and geometry errors the same way, using the line of the entity concerned.

```
stdg-net 1
gravity gx gy gz            # default 0 0 -9.80665
allow_disconnected          # permit several separate networks
```

## Pipes

```
pipe <name>
  point x y z               # >= 2 ordered points; the order defines the direction of s
  corner <i>                # interior point index (0-based) that is a tangent corner
  break_at <s>              # forced smooth break (e.g. straight run to circular bend)
  fit_tol <m>               # absolute fit tolerance, default 1e-6
  degree <N>                # element polynomial degree, 1..32, default 4
  elements <n> | h_max <m>  # total element count, or maximum element length; at most one;
                            # default: one element per segment (see below)
  roughness <m>             # absolute roughness, default 0
  dh <m>                    # constant hydraulic diameter; default sqrt(4 A/pi) (circular)
  multiplicity <n>          # n identical parallel paths (positive integer), default 1
  area const <A>
  area linear <A0> <A1>     # linear in s over the pipe
  area cheb <c0> <c1> ...   # sum c_k T_k(xi), xi in [-1,1] over the pipe
  area piece <s0> <s1|end> const|linear|cheb ...   # repeatable; pieces must tile [0, L]
endpipe
```

`multiplicity n` (n a positive integer; anything else is an input error) declares that the pipe stands for n identical parallel paths (for example
the tubes of a steam generator as one pipe): geometry and area are those of one path, and
solvers multiply the end fluxes of the pipe by n where it meets a node (`stdg::jct`,
[jct.md](jct.md)). `net::Pipe::multiplicity` carries it.

An `area` line without `piece` covers the whole pipe. Pieces may be discontinuous (sudden
area change); every piece edge, corner and centerline patch break is an element boundary
(`geom::aligned_breakpoints`), so area jumps sit on element faces. `elements n` distributes
the elements over the segments between required boundaries, equalising their length; it
must be at least the number of segments. Without `elements` and `h_max` every segment is one
element.

## Time series

A value written `<number>` is constant. Otherwise (no spaces):
`cheb(t0,t1,c0,c1,...)` Chebyshev series in t on [t0,t1]; `ramp(t0,t1,v0,v1)` linear;
`cgl(t0,t1,v0,v1,...,vN)` interpolant through values at the CGL times
`t0 + (t1-t0)(1-cos(pi j/N))/2`, ascending. End values are held outside [t0,t1].

## Valves

```
valve <name> open=<series> [k_open=<K>] [k_closed=<K>]
```
`open` is the area fraction, required to stay in [0,1]. A valve is attached to a pipe end
with `valve=<name>` on the connection; loss law (placeholder, closures are L1-E/L7):
`K(f) = k_open + (k_closed - k_open)(1-f)^2`.

## Nodes and connections

A connection is `<pipe>:start` or `<pipe>:end`; each pipe end belongs to exactly one
connection. Attributes after a connection token belong to that connection: `k=<K>` (both
directions), `k_in=<K>` (flow from the pipe into the node), `k_out=<K>`, `angle=<deg>`
(override of the geometric angle), `valve=<name>`. Attributes before the first connection
belong to the node.

| statement | connections | node attributes |
|---|---|---|
| `junction <name> [V=<m3>] [z=<m>] c1 c2 ...` | >= 2 | `V` (fluid volume of the junction, e.g. a tee's A D, taken from the adjoining pipes), `z` (as for volumes). `stdg::jct` models a junction as a volume node and rejects one without `V` |
| `volume <name> V=<m3> [z=<m>] c1 ...` | >= 1 | `V` (required), `z` (elevation of the centre; default mean of the pipe-end elevations) |
| `reservoir <name> p=<s> T=<s> c1` | 1 | prescribed total pressure and temperature |
| `massflow <name> mdot=<s> T=<s> c1` | 1 | mass flow into the pipe (positive: from the boundary into the pipe) and temperature |
| `wall <name> c1` | 1 | none (closed end) |
| `outflow <name> p=<s> T=<s> c1` | 1 | back pressure, backflow temperature (required) |
| `pump <name> [V=<m3>] [z=<m>] curves=<key> H_R=<m> Q_R=<m3/s> omega_R=<rad/s> rho_R=<kg/m3> tau_R=<N m>\|eta_R=<1> speed=<s> c_suction c_discharge` | 2 | homologous pump (issue #68 item 3, ADR 0068 §3): `curves` names the key of its homologous curves, which the run maps to the user's table (D30, ADR 0031 §1); rated head, flow, speed, density and torque (or the rated efficiency, `tau_R = rho_R g H_R Q_R / (eta_R omega_R)`), positive constants; prescribed shaft speed `speed`; `V`, `z` as below |
| `pump <name> [V=<m3>] [z=<m>] c_suction c_discharge dp=<s>` | 2 | placeholder, a test device (ADR 0065 §2): prescribed pressure rise; `V` (water volume of the pump), `z` (as for volumes). `stdg::jct` models a pump as a volume node and rejects one without `V` |

A pump has exactly one of `curves=` and `dp=`; the rated keys and `speed` belong to `curves=`
only. `net::Node::curves` carries the key; the rated data and the speed are in `params`.
The model is `stdg::pump` ([pump.md](pump.md), "The pump in the network").

Junction pipe ends should coincide; a gap is reported in `Network::warnings`, not rejected. A
junction with `V` is a volume node and, like volumes and pumps, may sit at an offset (no warning).

**Network degree as a run input.** `build_network(spec, BuildOptions{.degree = N})` (and
`load_network_file(path, opts)`) meshes every pipe at degree N and ignores the `degree` keys;
`Network::degree` is N and `Network::notes` lists each pipe whose key was ignored. A solver
that needs one degree per network (`stdg::jct`) rejects pipes that disagree when no network
degree is given, naming the two pipes.
Volumes and pumps may sit at an offset. No solver tolerances appear in the format (PLAN.md D16);
`fit_tol` is a geometry-fit input, and an unmet fit tolerance is also only a warning.

## The built network (`stdg::net::Network`)

- **Orientation.** Pipes keep the direction of their points. `Connection::outward_sign` is
  +1 at a pipe `end` and -1 at a pipe `start`: node balances are
  `sum_c outward_sign_c (A rho u)_c`. `axis_from_node` is the unit tangent pointing from the
  node into the pipe; `angle_deg` is the angle between this axis and that of slot 0 of the
  node (180 for a straight continuation, 90 for a perpendicular branch).
- **Numbering.** Pipes, nodes and valves keep the order of the description; connections are
  numbered node by node in slot order; elements are numbered pipe by pipe, ascending in s.
- **Element geometry** (`PipeMesh`). For each element, Chebyshev coefficients in
  `xi in [-1,1]` (degree N) of curvature, elevation (against `gravity`), `g.t`, area, `dA/ds`
  (exact derivative of the area law, interpolated) and hydraulic diameter; element-major,
  `[e*(N+1)+n]`.
- **Layout** (`make_layout`). Unknown vector of one slab:
  `[ pipe 0 | pipe 1 | ... | node 0 | node 1 | ... ]`. Each element is one contiguous block
  of `m (Nt+1) (N+1)` numbers, ordered `[variable][time degree][space degree]`; each pipe is
  one contiguous range (per-pipe block-Thomas), node unknowns (`fields * (Nt+1)` each) form
  the border of the bordered system, and `Layout::couplings` lists, per connection, the
  first/last element block of the pipe that the node unknowns couple to (T1 Remark 5.5(iii)).

## Examples

`docs/examples/net/`: `loop_pump.net` (loop with a pump placeholder, elbows with loss
coefficients, surge line into a pressurizer volume), `tjunction.net` (T-junction with a
throttling valve, boundary components), `pipe_volume.net` (piecewise area law with a sudden
expansion, a volume with a closed stub).

`app/apr1400/primary.net` is the first sketch of the APR1400 primary loop (two loops, four
pump placeholders, equivalent U-tube steam generators, surge line and pressurizer); its data and
provenance are in `app/apr1400/`.
