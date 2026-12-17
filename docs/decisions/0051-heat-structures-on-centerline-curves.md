# 0051. Heat structures on Chebyshev centerline curves: own axial mesh, exact axial transfer to the fluid

Status: Accepted

Source: user requirement of 2026-12-17 ("Heat structure is 1D axis symmetric along the centerline. We re use the Chebyshev curves to make pipe, fuel pallets, cladding."); PR #118, issue #130

Summary: **A heat structure is defined on a `stdg::geom` centerline curve and owns its axial elements, degree and stations in the arc length of that curve.** The curve is the object of a pipe (`on <pipe>`) or a curve of its own. A wetted surface is attached to a fluid channel by a piecewise affine arc-length map. Every channel element boundary inside an attachment is a structure element boundary, and attachment ends are channel element boundaries. The surface closure is evaluated once per structure station: its fluid inputs are the fluid series evaluated at the station, and the heat flow goes to the fluid by the exact L² projection of the station interpolant, both operators of `stdg::cheb`. Per fluid element and padded time node the integral of the fluid source equals the sum of the station heat flows to rounding. An attachment with the same boundaries and degree is `coincident`: no operator is applied and the code path is that of PR #118. Several attachments per surface and per channel add. Layer radii are Chebyshev laws of arc length; a constant stack shares one set of radial operators. ADR 0051.

## Context

- ADR 0007 defines pipes by Chebyshev centerline curves. ADR 0008 defines a heat structure as 1D axisymmetric radial conduction "at each centerline station" and does not say whose stations these are.
- T5 §9 "Station placement" recommends one wall per fluid collocation node, including the duplicated face nodes, and marks this as not tested. T5 §8 normalises the axial power shape in the fluid's quadrature.
- PR #118 (`stdg::heat`) follows T5: the stations are the nodes of the fluid, their measures come from `FluidPort::station_length`, and `docs/heat.md` says "The fluid owns the numbering". `stdg::heat` does not refer to `stdg::geom`. A structure can therefore not exist without a fluid, cannot have another resolution than its fluid, and a structure wetted by two channels (steam generator tube, T5 geometry G4) needs both channels to have the same nodes.
- The user requires that one primitive, the centerline curve, defines every axially extended object: pipes, fuel rods (pellet, gap, cladding), pipe walls and other heat structures.
- The solver is for a real-time simulator. A parallel ruling fixes the speed and robustness rules; this record keeps the common case free of added work.
- Facts used below:
  - a fluid element is an interval of arc length, and its reference coordinate is affine in arc length (`geom::map_to_mesh`);
  - all pipes of a network have one degree N, and the time degree is tied to the slab (docs/jct.md on `claude/wp-jct`);
  - `multiplicity n` on a pipe means that one path is solved and counted n times at the nodes (same document);
  - there is no axial conduction (ADR 0008), so the walls of two stations do not interact and a wall can be eliminated station by station (T5 Prop. 9.2).

### Evidence

`docs/decisions/evidence/0051_axial_transfer.py` (numpy, exact Chebyshev integrals, no quadrature rule). Output of the run for this record:

**E1. Restriction is exact.** The matrix that takes the coefficients of a series on [−1, 1] to those of its restriction to [a, b] reproduces random series to 1.1·10⁻¹⁵, 2.4·10⁻¹⁵, 4.1·10⁻¹⁵ for N = 4, 8, 12.

**E2. The projection conserves.** Random station values on 2, 3 and 4 nested structure elements of degree N_w = 2, 6, 1 inside a fluid element of degree N_f = 4, 4, 6: the integral of the projected source minus the sum of the station heat flows is −1.9·10⁻¹⁶, 1.1·10⁻¹⁶, −1.1·10⁻¹⁶ relative; all moments against T_0..T_{N_f} agree to 3.3·10⁻¹⁶.

**E3. Coincident is the identity.** With one structure element equal to the fluid element and N_w = N_f = 2, 4, 8 the projection equals the map from nodal values to coefficients to 3.2·10⁻¹⁶.

**E4.** The station measures (integrals of the CGL cardinal functions) sum to the element length exactly for N = 1, 2, 4, 8.

**E5. A structure element across a fluid face.** Fluid temperature 0 left and 1 right of a face, wall at 2, q = T_w − T_f. One structure element over both fluid elements delivers 2.083 and 1.583 (N_w = 2), 2.054 and 1.346 (N_w = 4), 2.024 and 1.173 (N_w = 8) instead of 2 and 1, and its interpolant leaves the range [1, 2] of the station values (up to 2.14, down to 0.87). With the face as a structure boundary the values are 2 and 1.

## Decision

### 1. The structure owns a curve and an axial mesh

1. Every heat structure refers to one `geom::Centerline` and an interval [s₀, s₁] of its arc length. The curve is either
   - the curve object of a pipe (the same object, not a second fit), or
   - a curve of its own, fitted from points with the same statements and options as a pipe.
2. The structure owns its axial partition, its axial degree N_w ≥ 1 and its stations. They are defined in the arc length of its curve.
3. The stations are the CGL nodes of every axial element, including the duplicated nodes at element boundaries (T5 §9 is kept in this respect). The measure of station j of element k is ℓ_{k,j} = (h_k/2)∫ℓ_j dξ, the integral of the CGL cardinal function, computed in `stdg::cheb`. Stations are numbered by the structure, element by element, ascending in s.
4. Every axial integral of the structure uses these measures: the wall energy 2π Σ ℓ E, the heat flow Σ ℓ P_s q″, the normalisation of the axial power shape (Σ ℓ ψ = 1 over the structure) and the weights of the Doppler functional. T5 §8 and §9 are amended accordingly.
5. The axial power shape is a Chebyshev law of the structure's arc length. The fraction deposited directly in the coolant uses the same shape and reaches the fluid through the projection of §2, so the total power is exact.
6. There is still no axial conduction. An axial element of a structure only groups stations for interpolation and integration.

### 2. Attachment and transfer

**Attachment.** A wetted surface of a structure is attached to a fluid channel by one or more attachments. An attachment has: the surface (inner or outer), the channel, a piece [a, b] of the structure's arc length, its image [c, d] on the channel's arc length under an affine map φ (increasing or decreasing; |φ′| need not be 1), a perimeter fraction f, and a closure.

- If the structure is `on` the pipe it is attached to, φ is the identity.
- Only affine maps are allowed. An affine map keeps polynomials polynomial, which is what makes the transfer exact. A non-affine map is rejected.
- The builder reports the largest distance between a station and its image point; a large value is a warning, as for junction gaps.

**Nesting rule.** Inside an attachment, every element boundary of the channel is (after φ⁻¹) an element boundary of the structure, and the two ends of the attachment are element boundaries of the channel. The builder creates both sets of boundaries; the user does not list them. A structure element therefore lies in exactly one element of each channel it is attached to. The structure may have more elements than the channel and any degree.

Reasons: the fluid state jumps at element faces, and an interpolant across a jump is wrong at first order and overshoots (E5); with nesting, the source of a fluid element depends on that element's own state only, so the fluid keeps its element-local Jacobian blocks and the per-pipe block structure.

**Where the closure is evaluated.** At the structure's stations, once per station and padded time node, and the value is used in both residuals (T5 Prop. 9.1, ADR 0032 §8).

- *Fluid to wall:* the closure inputs at a station are the fluid series of the containing element evaluated at the image point of the station. This is exact evaluation of a Chebyshev series (operator 𝓔). The D19 status of the evaluation is returned with the values and handled as for any closure input; nothing is clipped.
- *Wall to fluid:* with q′ = (M_w/M_c) f P_s q″ at the stations (M_w, M_c the multiplicities of structure and channel, P_s = 2π r_s), the source of fluid element K is the series Q_K ∈ P_N(K) with

  ∫_K Q_K v ds = Σ_{k ⊂ K} ∫_k I_k[q′] (v∘φ) ds_w for all v ∈ P_N(K),

  where I_k is the CGL interpolant on structure element k (operator 𝓟, the unweighted L² projection of the station interpolant). The integrands are polynomials of degree N_w + N and are integrated in closed form.
- The wall temperature is not transferred for the residual. Where it is wanted on the fluid mesh (outputs, diagnostics), it is the interpolant I_k evaluated there.
- In an element in the subcell fallback (D25) the inputs are the average of the subcell that contains the station, and the source is distributed to the subcells by the exact subcell integrals of the same interpolant. The identity below holds per subcell.

**Operators in `stdg::cheb`.** A new header provides, for runtime degrees: the restriction of a series to a sub-interval, the evaluation matrix at the CGL nodes of a sub-interval (𝓔), and the projection blocks (𝓟) built from the restriction and the exact Gram matrices. No transfer matrix, quadrature rule or basis conversion is written in `stdg::heat` or in the fluid (D15). All matrices are built once when the network is built; the geometry does not change in time.

**Conservation identity.** For every attachment, every fluid element K and every padded time node τ_q:

∫_K Q_K(s, τ_q) ds = (M_w/M_c) Σ_{k ⊂ K} Σ_{j=0}^{N_w} ℓ_{k,j} f P_s(s_{k,j}) q″(s_{k,j}, τ_q),

to rounding (v = 1 above, and ∫ I_k g = Σ_j ℓ_{k,j} g_j). The right side, times M_c and summed over K and over the attachments of a surface, is the heat flow that the wall residuals of the M_w structures lose through that surface. The transfer acts in space only and commutes with the time projection Π_N, so the slab statement of T5 Prop. 9.1 with padded nodes holds unchanged: wall plus fluid enthalpy changes by the boundary and volume inputs only. The identity is asserted in tests with a round-off bound of the form γ_n times the magnitude of the sum (D17), not with a chosen tolerance.

**Fast path.** An attachment is `coincident` if φ is the identity or a reflection of the same length, the structure's element boundaries in the attachment are those of the channel, and N_w = N. Then 𝓔 selects nodal values, 𝓟 is the map from nodal values to coefficients that the fluid applies to any nodal source (E3), and the stations of the structure are the nodes of the fluid. This is decided from how the mesh was built (boundaries copied from the channel, same degree), not by comparing numbers with a tolerance. For a coincident attachment no transfer matrix is stored or applied, and the computation is the one of PR #118. A structure that is `on` a pipe and states no elements and no degree inherits both from the pipe and is coincident. The run report lists every attachment as `coincident` or `general`.

**General path.** The added work per residual is one product with a matrix of (N_w + 1) × (N + 1) entries per structure element and padded time node in each direction, without allocation. The Jacobian blocks follow from the chain rule through 𝓔 and 𝓟 and are exact; J v is exact in both paths. The wall block J_ww stays block diagonal by station in both paths.

### 3. Several channels, several structures

1. A structure may have any number of attachments: on its two surfaces (tube wall between primary and secondary, T5 G4), on consecutive pieces of its length, and on the same piece of one surface with perimeter fractions. On every station of a wetted surface the fractions sum to 1; a remainder must be given an explicit closure (adiabatic or Robin). The builder checks this.
2. With fractions, the wall receives Σ_a f_a q″_a, each term evaluated with the state of its own channel and the one surface temperature of the station. The conduction stays axisymmetric: the wall sees the perimeter average.
3. A channel may carry any number of attachments (rod and pipe wall of an annulus, T5 G5; several rod groups). Its source is the sum of the projected sources. The walls are eliminated independently and their Schur terms add (T5 §9).
4. The partition of a structure is the common refinement of the channel boundaries of all its attachments and of its own required boundaries (§4). For a structure between two channels both nesting rules apply. If the mapped boundaries of the two channels coincide, both attachments can be coincident; the model author controls this through the pipes' partitions.
5. The sum of (M_w/M_c) f P_s over the attachments of a channel is reported next to the channel's wetted perimeter 4A/D_h. A heated perimeter larger than the wetted one is a warning. It is not enforced, since D_h also counts unheated walls.
6. ADR 0023 is unchanged: the APR1400 fuel rods are attached to the core channel only and nothing is deposited in the bypass.

### 4. Radial geometry along the curve

1. Each radius of the layer stack (inner radius, the outer radius of each layer, both radii of a gap) is a law of the structure's arc length in the value syntax of the pipe area: `const`, `linear`, `cheb`, `piece`.
2. The topology of the stack is constant along a structure: number and order of layers, materials, radial elements and degrees, gaps. A change of topology is a new structure.
3. Edges of `piece` laws are required axial element boundaries of the structure. A jump of a radius is allowed only there.
4. At build time the builder checks 0 ≤ r_inner and the strict ordering of the radii on the whole interval by the exact minimum decision for Chebyshev series, and reports max |dr/ds| per radius from the exact derivative. The radial model neglects terms of order (dr/ds)²; the number is reported so that the user can judge it. No limit is built in (D16).
5. Each station takes its radii from the laws at its own s. If all laws are `const`, one set of radial operators (mass, stiffness, Gram, traces) is shared by all stations; this is the fast path. Otherwise the operators are built per station once, at build time. Run-time work per station is the same in both cases.
6. The wetted perimeter of an attachment is 2π r_s(s) of the structure. For a circular pipe wetted on the inside, π r_inner² is compared with the pipe area and a difference is reported.

### 5. Consequences for the open work

**PR #118 (WP-HS).** Two changes before merge; it is already in a fix round and `stdg::heat` is still a new module (R1). After the merge the same change would be R2.

- (a) The structure owns its stations. A small value type of `stdg::heat` holds the curve (`geom::Centerline`), the interval, the element boundaries in arc length, the degree, and the station positions and measures of §1.3. `HeatStructure` is constructed with it and takes the number of stations and their measures from it. `FluidPort::station_length` is removed. A port reports its number of stations only so that a mismatch is a contract violation. Stand-alone tests use a straight curve.
- (b) `docs/heat.md` "Stations": the stations belong to the structure; in this PR every attachment is coincident; "The fluid owns the numbering" is removed. `test_heat_coupled` asserts that the structure's measures equal the fluid's weights to rounding.
- Nothing else of this record is a condition for merging #118: no transfer operators, no attachments, no multiplicity, no varying stack, no net format.

**Issue #130 (WP-HSI).** Added to its scope:

1. The `stdg::cheb` transfer header with its tests, as its own pull request first (D41 §5): exactness on polynomials, the conservation identity, the identity for (a, b) = (−1, 1) and equal degrees.
2. Attachments as in §2 and §3, with multiplicities and fractions; the builder checks; the `coincident`/`general` report.
3. `FluidPort`: evaluation at a point of an element for the general path; the station index remains for the coincident path. The source hook of ADR 0032 §11 receives the series Q_K per element and padded time node.
4. Exact Jacobian blocks through 𝓔 and 𝓟, checked against a complex step.
5. Station preconditioner: exact wall elimination per station in both paths. With two channels the cross term S_AB is included where the attachments pair the elements one to one and otherwise left to the Krylov iteration; J v is exact in all cases.
6. Acceptance, in addition to the issue text:
   - the conservation identity per fluid element and in total, for a coincident case, a nested case with N_w ≠ N and more structure elements, two structures on one channel, and one structure between two channels with different partitions;
   - the general operators applied to a coincident configuration give the result of the fast path to rounding;
   - a manufactured heated pipe: order under refinement of the structure's axial mesh, two-sided verdict;
   - time per residual of the coincident and the general path, and iteration counts, reported and not asserted; no allocation per residual.
7. The data layout allows per-station radial operators (§4.5). Laws other than `const` may follow in a later pull request; no APR1400 structure needs them.

**Net format (`docs/net-format.md`, #68).** The format stays `stdg-net 1`; the block is an addition. Structures have their own name space.

```
structure <name>
  on <pipe> [<s0> <s1>]       # the pipe's curve object; default: the whole pipe
  point x y z                 # or: its own curve, with corner, break_at, fit_tol as in a pipe
  multiplicity <n>            # identical parallel structures, default 1
  degree <N>                  # axial degree; default: inherited from the pipe (with `on`)
  elements <n> | h_max <m>    # default: the required boundaries only
  r_inner <law>               # law = const | linear | cheb | piece, as for `area`; 0: solid rod
  layer <material> r_out=<law> [elements=<n>] [degree=<N>]
  gap r_out=<law> ...         # between two layers; conductance inputs
  power ...                   # deposited fractions, radial shapes, axial shape <law>
  surface inner|outer
    attach <pipe> [<a> <b> to <c> <d>] [fraction=<f>] closure=<name> ...
    robin h=<series> T=<series>
    adiabatic
endstructure
```

- Exactly one of `on` and `point` is given. With `on`, an `attach` to the same pipe needs no interval.
- Required axial boundaries: mapped element boundaries of every attached pipe, attachment ends, edges of `piece` laws. Attachment ends are added to the required boundaries of the pipe, like area piece edges.
- The tokens after `gap`, `power` and `closure=` are fixed by the WP-HSI design brief; this record fixes the binding to the curve, the laws and the attachments.
- The built network lists, per structure: curve, interval, elements, degree, stations, attachments with their kind, and the reports of §3.5 and §4.4.

**Issue #89 (WP-S1).**

- Fuel: one structure `on CORE` over the heated interval, multiplicity equal to the number of fuel rods (WP-DATA), pellet, gap and cladding as layers with `const` radii, no `degree` and no `elements`, so that it is coincident. The ends of the heated interval become element boundaries of CORE.
- The axial power shape is a law on the structure, normalised in the structure's measures; 97.5 % through the rod surface and 2.5 % directly to CORE through the same projection (ADR 0023).
- Steam generator tube wall: one structure per generator `on TUBES1` / `on TUBES2` over the heated length (ADR 0023 §8), multiplicity equal to that of the pipe, inner surface attached to the pipe, outer surface `robin` with the imposed secondary side. Coincident.
- The bypass has no structure.
- This record does not answer items B1 and B2 of the design brief on #89 (one-way rod, series resistance for the tube wall at M1). Whatever is ruled there, the structures are declared as above.

## Alternatives considered

- **Stations borrowed from the fluid (PR #118 as it is).** Rejected: it contradicts the requirement, forces two channels of one tube wall to have the same nodes, and ties the cost of a wall to the degree of the fluid.
- **Free partitions with a mortar projection across fluid faces.** Rejected: E5; and the source of a fluid element would depend on the state of other elements, which widens the block structure of the pipe.
- **Interpolate the wall temperature to the fluid nodes and evaluate the closure there, then project the flux back to the stations.** Rejected: the flux of a station would depend on the temperatures of all stations of its axial element, so J_ww would no longer be block diagonal by station and the station elimination of T5 Prop. 9.2 would act on blocks N_w + 1 times larger; and the closure would be evaluated at interpolated wall temperatures that no station has. In a coincident attachment the two choices are the same.
- **Fluid load by the station rule, Σ_j ℓ_j q′_j v(s_j).** Conservative as well, and it makes a linear coupling term exactly symmetric. Not adopted: it is a quadrature of a product, where D15 prescribes the interpolant and exact integration, and it differs from what the fluid does with a nodal source in the coincident case. To be revisited if a coupled stability test shows a defect of the adopted form.
- **General (Chebyshev) maps between the curves.** Rejected: the pulled-back fluid basis is no longer polynomial and the transfer is not exact. Piecewise affine maps cover a rod in a channel, counter-current flow and the two legs of a U-tube on a riser.
- **A layer stack that may change topology along a structure.** Rejected: two structures on consecutive intervals do the same with no new rule.
- **Detect coincidence by comparing boundaries with a tolerance.** Rejected: it needs a chosen number (D16) and can switch paths between runs.

## Consequences

- ADR 0008 is completed, not changed: "each centerline station" means a station of the structure's own axial mesh on its own curve.
- T5 is amended by the theory track: §8 (normalisation in the structure's measures), §9 "Station placement" (stations of the structure; nesting rule), Prop. 9.1 (with the projection 𝓟 in space), and a check script for the transfer operators.
- `stdg::heat` depends on `stdg::geom`.
- A structure can be built and tested without a fluid.
- A wall can be given fewer stations than the fluid has nodes (N_w < N). Whether the real-time model uses this is for the parallel ruling and the model authors; this record only makes it possible.
- A model that keeps the defaults has only coincident attachments and pays nothing for this record at run time.
