# 0039. Point kinetics: which slab-end values the sign test enforces, and the hand-over from a prescribed to a solved amplitude

Status: Accepted

Decision authority ruling under D20 on two points that PR #115 (L2b-PK, issue #57) left open after its review: the exception of the slab-end sign test for a prescribed amplitude, and the τ-relative interior test of T4 §5.6, which `docs/kinetics.md` lists as an open D16 conflict.

## Context

After the review of PR #115 (finding B1: a negative amplitude accepted at a −15β scram) `PointKineticsMarch` applies an exact sign test to the slab-end values and halves a slab that fails it, at most five times. With a prescribed amplitude n(t) (T4 Prop. 4.1(3); used for irradiation and cooling histories of the poisons and of the decay heat) the test covers the poisons only. The pull request names two alternatives: keep that exception and document it, or test every variable in both modes and let the tests switch the test off. It also notes that precursors which end a prescribed phase negative are carried into a following solved phase, and that this case is not tested.

### Evidence

**E1. The code** (`include/stdg/kinetics/march.hpp` at `c32a2b9`). The test runs over the core variables (n, the precursors d_i, the poisons) and starts behind the precursors when the amplitude is prescribed. The decay-heat groups and the actinide chain are not tested in either mode. The interior of every core variable and of the total decay power is enclosed with `cheb::bernstein_bounds` and reported per slab. `set_state` and the first slab of a phase apply no test to the start state.

**E2. T4 Prop. 5.10** (merged chapter): for u′ = zu with z < 0 the slab-end value is R_N(z) times the start value; for odd N the numerator has a negative real zero (−3 for N = 1, −5.648 for N = 3) and R_N is negative beyond it, with minimum −0.098 for N = 1; for even N ≤ 8 there is none, but the interior goes negative. Checked here for N = 1 and 2: the numerators of the subdiagonal Padé approximants are 1 + z/3 and 1 + 2z/5 + z²/20, the second with discriminant −0.04.

**E3. T4 §5.6, remedy 1** specifies the test for n, the precursors, the poisons and the total decay power, not for single decay-heat groups, and with a relative tolerance τ = 10⁻³ on the interior minimum. Its reason for the total: with N = 1 a sign test on each fast group flags 48 of 60 cooling slabs and drives the slab size to about 0.3 s over a 10⁸ s cooldown, while a test on the total flags none.

**E4. What reads what.** With a solved amplitude the precursors feed the n row. With a prescribed amplitude the n row is replaced, and the precursors are read by no other row: the poisons and the decay heat are driven by n. The fastest group of a six-group set has λ of about 3 s⁻¹, so λh > 3 for every slab longer than one second, and five halvings reach h/32.

**E5. The tests of PR #115** with a prescribed amplitude use cooling slabs of minutes to hours (xenon after shutdown, decay heat to 8.6 × 10⁸ s) and pass with the exception. Under a test on all variables the N = 1 cases would end after five halvings with a failure, or would have to switch the default off.

**E6. D16 and D19.** A computed value that is negative where the model requires a non-negative one is an exact condition. D19 treats inadmissible initial and boundary data as an input error.

## Decision

### 1. The rule

**The slab-end sign test is enforced on a value if and only if something reads it:** another row of the slab residual in the current mode, or a coupled component through the exported power or the feedback. A value that nothing reads is reported and not enforced.

| Value at the slab end | Solved amplitude | Prescribed amplitude |
|---|---|---|
| n | enforced | input, not tested |
| precursors d_i | enforced | **reported** |
| poisons | enforced | enforced |
| total decay power Σ h_j | enforced | enforced |
| single decay-heat groups, actinide chain | reported | reported |

- **The exception of PR #115 is kept.** It is the rule, applied to the precursors in the prescribed mode (E4).
- **The total decay power is added to the enforced values in both modes.** It is the quantity that leaves the module as a heat source, T4 §5.6 lists it (E3), and finding B1 was about negative power going downstream. If this test rejects a slab in the existing tests of PR #115, the case is reported to the decision authority with its figures; the test is not switched off.
- Enforced means the exact test and the halving of PR #115, unchanged: no tolerance, at most five halvings, then a failure that names the variable, the time and the slab size.
- Reported means: per slab, the number of precursor groups with a negative slab-end value and the most negative value relative to the D17 magnitude of its variable, in `SlabRecord`.

### 2. Hand-over to a solved amplitude

- **The start state of every slab with a solved amplitude is tested for sign** (n, the precursors, the poisons): the first slab after `set_state`, and the first slab after a prescribed phase.
- A negative value is an input error (E6). The march returns a failure that names the variable, its value and the time, and says that the state comes from a prescribed phase if it does. The slab is not solved and not halved: halving cannot repair a start value.
- **No repair is built in.** A negative precursor is not set to zero and not replaced by an equilibrium value; either would change the delayed-neutron source by an amount that has no derivation.
- For a history that ends in a solved phase the user keeps the prescribed phase admissible with one of two documented means:
  - `MarchOptions` gets an opt-in switch that enforces the precursors in the prescribed mode as well (default off). The slab size must then resolve the fastest group, as in the solved mode; the five halvings are not a substitute for that.
  - an even time degree for the cooling phase, which has no sign change of R_N on the negative axis (E2). This is a property of the scalar decay and not a guarantee for a time-dependent source, so the test of this section still applies.

### 3. The alternative "test everything, let the tests switch it off" is rejected

A default that the tests of the main use of the mode must disable is not tested, and at odd N it is not usable: the prescribed mode exists for long irradiation and cooling histories (E5), and D16 lets a test assert orders and identities, not work around a library default. `sign_halving = false` stays what its comment says: a way to show the raw DG slab in a test.

### 4. The interior test of T4 §5.6

- **The τ-relative rejection of the interior is not implemented.** τ = 10⁻³ is a chosen tolerance in a library default (D16). The interior enclosure stays a reported indicator: the smallest Bernstein lower bound relative to the maximum, per slab, with the variable.
- The slab-end values are what the next slab and the upwind feedback read; they are enforced by §1.
- The interior polynomial of the power is what a coupled component integrates against its test functions. For the scram of finding B1 it goes negative by 36 to 47 % of its maximum at N = 2 and 3 while the slab end is positive (review of PR #115). T4 §5.6 finds that this happens at slab sizes of a few prompt lifetimes, where the prompt layer is resolved with errors of 10 to 100 % of the quasi-static level. It is a discretization error of an under-resolved slab and is controlled by the slab size, not by a positivity threshold.
- A coupled case (L3 and later) reports the indicator next to its error. The question returns to the decision authority if a coupled gate case shows a negative heat source in a claimed quantity; an exact condition on what the coupled component reads would then be derived from that case.
- T4 §5.6 remedy 1 and §8 item 3 are amended by the theory track: the detection is the exact sign of the read values (this record); the Bernstein bound with τ is an indicator. The open D16 conflict in `docs/kinetics.md` is closed by this record.

### 5. Tests

1. Carry-over, refused: N = 1, prescribed cooling with λh > 3 for the fastest group until a precursor is negative, then a solved phase. The march returns the failure of §2.
2. Carry-over, admissible: the same history with the opt-in switch, and with N = 2. The solved phase runs, and its result is compared with a reference (matrix exponential or Gauss IRK, as in the other tests of the module).
3. A start state with a negative precursor given through `set_state` is refused.
4. The existing tests run with the defaults. None switches `sign_halving` off except those that show the raw slab.
5. The total decay power in the cooling tests: the enforced test rejects no slab (expected from E3); the count is printed.

## Alternatives considered

- **Test all variables in both modes; tests switch the test off.** Rejected (Decision 3).
- **No test on precursors in the prescribed mode, and nothing at the hand-over** (PR #115 as it stands). Rejected for the second half: a solved phase that starts from negative precursors either fails after five halvings with a message about a slab-end value, which hides the cause, or runs with a negative delayed source.
- **Clip negative precursors to zero at the hand-over.** Rejected (Decision 2). The exact value is positive and small, so zero is closer than the DG value; but the size of the change is not controlled and a silent repair hides an under-resolved phase.
- **Limit the slab size of the prescribed mode by λ_max h ≤ 3 for odd N.** Rejected as a default: it forces one-second slabs on a cooldown of 10⁸ s for values that nothing reads (E3, E4). It is what the opt-in switch does where the values are needed.
- **Evaluate the precursors of the prescribed mode in closed form.** Not adopted: n(t) is a general function, and a second evaluation path would have to be verified; the reported values are sufficient until a use for exact ones appears.
- **Enforce the sign of every decay-heat group.** Rejected with T4's own evidence (E3).
- **Keep τ = 10⁻³ as a declared input.** Not adopted: no case in the repository shows a consumer that needs it, and the slab-end values are covered exactly by Decision 1. It can return with the evidence named in Decision 4.

## Consequences

- PR #115 changes before merge, or in a follow-up that the lead opens before WP-KSS (#94) starts: the total decay power in the enforced set; the start-state test; the opt-in switch; the report fields; the tests of Decision 5; `docs/kinetics.md` and the header comment of `march.hpp` cite this record and drop "open D16 conflict" and "that case is not tested".
- WP-KSS (#94) initializes the kinetics at equilibrium (all values positive) and is not affected by Decision 2. A restart from a cooling history is.
- T4 is amended as in Decision 4, together with the erratum of issue #132.
- The step guard, its margin (issue #132) and the D17 magnitudes of the module (issue #133) are not decided here.
