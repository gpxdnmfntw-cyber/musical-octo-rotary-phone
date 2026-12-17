# 0046. Steady state of a closed system: the level border, the magnitude of its multiplier, and the check on the multiplier

Status: Accepted

Source: issue #88 (decision requests on the border multiplier and the border column), PR #145

Summary: **The library takes any constant linear border pair; the D17 magnitude of the multiplier is the smallest, not the largest, ratio T_i/|b_i|.** The column b and the level row c′ are inputs of the case and constant for the life of a driver. For a closed single-phase loop the case default is a mass source in one declared element that carries momentum and total enthalpy, (1, u, H) on its T₀ coefficients at the declaration state, with the total mass as the level row. U_λ = min over the rows with b_i ≠ 0 of T^w_i/|b_i|, so the border raises no row magnitude by more than a factor two. At a certified state λ is checked against its round-off bound; above it the state is `not_certified`. Not the design of M1 or M2. ADR 0046.

## Context

- T8 (PR #123) Prop. 3.1: a closed system has c^T G ≡ 0 for the mass functional c, so J is singular at every state. Prop. 3.2 (proved): the system G(w) + bλ = 0, c′w = level is regular iff l^T b ≠ 0 and c′n ≠ 0, and every solution has λ = 0. Remark 3.3: the source must add fluid with its enthalpy; a source in the mass equation alone left the bordered matrix singular at rest in the toy (observed, not in the check scripts).
- D17 needs a magnitude U > 0 for every unknown. λ is zero at the root and has none of its own.
- PR #145 at `1cd1d7f` implements U_λ = max_i T^w_i/|b_i| over the rows with b_i ≠ 0 (T^w = |J|U_w, the field row magnitudes) and asks whether this or a declared input is right. Its loop case uses the constant column (1, 0, H₀) in element 0 and the total mass as level row; `Border` holds two constant vectors and the level. Reported: λ ≈ 1e-17 at the certified loop, below the bound the test computes.
- Where U_λ acts. The exact Newton iterates and the root do not depend on the scaling (D17). U_λ enters `u_scale` (step test, which never certifies, D24 §1), the pseudo-mass (path) and, through T_i = T^w_i + |b_i|U_λ, the row magnitudes of the rows on the column. T decides the floor of `f_scale` and the certificate bound γ_n T_i (D24 §6). The last is the only effect on what is accepted.
- With the maximum, a row j on the column gets T_j = T^w_j + |b_j| max_i T^w_i/|b_i|, which exceeds T^w_j by the ratio of the largest to its own quotient. For a column with a momentum entry u the quotient of the momentum row grows like 1/|u|: the mass and energy rows of the declared element would be certified more loosely by a factor of the order of the inverse Mach number, without bound as u → 0, and with a jump at u = 0, where the row leaves the set. In the loop case of the PR the momentum entry is zero and the two remaining quotients are of the same order, so its results do not distinguish the two rules. This paragraph is derived; the minimum rule was not run by the decision authority.

## Decision

1. **Interface.** A border is a constant column b, a constant row c′ and a level. The library accepts any such pair and does not prescribe it. A column that depends on the state is evaluated at the declaration state and frozen: Prop. 3.2 is proved for a constant b, and by it b cannot change the root.
2. **Case default for a closed single-phase loop:** b is a mass source in one declared element that carries the momentum and the total enthalpy of that element at the declaration state, (1, u, H) on its T₀ coefficients ((1, 0, H) at rest); the level row is the total mass functional; the level is a case input. Element and level are declared by the case.
3. **Regularity is checked, not assumed:** the rank check of D26 §5 on the bordered Jacobian (T8 R9).
4. **Magnitude of the multiplier:** U_λ = min_i T^w_i/|b_i| over the rows with b_i ≠ 0, with T^w = |J|U_w at the state where the scaling is computed. It is the largest multiplier whose source term exceeds the terms of no row it enters. Then T^w_i ≤ T_i ≤ 2T^w_i on every field row: the border cannot loosen the certificate of a row by more than the factor of one added term. Nothing is chosen. The rule needs T^w_i > 0 on the rows of the column, which D17 needs in any case.
5. **Check on λ.** A level border declares the invariant functional l with l^T G ≡ 0 (for the total-mass level row, l = c′). From l^T(G + bλ) = l^T b λ, at a state with computed bordered residual H: |λ| ≤ Σ_i |l_i|(|H_i| + γ_n T_i)/|l^T b|. The driver reports λ and this bound with every certified bordered state. If λ exceeds the bound the system is not closed in the declared invariant, the state is not a root of G, and the status is `not_certified` with that message. The bound is the one `test_steady_loop` already asserts.
6. **Scope.** M1 has a pressure boundary and no border (D22, T8 Remark 3.3). The border pair of the M2 pressurizer (D26 §5) is not a level border: its multiplier is a physical exchange and gets a declared magnitude with the WP-S2 design brief.

## Alternatives considered

- **U_λ = max_i T^w_i/|b_i|** (as implemented). Rejected, see Context: unbounded loosening of the other rows of the column and a jump at u = 0.
- **U_λ as a declared input of the case**, like the class C magnitudes. Rejected: a class C parameter has a physical size that the registry can state (D28); λ has none, so the number would be chosen.
- **Leave the λ column out of T.** Not adopted: T = |J|U is taken over the whole Jacobian of the solved system everywhere else (D17), and the minimum rule bounds the effect by a factor two.
- **A mass source without enthalpy.** Rejected by T8 Remark 3.3.
- **A column prescribed by the library.** Rejected: the element and the level belong to the case, and Prop. 3.2 holds for every regular pair.

## Consequences

- WP-SS: replace the maximum by the minimum in the D17 scaling of the driver; add the invariant to `Border` and the check of Decision 5 to the certificate report; `docs/steady.md` §2 follows. In the open fix round of PR #145 or under issue #146; it does not hold the merge (D41 §4).
- The rerun of the comparison table (ADR 0045) reports λ and its bound for each certified row.
