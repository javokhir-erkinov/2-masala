import Mathlib

/-!
# Aquitard Column Link Schemes

Formalizes the three aquitard interface schemes:
- `upwind`: `F = q⁺ + E / d`, `B = q⁻ + E / d`
- `samarskii`: `F = q⁺ + κ E / d`, `B = q⁻ + κ E / d`, `κ = 1 / (1 + |q| d / (2 E))`
- `exponential`: `F = (E / d) B(-P)`, `B = (E / d) B(P)`, `P = q d / E`,
  `B(x) = x / (exp x - 1)` (with `B(0) = 1`; reduces to `upwind` at `E = 0`).

Proves that every one of these three schemes yields the common algebraic form:
  `0 ≤ F`, `0 ≤ B`, and `F - B = qL`.
-/

namespace Masala2

/-- Positive part `x⁺ = max x 0`. -/
def posPart (x : ℝ) : ℝ := max x 0

/-- Negative part `x⁻ = max (-x) 0`. -/
def negPart (x : ℝ) : ℝ := max (-x) 0

@[simp]
theorem posPart_nonneg (x : ℝ) : 0 ≤ posPart x := le_max_right x 0

@[simp]
theorem negPart_nonneg (x : ℝ) : 0 ≤ negPart x := le_max_right (-x) 0

theorem posPart_sub_negPart (x : ℝ) : posPart x - negPart x = x := by
  unfold posPart negPart
  rcases le_total x 0 with hx | hx
  · rw [max_eq_right hx, max_eq_left (neg_nonneg.mpr hx)]; ring
  · rw [max_eq_left hx, max_eq_right (neg_nonpos.mpr hx)]; ring

theorem posPart_neg (x : ℝ) : posPart (-x) = negPart x := rfl

theorem negPart_neg (x : ℝ) : negPart (-x) = posPart x := by
  simp [posPart, negPart]

/-- Bernoulli function `B(x) = x / (exp x - 1)` with `B(0) = 1`. -/
noncomputable def bernoulli (x : ℝ) : ℝ :=
  if x = 0 then 1 else x / (Real.exp x - 1)

theorem bernoulli_pos (x : ℝ) : 0 < bernoulli x := by
  unfold bernoulli
  by_cases hx : x = 0
  · simp [hx]
  · simp only [hx, ↓reduceIte]
    rcases lt_trichotomy x 0 with hlt | heq | hgt
    · have hexp : Real.exp x < 1 := Real.exp_lt_one_iff.mpr hlt
      exact div_pos_of_neg_of_neg hlt (sub_neg.mpr hexp)
    · exact absurd heq hx
    · have hexp : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hgt
      exact div_pos hgt (sub_pos.mpr hexp)

theorem bernoulli_neg_sub (x : ℝ) : bernoulli (-x) - bernoulli x = x := by
  unfold bernoulli
  by_cases hx : x = 0
  · subst hx; simp
  · have hnx : -x ≠ 0 := neg_ne_zero.mpr hx
    simp only [hx, hnx, ↓reduceIte]
    have hexp_pos : 0 < Real.exp x := Real.exp_pos x
    have hexp_ne : Real.exp x - 1 ≠ 0 := by
      intro h
      have h1 : Real.exp x = Real.exp 0 := by rw [Real.exp_zero]; exact sub_eq_zero.mp h
      exact hx (Real.exp_injective h1)
    have hne : Real.exp (-x) - 1 ≠ 0 := by
      intro h
      have h1 : Real.exp (-x) = Real.exp 0 := by rw [Real.exp_zero]; exact sub_eq_zero.mp h
      exact hnx (Real.exp_injective h1)
    have hterm : (-x) / (Real.exp (-x) - 1) = (x * Real.exp x) / (Real.exp x - 1) := by
      rw [div_eq_div_iff hne hexp_ne, Real.exp_neg]
      field_simp [hexp_pos.ne']
      ring
    rw [hterm, ← sub_div]
    have hnum : x * Real.exp x - x = x * (Real.exp x - 1) := by ring
    rw [hnum, mul_div_cancel_right₀ x hexp_ne]

/-- The three aquitard column schemes of this file. -/
inductive AquitardScheme
  | upwind
  | samarskii
  | exponential
  deriving DecidableEq, Repr

/-- Link coefficients `(F, B)` for `J = F * c_up - B * c_down`. -/
noncomputable def linkCoeffs (scheme : AquitardScheme) (qL E d : ℝ) : ℝ × ℝ :=
  match scheme with
  | .upwind => (posPart qL + E / d, negPart qL + E / d)
  | .samarskii =>
      let reduced := if E = 0 then 0 else (E / d) / (1 + |qL| * d / (2 * E))
      (posPart qL + reduced, negPart qL + reduced)
  | .exponential =>
      if E = 0 then (posPart qL, negPart qL)
      else
        let p := qL * d / E
        ((E / d) * bernoulli (-p), (E / d) * bernoulli p)

/-- All three schemes yield non-negative link coefficients `F ≥ 0` and `B ≥ 0`
whenever `0 ≤ E` and `0 < d`. -/
theorem linkCoeffs_nonneg (scheme : AquitardScheme) (qL E d : ℝ)
    (hE : 0 ≤ E) (hd : 0 < d) :
    0 ≤ (linkCoeffs scheme qL E d).1 ∧ 0 ≤ (linkCoeffs scheme qL E d).2 := by
  cases scheme with
  | upwind =>
      simp only [linkCoeffs]
      have hEd : 0 ≤ E / d := div_nonneg hE hd.le
      exact ⟨add_nonneg (posPart_nonneg qL) hEd, add_nonneg (negPart_nonneg qL) hEd⟩
  | samarskii =>
      simp only [linkCoeffs]
      have hred : 0 ≤ (if E = 0 then 0 else (E / d) / (1 + |qL| * d / (2 * E))) := by
        split_ifs with hE0
        · exact le_refl 0
        · have hEpos : 0 < E := lt_of_le_of_ne hE (Ne.symm hE0)
          have hEd : 0 ≤ E / d := div_nonneg hE hd.le
          have hden : 0 < 1 + |qL| * d / (2 * E) := by
            have : 0 ≤ |qL| * d / (2 * E) :=
              div_nonneg (mul_nonneg (abs_nonneg qL) hd.le) (by linarith)
            linarith
          exact div_nonneg hEd hden.le
      exact ⟨add_nonneg (posPart_nonneg qL) hred, add_nonneg (negPart_nonneg qL) hred⟩
  | exponential =>
      simp only [linkCoeffs]
      split_ifs with hE0
      · exact ⟨posPart_nonneg qL, negPart_nonneg qL⟩
      · have hEd : 0 ≤ E / d := div_nonneg hE hd.le
        exact ⟨mul_nonneg hEd (bernoulli_pos _).le, mul_nonneg hEd (bernoulli_pos _).le⟩

/-- All three schemes satisfy `F - B = qL` whenever `0 < d`. -/
theorem linkCoeffs_diff (scheme : AquitardScheme) (qL E d : ℝ) (hd : 0 < d) :
    (linkCoeffs scheme qL E d).1 - (linkCoeffs scheme qL E d).2 = qL := by
  cases scheme with
  | upwind =>
      simp only [linkCoeffs]
      have := posPart_sub_negPart qL
      linarith
  | samarskii =>
      simp only [linkCoeffs]
      have := posPart_sub_negPart qL
      linarith
  | exponential =>
      simp only [linkCoeffs]
      split_ifs with hE0
      · exact posPart_sub_negPart qL
      · have hdiff : bernoulli (-(qL * d / E)) - bernoulli (qL * d / E) = qL * d / E :=
          bernoulli_neg_sub (qL * d / E)
        calc
          (E / d) * bernoulli (-(qL * d / E)) - (E / d) * bernoulli (qL * d / E)
              = (E / d) * (bernoulli (-(qL * d / E)) - bernoulli (qL * d / E)) := by ring
          _ = (E / d) * (qL * d / E) := by rw [hdiff]
          _ = qL := by field_simp [hE0, hd.ne']

end Masala2
