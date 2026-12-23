import Masala2.AquitardSchemes

/-!
# S1 (Discrete Salt Balance) and S2 (Consistency)

Formalizes:
- **S1**: Upwind advective flux `A_{ij} = F_{ij}^+ c_i - F_{ij}^- c_j` and symmetric
  dispersive flux `D_{ij} = d_{ij} (c_i - c_j)` are antisymmetric (`A_{ji} = -A_{ij}`,
  `D_{ji} = -D_{ij}`), so interior face sums cancel and total salt mass change equals
  `τ * ∑ i, s_i`.
- **S2**: Consistency (Dawson–Sun–Wheeler 2004 finite-volume condition):
  with `s_i = q_i^+ cbar - q_i^- c_i^{n+1}`, if the discrete water balance
  `W^{n+1}_i - W^n_i + τ ∑_j F_{ij} = τ q_i` holds and `c^n ≡ cbar`, then `c^{n+1} ≡ cbar`
  solves the salt equation. Conversely, if `cbar ≠ 0` and water balance fails at some cell,
  then `c^{n+1} ≡ cbar` is not a solution (the residual is proportional to `cbar`).
-/

open Finset

namespace Masala2

section Horizon

variable {ι : Type*} [Fintype ι]

/-- Upwind advective salt flux across face `(i, j)` (from `i` to `j`). -/
def advFlux (F : ι → ι → ℝ) (c : ι → ℝ) (i j : ι) : ℝ :=
  posPart (F i j) * c i - negPart (F i j) * c j

/-- Symmetric dispersive salt flux across face `(i, j)` (from `i` to `j`). -/
def dispFlux (d : ι → ι → ℝ) (c : ι → ℝ) (i j : ι) : ℝ :=
  d i j * (c i - c j)

omit [Fintype ι] in
theorem advFlux_antisymm (F : ι → ι → ℝ) (hF : ∀ i j, F i j = -F j i)
    (c : ι → ℝ) (i j : ι) : advFlux F c j i = -advFlux F c i j := by
  unfold advFlux
  have h1 : posPart (F j i) = negPart (F i j) := by
    rw [hF j i, posPart_neg]
  have h2 : negPart (F j i) = posPart (F i j) := by
    rw [hF j i, negPart_neg]
  rw [h1, h2]
  ring

omit [Fintype ι] in
theorem dispFlux_antisymm (d : ι → ι → ℝ) (hd : ∀ i j, d i j = d j i)
    (c : ι → ℝ) (i j : ι) : dispFlux d c j i = -dispFlux d c i j := by
  unfold dispFlux
  rw [hd j i]
  ring

theorem sum_antisymm_eq_zero (g : ι → ι → ℝ) (hg : ∀ i j, g j i = -g i j) :
    ∑ i, ∑ j, g i j = 0 := by
  have h : ∑ i, ∑ j, g i j = -∑ i, ∑ j, g i j := by
    calc
      ∑ i, ∑ j, g i j = ∑ j, ∑ i, g i j := Finset.sum_comm
      _ = ∑ j, ∑ i, -g j i := by
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
        linarith [hg j i]
      _ = -∑ j, ∑ i, g j i := by
        simp only [Finset.sum_neg_distrib]
  linarith

theorem sum_advFlux_eq_zero (F : ι → ι → ℝ) (hF : ∀ i j, F i j = -F j i) (c : ι → ℝ) :
    ∑ i, ∑ j, advFlux F c i j = 0 :=
  sum_antisymm_eq_zero (advFlux F c) (fun i j => advFlux_antisymm F hF c i j)

theorem sum_dispFlux_eq_zero (d : ι → ι → ℝ) (hd : ∀ i j, d i j = d j i) (c : ι → ℝ) :
    ∑ i, ∑ j, dispFlux d c i j = 0 :=
  sum_antisymm_eq_zero (dispFlux d c) (fun i j => dispFlux_antisymm d hd c i j)

/-- **S1 (Discrete salt balance)**: interior advective and dispersive fluxes cancel in the
sum over all cells, so the change in total salt mass equals `τ * ∑ i, s i`. -/
theorem s1_salt_balance (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i) (hd : ∀ i j, d i j = d j i)
    (W_old W_new c_old c_new s : ι → ℝ) (τ : ℝ)
    (heq : ∀ i, W_new i * c_new i - W_old i * c_old i +
      τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) = τ * s i) :
    ∑ i, W_new i * c_new i - ∑ i, W_old i * c_old i = τ * ∑ i, s i := by
  have hsum := Finset.sum_congr rfl fun i (_ : i ∈ Finset.univ) => heq i
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  have hadv : ∑ i, ∑ j, advFlux F c_new i j = 0 := sum_advFlux_eq_zero F hF c_new
  have hdisp : ∑ i, ∑ j, dispFlux d c_new i j = 0 := sum_dispFlux_eq_zero d hd c_new
  simp only [hadv, hdisp, add_zero, mul_zero] at hsum
  exact hsum

/-- Constant concentration evaluation of the discrete transport operator minus source:
the residual is `(W^{n+1}_i - W^n_i + τ ∑_j F_{ij} - τ q_i) * cbar`. -/
theorem s2_constant_residual (F d : ι → ι → ℝ)
    (W_old W_new q : ι → ℝ) (τ cbar : ℝ) (i : ι) :
    (W_new i * cbar - W_old i * cbar +
      τ * ∑ j, (advFlux F (fun _ => cbar) i j + dispFlux d (fun _ => cbar) i j)) -
      τ * (posPart (q i) * cbar - negPart (q i) * cbar) =
    (W_new i - W_old i + τ * ∑ j, F i j - τ * q i) * cbar := by
  have hsum : ∑ j, (advFlux F (fun _ => cbar) i j + dispFlux d (fun _ => cbar) i j) =
      (∑ j, F i j) * cbar := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    show posPart (F i j) * cbar - negPart (F i j) * cbar + d i j * (cbar - cbar) = F i j * cbar
    have hF : posPart (F i j) - negPart (F i j) = F i j := posPart_sub_negPart (F i j)
    linear_combination cbar * hF
  have hq : posPart (q i) - negPart (q i) = q i := posPart_sub_negPart (q i)
  rw [hsum]
  linear_combination (-τ * cbar) * hq

/-- **S2 (Consistency, forward)**: if discrete water balance holds at every cell and
`c^n ≡ cbar`, then `c^{n+1} ≡ cbar` solves the salt transport equation with
`s_i = q_i^+ cbar - q_i^- cbar`. -/
theorem s2_consistency (F d : ι → ι → ℝ)
    (W_old W_new q : ι → ℝ) (τ cbar : ℝ)
    (hw : ∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * q i) :
    ∀ i, W_new i * cbar - W_old i * cbar +
      τ * ∑ j, (advFlux F (fun _ => cbar) i j + dispFlux d (fun _ => cbar) i j) =
      τ * (posPart (q i) * cbar - negPart (q i) * cbar) := by
  intro i
  have hres := s2_constant_residual F d W_old W_new q τ cbar i
  have h0 : W_new i - W_old i + τ * ∑ j, F i j - τ * q i = 0 := sub_eq_zero.mpr (hw i)
  rw [h0, zero_mul] at hres
  exact sub_eq_zero.mp hres

/-- **S2 (Consistency, converse)**: if `c^n ≡ cbar` and `c^{n+1} ≡ cbar` solves the salt
transport equation with `cbar ≠ 0`, then the discrete water balance must hold at every cell. -/
theorem s2_converse (F d : ι → ι → ℝ)
    (W_old W_new q : ι → ℝ) (τ cbar : ℝ) (hcbar : cbar ≠ 0)
    (hsalt : ∀ i, W_new i * cbar - W_old i * cbar +
      τ * ∑ j, (advFlux F (fun _ => cbar) i j + dispFlux d (fun _ => cbar) i j) =
      τ * (posPart (q i) * cbar - negPart (q i) * cbar)) :
    ∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * q i := by
  intro i
  have hres := s2_constant_residual F d W_old W_new q τ cbar i
  have h0 : (W_new i - W_old i + τ * ∑ j, F i j - τ * q i) * cbar = 0 := by
    rw [← hres]
    exact sub_eq_zero.mpr (hsalt i)
  rcases mul_eq_zero.mp h0 with h | h
  · exact sub_eq_zero.mp h
  · exact absurd h hcbar

/-- **S2 (Failure of consistency when water balance is violated)**: if water balance fails
at cell `i` and `cbar ≠ 0`, then `c^{n+1} ≡ cbar` is not a solution. -/
theorem s2_inconsistent_if_water_fails (F d : ι → ι → ℝ)
    (W_old W_new q : ι → ℝ) (τ cbar : ℝ) (hcbar : cbar ≠ 0) (i : ι)
    (hfail : W_new i - W_old i + τ * ∑ j, F i j ≠ τ * q i) :
    W_new i * cbar - W_old i * cbar +
      τ * ∑ j, (advFlux F (fun _ => cbar) i j + dispFlux d (fun _ => cbar) i j) ≠
      τ * (posPart (q i) * cbar - negPart (q i) * cbar) := by
  intro h
  have hres := s2_constant_residual F d W_old W_new q τ cbar i
  have h0 : (W_new i - W_old i + τ * ∑ j, F i j - τ * q i) * cbar = 0 := by
    rw [← hres]
    exact sub_eq_zero.mpr h
  rcases mul_eq_zero.mp h0 with hw | hc
  · exact hfail (sub_eq_zero.mp hw)
  · exact hcbar hc

end Horizon

end Masala2
