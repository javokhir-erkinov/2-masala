import Masala2.MMatrix

/-!
# S4: Maximum Principle (Without Evaporation) and Evaporation Counterexample

Formalizes:
1. **Horizon maximum principle (without evaporation)**:
   If discrete water balance `W^{n+1}_i - W^n_i + τ ∑_j F_{ij} = τ q_i` holds,
   `c^n_i ∈ [m, M]`, and at inflow cells (`q_i ≥ 0`) `cbar_i ∈ [m, M]`, then
   `c^{n+1}_i ∈ [m, M]` for all `i`.
2. **Evaporation counterexample**:
   When evaporation `E > 0` reduces water storage (`W^{n+1} = W^n - τ E < W^n`)
   without removing salt, `c^{n+1}` can strictly exceed `M = max c^n`.
3. **Aquitard column maximum principle (general link form `F, B ≥ 0`, `F - B = qL`)**:
   If `c1, c2 ∈ [m, M]` and `c'^n_k ∈ [m, M]`, then `c'_k ∈ [m, M]` for all `k`.
-/

open Finset Matrix

namespace Masala2

section Horizon

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem transportMatrix_mulVec_one (W_new q : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i) (τ : ℝ) (i : ι) :
    (transportMatrix W_new q F d τ *ᵥ fun _ => (1 : ℝ)) i =
      W_new i + τ * ∑ j, F i j + τ * negPart (q i) := by
  rw [transportMatrix_mulVec W_new q F d hF τ (fun _ => 1) i]
  have hsum : ∑ j, (advFlux F (fun _ => (1 : ℝ)) i j + dispFlux d (fun _ => (1 : ℝ)) i j) =
      ∑ j, F i j := by
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold advFlux dispFlux
    have := posPart_sub_negPart (F i j)
    linarith
  rw [hsum]
  ring

/-- **S4 (Lower bound, without evaporation)**:
If water balance holds, `m ≤ c^n`, and `m ≤ cbar` where `q ≥ 0`, then `m ≤ c^{n+1}`. -/
theorem s4_lower (W_old W_new q c_old c_new cbar : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i)
    (hd_symm : ∀ i j, d i j = d j i) (hd_nonneg : ∀ i j, 0 ≤ d i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW_old : ∀ i, 0 ≤ W_old i) (hW_new : ∀ i, 0 < W_new i)
    (hw : ∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * q i)
    (hsalt : ∀ i, W_new i * c_new i - W_old i * c_old i +
      τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) =
      τ * (posPart (q i) * cbar i - negPart (q i) * c_new i))
    (m : ℝ) (hc_old : ∀ i, m ≤ c_old i) (hcbar : ∀ i, 0 ≤ q i → m ≤ cbar i) :
    ∀ i, m ≤ c_new i := by
  let A := transportMatrix W_new q F d τ
  have hoff := transportMatrix_off W_new q F d hd_nonneg τ hτ
  have hcol := transportMatrix_colPos W_new q F d hd_symm τ hτ hW_new
  have hnonneg := m0_col_nonneg A hoff hcol (fun i => c_new i - m) fun i => by
    have hsub : (fun k => c_new k - m) = c_new - m • (fun _ => (1 : ℝ)) := by
      ext k; simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [transportMatrix_mulVec W_new q F d hF τ c_new i,
      transportMatrix_mulVec_one W_new q F d hF τ i]
    have hAc : W_new i * c_new i + τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) +
        τ * negPart (q i) * c_new i = W_old i * c_old i + τ * posPart (q i) * cbar i := by
      linarith [hsalt i]
    have hA1 : W_new i + τ * ∑ j, F i j + τ * negPart (q i) =
        W_old i + τ * posPart (q i) := by
      have hq := posPart_sub_negPart (q i)
      linear_combination hw i - τ * hq
    rw [hAc, hA1]
    have hdiff_eq : W_old i * c_old i + τ * posPart (q i) * cbar i -
        m * (W_old i + τ * posPart (q i)) =
        W_old i * (c_old i - m) + τ * posPart (q i) * (cbar i - m) := by ring
    rw [hdiff_eq]
    have p1 : 0 ≤ W_old i * (c_old i - m) :=
      mul_nonneg (hW_old i) (sub_nonneg.mpr (hc_old i))
    have p2 : 0 ≤ τ * posPart (q i) * (cbar i - m) := by
      by_cases hq : 0 ≤ q i
      · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q i))) (sub_nonneg.mpr (hcbar i hq))
      · have hpos0 : posPart (q i) = 0 := max_eq_right (le_of_not_ge hq)
        simp [hpos0]
    linarith
  intro i
  linarith [hnonneg i]

/-- **S4 (Upper bound, without evaporation)**:
If water balance holds, `c^n ≤ M`, and `cbar ≤ M` where `q ≥ 0`, then `c^{n+1} ≤ M`. -/
theorem s4_upper (W_old W_new q c_old c_new cbar : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i)
    (hd_symm : ∀ i j, d i j = d j i) (hd_nonneg : ∀ i j, 0 ≤ d i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW_old : ∀ i, 0 ≤ W_old i) (hW_new : ∀ i, 0 < W_new i)
    (hw : ∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * q i)
    (hsalt : ∀ i, W_new i * c_new i - W_old i * c_old i +
      τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) =
      τ * (posPart (q i) * cbar i - negPart (q i) * c_new i))
    (M : ℝ) (hc_old : ∀ i, c_old i ≤ M) (hcbar : ∀ i, 0 ≤ q i → cbar i ≤ M) :
    ∀ i, c_new i ≤ M := by
  let A := transportMatrix W_new q F d τ
  have hoff := transportMatrix_off W_new q F d hd_nonneg τ hτ
  have hcol := transportMatrix_colPos W_new q F d hd_symm τ hτ hW_new
  have hnonneg := m0_col_nonneg A hoff hcol (fun i => M - c_new i) fun i => by
    have hsub : (fun k => M - c_new k) = M • (fun _ => (1 : ℝ)) - c_new := by
      ext k; simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [transportMatrix_mulVec W_new q F d hF τ c_new i,
      transportMatrix_mulVec_one W_new q F d hF τ i]
    have hAc : W_new i * c_new i + τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) +
        τ * negPart (q i) * c_new i = W_old i * c_old i + τ * posPart (q i) * cbar i := by
      linarith [hsalt i]
    have hA1 : W_new i + τ * ∑ j, F i j + τ * negPart (q i) =
        W_old i + τ * posPart (q i) := by
      have hq := posPart_sub_negPart (q i)
      linear_combination hw i - τ * hq
    rw [hAc, hA1]
    have hdiff_eq : M * (W_old i + τ * posPart (q i)) -
        (W_old i * c_old i + τ * posPart (q i) * cbar i) =
        W_old i * (M - c_old i) + τ * posPart (q i) * (M - cbar i) := by ring
    rw [hdiff_eq]
    have p1 : 0 ≤ W_old i * (M - c_old i) :=
      mul_nonneg (hW_old i) (sub_nonneg.mpr (hc_old i))
    have p2 : 0 ≤ τ * posPart (q i) * (M - cbar i) := by
      by_cases hq : 0 ≤ q i
      · exact mul_nonneg (mul_nonneg hτ (posPart_nonneg (q i))) (sub_nonneg.mpr (hcbar i hq))
      · have hpos0 : posPart (q i) = 0 := max_eq_right (le_of_not_ge hq)
        simp [hpos0]
    linarith
  intro i
  linarith [hnonneg i]

/-- **S4 (Combined interval bound, without evaporation)**:
If `c^n_i ∈ [m, M]` and `cbar_i ∈ [m, M]` at inflow cells (`q_i ≥ 0`),
then `c^{n+1}_i ∈ [m, M]`. -/
theorem s4_maxprinciple (W_old W_new q c_old c_new cbar : ι → ℝ) (F d : ι → ι → ℝ)
    (hF : ∀ i j, F i j = -F j i)
    (hd_symm : ∀ i j, d i j = d j i) (hd_nonneg : ∀ i j, 0 ≤ d i j)
    (τ : ℝ) (hτ : 0 ≤ τ) (hW_old : ∀ i, 0 ≤ W_old i) (hW_new : ∀ i, 0 < W_new i)
    (hw : ∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * q i)
    (hsalt : ∀ i, W_new i * c_new i - W_old i * c_old i +
      τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) =
      τ * (posPart (q i) * cbar i - negPart (q i) * c_new i))
    (m M : ℝ) (hc_old : ∀ i, m ≤ c_old i ∧ c_old i ≤ M)
    (hcbar : ∀ i, 0 ≤ q i → m ≤ cbar i ∧ cbar i ≤ M) :
    ∀ i, m ≤ c_new i ∧ c_new i ≤ M :=
  fun i => ⟨
    s4_lower W_old W_new q c_old c_new cbar F d hF hd_symm hd_nonneg τ hτ hW_old hW_new
      hw hsalt m (fun j => (hc_old j).1) (fun j hj => (hcbar j hj).1) i,
    s4_upper W_old W_new q c_old c_new cbar F d hF hd_symm hd_nonneg τ hτ hW_old hW_new
      hw hsalt M (fun j => (hc_old j).2) (fun j hj => (hcbar j hj).2) i⟩

/-- **S4 Counterexample with evaporation**:
In a closed cell (`F = 0`, `d = 0`, `q = 0`) with evaporation `E = 1 > 0`
(`W_old = 2`, `τ = 1`, `W_new = W_old - τ E = 1`), water balance with evaporation holds
while salt mass is conserved (`W_new * c_new - W_old * c_old = 0`).
Starting from `c_old ≡ 1` (`M = 1`), we obtain `c_new 0 = 2 > 1`, violating the upper bound. -/
theorem s4_evaporation_counterexample :
    ∃ (W_old W_new E q c_old c_new cbar : Fin 1 → ℝ) (F d : Fin 1 → Fin 1 → ℝ) (τ M : ℝ),
      0 < τ ∧
      (∀ i, 0 < W_new i) ∧
      (∀ i, 0 < E i) ∧
      (∀ i, W_new i - W_old i + τ * ∑ j, F i j = τ * (q i - E i)) ∧
      (∀ i, W_new i * c_new i - W_old i * c_old i +
        τ * ∑ j, (advFlux F c_new i j + dispFlux d c_new i j) =
        τ * (posPart (q i) * cbar i - negPart (q i) * c_new i)) ∧
      (∀ i, 0 ≤ c_old i ∧ c_old i ≤ M) ∧
      (∀ i, 0 ≤ cbar i ∧ cbar i ≤ M) ∧
      (∃ i, M < c_new i) := by
  refine ⟨fun _ => 2, fun _ => 1, fun _ => 1, fun _ => 0, fun _ => 1, fun _ => 2,
    fun _ => 0, fun _ _ => 0, fun _ _ => 0, 1, 1, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num
  · intro i; norm_num
  · intro i; norm_num
  · intro i; norm_num
  · intro i; norm_num [advFlux, dispFlux, posPart, negPart]
  · intro i; norm_num
  · intro i; norm_num
  · exact ⟨0, by norm_num⟩

end Horizon

section AquitardColumn

/-- **S4 (Lower bound for aquitard column in general link form `F, B ≥ 0`, `F - B = qL`)**:
If `m ≤ c1`, `m ≤ c2`, and `∀ k, m ≤ c0 k`, then `∀ k, m ≤ u k`. -/
theorem col_s4_lower (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 m : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n)
    (hm0 : ∀ k, m ≤ c0 k) (hm1 : m ≤ c1) (hm2 : m ≤ c2) :
    ∀ k, m ≤ u k := by
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have hnonneg := m0_nonneg (colTri n s F B) hoff hrow (fun k => u k - m) fun i => by
    have hsub : (fun k => u k - m) = u - m • (fun _ => (1 : ℝ)) := by
      ext k; simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      hu, colTri_mulVec_one n s qL F B hdiff i]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have h1 : 0 ≤ s * (c0 i - m) := mul_nonneg hs.le (sub_nonneg.mpr (hm0 i))
    have h2 : 0 ≤ F 0 * e1 n i * (c1 - m) := by
      rw [e1_apply]
      split_ifs <;> [exact mul_nonneg (by linarith [hF 0]) (sub_nonneg.mpr hm1); simp]
    have h3 : 0 ≤ B (Fin.last (n + 1)) * eM n i * (c2 - m) := by
      rw [eM_apply]
      split_ifs <;>
        [exact mul_nonneg (by linarith [hB (Fin.last (n + 1))]) (sub_nonneg.mpr hm2); simp]
    linarith
  intro k
  linarith [hnonneg k]

/-- **S4 (Upper bound for aquitard column in general link form `F, B ≥ 0`, `F - B = qL`)**:
If `∀ k, c0 k ≤ M`, `c1 ≤ M`, and `c2 ≤ M`, then `∀ k, u k ≤ M`. -/
theorem col_s4_upper (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 M : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n)
    (hM0 : ∀ k, c0 k ≤ M) (hM1 : c1 ≤ M) (hM2 : c2 ≤ M) :
    ∀ k, u k ≤ M := by
  have hoff := colTri_off n s F B hF hB
  have hrow := colTri_rowpos n s qL F B hs hF hB hdiff
  have hnonneg := m0_nonneg (colTri n s F B) hoff hrow (fun k => M - u k) fun i => by
    have hsub : (fun k => M - u k) = M • (fun _ => (1 : ℝ)) - u := by
      ext k; simp [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hsub, mulVec_sub, mulVec_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      hu, colTri_mulVec_one n s qL F B hdiff i]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have h1 : 0 ≤ s * (M - c0 i) := mul_nonneg hs.le (sub_nonneg.mpr (hM0 i))
    have h2 : 0 ≤ F 0 * e1 n i * (M - c1) := by
      rw [e1_apply]
      split_ifs <;> [exact mul_nonneg (by linarith [hF 0]) (sub_nonneg.mpr hM1); simp]
    have h3 : 0 ≤ B (Fin.last (n + 1)) * eM n i * (M - c2) := by
      rw [eM_apply]
      split_ifs <;>
        [exact mul_nonneg (by linarith [hB (Fin.last (n + 1))]) (sub_nonneg.mpr hM2); simp]
    linarith
  intro k
  linarith [hnonneg k]

/-- **S4 (Combined interval bound for aquitard column in general link form)**. -/
theorem col_s4_maxprinciple (n : ℕ) (s qL : ℝ) (F B : Fin (n + 2) → ℝ)
    (hs : 0 < s) (hF : ∀ k, 0 ≤ F k) (hB : ∀ k, 0 ≤ B k)
    (hdiff : ∀ k, F k - B k = qL)
    (u c0 : Fin (n + 1) → ℝ) (c1 c2 m M : ℝ)
    (hu : colTri n s F B *ᵥ u =
      s • c0 + (F 0 * c1) • e1 n + (B (Fin.last (n + 1)) * c2) • eM n)
    (hc0 : ∀ k, m ≤ c0 k ∧ c0 k ≤ M) (hc1 : m ≤ c1 ∧ c1 ≤ M) (hc2 : m ≤ c2 ∧ c2 ≤ M) :
    ∀ k, m ≤ u k ∧ u k ≤ M :=
  fun k => ⟨
    col_s4_lower n s qL F B hs hF hB hdiff u c0 c1 c2 m hu (fun j => (hc0 j).1) hc1.1 hc2.1 k,
    col_s4_upper n s qL F B hs hF hB hdiff u c0 c1 c2 M hu (fun j => (hc0 j).2) hc1.2 hc2.2 k⟩

end AquitardColumn

end Masala2
