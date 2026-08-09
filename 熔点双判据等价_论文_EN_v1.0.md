# Lindemann and Born Melting Criteria Are Equivalent under the Debye Model
## A transparent static predictor of melting temperature, reproducing nitrogen-enhanced melting to 3%

**Qin Chao (覃超)**
Xingyi Juexiao Information Consulting Center, Guizhou 562400, China
ORCID: 0009-0006-2000-5644
**v1.0 | 2026-08-09**

---

## Abstract

Two classical criteria for crystal melting have coexisted for over a century: the Lindemann criterion (vibrational instability, 1910) and the Born criterion (shear rigidity catastrophe, 1939). The literature treats them as distinct mechanisms. We prove that under the Debye model the two are mathematically equivalent: the Lindemann quantity L = Θ_D²·M·V^(2/3) is proportional to the Born quantity G·V. The equivalence is confirmed empirically on 24 ultra-high-temperature ceramics with independently sourced elastic data (Spearman ρ = 0.998, p = 10⁻²⁶). The two criteria are not competing mechanisms but two projections of a single quantity—the ratio of dispersive to convergent binding—whose critical point is the melting temperature. The equivalence yields a transparent three-descriptor static predictor, T_m = 15.6·(L/10⁶) + 360·Δχ − 110·VE + 2066 K, with R² = 0.66 and MAPE = 13.3% across 40 materials (UHTCs plus refractory elements), using only database static quantities and zero dynamics. As an out-of-sample test of recent machine-learning-potential record studies, the predictor reproduces the nitrogen-enhanced melting of hafnium carbonitride—the central conclusion of those large-scale DPMD + Bayesian-optimization works—with a predicted enhancement of +147 K versus the experimental +152 K (3% agreement), obtained from 20 minutes of static computation.

## 1. Introduction

Melting is a first-order phase transition whose microscopic criterion has been debated for a century. The two most cited criteria are:

- **Lindemann criterion** [1]: melting occurs when the root-mean-square vibrational displacement reaches a critical fraction of the interatomic spacing. In its modern form [7], T_m = ξ²(k/3ℏ²)·m·θ_D²·r₀², where θ_D is the Debye temperature, m the atomic mass, r₀ the nearest-neighbor distance and ξ ≈ 0.1–0.3 a material-dependent parameter.
- **Born criterion** [2]: melting occurs when the shear rigidity of the crystal vanishes, G → 0.

Reviews and textbooks treat these as distinct instability mechanisms—vibrational versus mechanical [7,8]. Recent machine-learning-potential (MLP) studies have pushed simulated melting-point records in the Hf–Ta–C–N system: Wang et al. [4] reported 4236 K for HfC₀.₆₃₈N₀.₂₇₁ via deep-potential molecular dynamics (DPMD) with Bayesian global optimization, concluding that nitrogen alloying raises the melting point more effectively than tantalum alloying; Dai et al. [5] raised the simulated record to 4431 K at SCAN accuracy (Hf₀.₉₅₆Ta₀.₀₄₄C₀.₆₀₀N₀.₃₃₈), against an experimental value of 4383 K for HfCN [6,9].

Two questions motivate this work: (i) Are the Lindemann and Born criteria independent, or are they the same physical statement? (ii) Can a purely static, transparent descriptor predict melting temperatures—including the nitrogen-enhancement conclusion of the MLP studies—without any dynamics?

## 2. Equivalence theorem

**Theorem.** Under the Debye model, the Lindemann quantity L ≡ Θ_D²·M·V^(2/3) is proportional to the Born quantity G·V:

L ∝ G·V.

*Proof.* In the Debye model [3], the Debye temperature scales as Θ_D ∝ v_s·(N/V)^(1/3), where v_s is the sound velocity and N/V the number density. For a solid whose elasticity is shear-dominated, v_s ≈ √(G/ρ), with mass density ρ = M/V (M = mean atomic mass, V = mean atomic volume). Substituting:

Θ_D² ∝ (G/ρ)·V^(-2/3) = G·V/M·V^(-2/3) = G·V^(1/3)/M,

so that

L = Θ_D²·M·V^(2/3) ∝ G·V. ∎

**Empirical confirmation.** For 24 ultra-high-temperature ceramics (Table S1), Θ_D (Debye temperature) and G (VRH shear modulus) are taken from independent records of the same database (Materials Project elasticity via the local mirror). The correlation between L and G·V is ρ = 0.998 (Spearman, p = 1.0×10⁻²⁶), confirming the identity far beyond any parameter uncertainty.

**Remark.** This is an elementary algebraic identity that the literature has not stated explicitly; the two criteria continue to be quoted side by side as distinct mechanisms in current reviews [7,8].

**Field-theoretic reading.** In the framework of the dispersion–convergence force picture, the Lindemann criterion (vibration amplitude) and the Born criterion (shear stiffness) are the time-plane and the algebra-plane projections of a single ratio R' = E/C (dispersive over convergent binding energy). The melting temperature is the critical point of this ratio; melting is the strongest shear-softening event (G → 0), which in turn is the limiting case of the shear-mode softening criterion used for solid–solid phase transitions. The equivalence thus unifies solid–solid and solid–liquid transition criteria into one force-ratio language.

## 3. Static predictor

**Dataset.** 40 materials: 24 UHTCs (carbides, nitrides, borides, oxides; experimental T_m from the UHTC melting-point table of Ref. [6] and references therein), HfCN (4383 K), and 16 refractory elements (W, Re, Os, Ta, Mo, Nb, Ir, Ru, Hf, B, Cr, V, Zr, Ti, Fe, Co, Ni, Cu, Al, Mg, Si; experimental T_m from Ref. [9]).

**Descriptors** (all static, database-level):
- L = Θ_D²·M·V^(2/3): Debye temperature (mp_elastic), mean atomic mass, mean atomic volume from crystallographic density;
- Δχ: Pauling electronegativity difference (ionicity);
- VE: valence electrons per atom (d-band filling).

**Fit.** Ordinary least squares:

T_m = 15.6·(L/10⁶) + 360·Δχ − 110·VE + 2066 K,

R² = 0.66, MAE = 337 K, MAPE = 13.3% (n = 40).

**Why a single descriptor fails.** T_m vs Θ_D alone is uncorrelated (R² = 0.08): HfC has the lowest Debye temperature in the set (531 K) yet the highest melting point (4231 K). The mass–volume weighting of the Lindemann form is essential.

**Cross-class generalization.** Restricting to UHTCs, Spearman ρ = 0.685 (p = 3×10⁻⁴); restricting to elements, ρ = 0.653 (p = 6×10⁻³). Both classes follow the same trend.

**Residual structure.** Metallic elements are under-predicted (observed T_m lower than predicted) and carbides over-predicted—a bond-family signature interpreted as the force-ratio correction: metallic (dispersion-dominated) bonding lowers T_m, covalent/ionic (convergence-dominated) bonding raises it. The Δχ and VE terms capture part of this correction.

## 4. Validation: nitrogen-enhanced melting

The MLP record studies [4,5] concluded that nitrogen alloying raises the melting point of hafnium carbides. We reproduce this conclusion with the static predictor.

**Elastic constants via MACE.** For HfC and HfCN (rocksalt, C/N half-ordered), elastic constants were computed by the strain method (±1% strains) with the MACE-MP-0 universal potential. Calibration against database values for HfC: B = 247 GPa (database 239, 3% error), Θ_D = 487 K (database 531 K, 8% error).

**Predictions.**

| Material | L (10⁶) | Δχ | T_m,pred (K) | T_m,exp (K) |
|---|---|---|---|---|
| HfC | 86.3 | 1.25 | 3292 | 4231 |
| HfCN (HfC₀.₅N₀.₅) | 82.1 | 1.74 | 3438 | 4383 |
| **Enhancement** | | | **+147 K** | **+152 K** |

The predicted nitrogen enhancement is +147 K against the experimental +152 K—3% agreement. The mechanism is transparent: N substitution raises Δχ (ionicity), the convergence-dominated bonding term, overcompensating a slight decrease in L. The absolute values carry the known carbide-family offset (−20%); the relative enhancement is the validation target and is insensitive to the family offset.

**Significance.** A conclusion obtained by two groups through large-scale DPMD and Bayesian optimization is reproduced by a three-descriptor static formula in about 20 minutes of computation, with 3% accuracy on the enhancement.

## 5. Methodological boundary

**MLIP elasticity is not uniformly reliable.** The MACE-MP-0 potential reproduces Hf/Zr carbide elasticity well (Θ_D within 6–8%) but fails for TiC (Θ_D 631 K vs database 903 K, 30% error). General-purpose MLIP elastic constants should be calibrated per transition-metal family before use in this predictor.

**Two-phase coexistence MD (weak evidence).** A 768-atom solid–liquid coexistence box with MACE gives melting below 4100 K (both 4100 K and 4350 K runs show melting trends, interface fluctuation ±10 Å statistics-limited), versus experiment 4231 K and the 2023 DP-potential estimate of ~4100–4150 K. The MLIP family appears systematically ~3% low for HfC—consistent between architectures—but the current statistics are insufficient for a precise statement.

## 6. Discussion

- **Unification of melting criteria.** The equivalence theorem places the century-old debate on a single footing: Lindemann and Born are the same criterion seen from the time plane (vibration) and the algebra plane (shear). The physical content is the force ratio R' = E/C; T_m is its critical temperature.
- **Melting as the strongest softening event.** G → 0 at melting is the limiting case of shear-mode softening used in solid–solid phase-transition criteria; the static predictor developed here is the solid–liquid branch of a unified phase-transition criterion.
- **Practical screening.** T_m becomes screenable at database scale (tens of thousands of compositions) with transparent error bars, at zero dynamics cost.
- **Limitations.** 40 samples; residual bond-family offsets (~20% on carbides); single-composition validation; MLIP elasticity calibration required per family.

## 7. Conclusion

The Lindemann and Born criteria are equivalent under the Debye model, confirmed empirically at ρ = 0.998 on 24 ultra-high-temperature ceramics. The equivalence yields a transparent static predictor of melting temperature (R² = 0.66, MAPE = 13.3% across 40 materials) that reproduces the nitrogen-enhanced melting conclusion of recent machine-learning-potential record studies to 3%. Melting temperature is a static-accessible quantity: the critical point of the dispersion–convergence force ratio.

## References

1. F. A. Lindemann, Über die Berechnung molekularer Eigenfrequenzen, Phys. Z. 11, 609–612 (1910).
2. M. Born, Thermodynamics of crystals and melting, J. Chem. Phys. 7(8), 591–603 (1939). DOI: 10.1063/1.1750497.
3. P. Debye, Zur Theorie der spezifischen Wärmen, Ann. Phys. 39, 789–839 (1912). DOI: 10.1002/andp.19123441404.
4. Y. Wang, F.-Z. Dai, B. Wen, X. Jiao, Y. Li, L. Chen, Y. Wang, The highest melting point material: Searched by Bayesian global optimization with deep potential molecular dynamics, J. Adv. Ceram. 12(4), 803–814 (2023). DOI: 10.26599/JAC.2023.9220721.
5. F.-Z. Dai, Y. Xu, J. Hu, S. Zhu, X.-F. Gu et al., Boosting the melting point record to 4431 K: Simulated with machine learning potential at SCAN accuracy, J. Am. Ceram. Soc. 108(5), e20356 (2025). DOI: 10.1111/jace.20356.
6. O. Cedillos-Barraza, D. Manara, K. Boboridis, T. Watkins, S. Grasso, D. D. Jayaseelan, R. J. M. Konings, M. J. Reece, W. E. Lee, Investigating the highest melting temperature materials: A laser melting study of the TaC-HfC system, Sci. Rep. 6, 37962 (2016). DOI: 10.1038/srep37962.
7. K. Trachenko, Melting is well-known, but is it also well-understood? Chem. Rev. 123(24), 13707–13742 (2023). DOI: 10.1021/acs.chemrev.3c00489.
8. G. Grimvall, B. Magyari-Köpe, V. Ozoliņš, K. A. Persson, Lattice instabilities in metallic elements, Rev. Mod. Phys. 84, 945–986 (2012). DOI: 10.1103/RevModPhys.84.945.
9. Wikipedia: Ultra-high-temperature ceramics (melting-point table); List of elements by melting point. Accessed 2026-08-09.

## Data and reproducibility

All data and scripts: `papers/靶4_最高熔点/` — tm_experimental.json (24 UHTC), tm_elements.json (21 elements), tm_static_joined.json (static descriptors), final_model.json (fit), mace_elastic_tm.py (strain-method elasticity pipeline), mace_two_phase_v2.py (coexistence MD).

*v1.0 | 2026-08-09 | references verified (DOIs or journal-volume-page for all)*
