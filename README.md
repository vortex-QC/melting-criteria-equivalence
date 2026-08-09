# Melting Criteria Equivalence and Static T_m Predictor

Reproducibility package for "Lindemann and Born Melting Criteria Are Equivalent under the Debye Model" (v1.0, 2026-08-09, Qin Chao).

## Contents

| File | Description |
|---|---|
| `熔点双判据等价_论文_EN_v1.0.md` | Manuscript (English) |
| `熔点双判据等价_论文_CN_v1.0.md` | Manuscript (Chinese) |
| `tm_experimental.json` | 24 UHTC experimental melting points (Wikipedia UHTC table, citing Cedillos-Barraza 2016) |
| `tm_elements.json` | 21 element melting points (Wikipedia element table) |
| `tm_static_joined.json` | Static descriptors (Debye temperature, bulk/shear moduli, formation energy) from Materials Project elasticity via local mirror (cross_db 8098) |
| `final_model.json` | OLS fit coefficients: Tm = 15.6·(L/1e6) + 360·Δχ − 110·VE + 2066 (R²=0.66, MAPE=13.3%, n=40) |
| `mace_elastic_tm.py` | Strain-method elastic constants with MACE-MP-0; Debye temperature; T_m prediction (HfC/HfCN) |
| `mace_two_phase_v2.py` | Solid-liquid coexistence MD (MACE) — weak-evidence support |

## Reproduce

1. Static descriptors: query `cross_db(8098)/harmonic?formula=X` (mp_elastic: debye_temperature, shear_modulus_vrh) — or any equivalent MP elastic source.
2. Fit: `final_model.json` coefficients reproduce the paper numbers on the provided JSON data.
3. MACE elasticity: `mace_elastic_tm.py` (needs venv_train env: mace-torch, ase; GPU). Strain method ±1%, Voigt extraction, eV/Å³→GPa conversion (×160.2177), Debye via (6π²N/V)^(1/3).

## Contact

Qin Chao, ORCID 0009-0006-2000-5644. Independent researcher, Xingyi Juexiao Information Consulting Center, Guizhou 562400, China.
