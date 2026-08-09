#!/usr/bin/env python3
"""MACE 弹性应变法：HfC 标定 + HfCN 预测 → 静态判据 T_m

应变法：
  3 正应变 + 3 剪切应变（±1%）→ 应力 → 弹性常数 C11/C12/C44
  → B = (C11+2C12)/3, G_v/G_r → VRH 平均
  → Debye 温度（Anderson 1963）→ 静态判据 Tm = 14.8·L/1e6 + 425·Δχ + 1484
"""
import os, time
import numpy as np
from ase.io import read
from ase.build import make_supercell
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
KB = 1.380649e-23
HBAR = 1.054571817e-34
NA = 6.02214076e23
amu_kg = 1.66053906660e-27

def get_calc():
    from mace.calculators.foundations_models import mace_mp
    return mace_mp(model="small", default_dtype="float64", device="cuda")

def elasticity(atoms, calc):
    """应变法弹性常数"""
    atoms.calc = calc
    C = np.zeros((6, 6))
    strains = []
    # Voigt: xx, yy, zz, yz, xz, xy
    for i in range(6):
        for sign in [1, -1]:
            e = np.zeros((3, 3))
            if i < 3:
                e[i, i] = sign * 0.01
            else:
                j, k = {3: (1, 2), 4: (0, 2), 5: (0, 1)}[i]
                e[j, k] = e[k, j] = sign * 0.01 / 2
            strains.append(e)
    cell0 = atoms.cell.copy()
    s0 = atoms.get_stress(voigt=False)

    def voigt(s):
        return np.array([s[0,0], s[1,1], s[2,2], s[1,2], s[0,2], s[0,1]])

    sv0 = voigt(s0)
    eps_voigt = []
    for e in strains:
        ev = np.array([e[0,0], e[1,1], e[2,2], 2*e[1,2], 2*e[0,2], 2*e[0,1]])
        eps_voigt.append(ev)
    for i, e in enumerate(strains):
        a = atoms.copy()
        a.cell = cell0 @ (np.eye(3) + e)
        a.positions = a.get_scaled_positions() @ a.cell
        a.calc = calc
        s = a.get_stress(voigt=False)
        ds = voigt(s) - sv0
        # C[:, m] += ds / eps_m（每应变对给一列方程）
        for m in range(6):
            if abs(eps_voigt[i][m]) > 1e-9:
                C[:, m] += ds / eps_voigt[i][m]
    return C * 160.21766208 / 2.0, None

def debye_from_elastic(B, G, rho, M_amu_per_atom, n_atoms_per_cell, V_cell_m3):
    """Anderson 1963：Θ_D 从 B/G/ρ 推"""
    v_l = np.sqrt((B + 4/3*G) * 1e9 / (rho * 1e3))  # m/s
    v_t = np.sqrt(G * 1e9 / (rho * 1e3))
    v_m = (1/3 * (2/v_t**3 + 1/v_l**3))**(-1/3)
    # N/V：每 m³ 的原子数
    N_V = n_atoms_per_cell / V_cell_m3
    Theta_D = HBAR / KB * v_m * (6 * np.pi**2 * N_V)**(1/3)
    return Theta_D, v_l, v_t

def main():
    t0 = time.time()
    calc = get_calc()
    # --- HfC 标定 ---
    hfc = read('hfc_sg225.cif').repeat((2, 2, 2))
    C, V0 = elasticity(hfc, calc)
    C = (C + C.T) / 2
    # 对称化提取（立方：C11=C22=C33, C12=C13=C23, C44=C55=C66）
    C11 = np.mean([C[0,0], C[1,1], C[2,2]])
    C12 = np.mean([C[0,1], C[0,2], C[1,2], C[1,0], C[2,0], C[2,1]])
    C44 = np.mean([C[3,3], C[4,4], C[5,5]])
    B = (C11 + 2*C12) / 3
    Gv = (C11 - C12 + 3*C44) / 5
    Gr = 5 * (C11-C12)*C44 / (4*C44 + 3*(C11-C12))
    G = (Gv + Gr) / 2
    rho = hfc.get_masses().sum() * amu_kg / (hfc.get_volume()*1e-30) / 1e3  # g/cm³
    ThD, vl, vt = debye_from_elastic(B, G, rho, 95.25, len(hfc), hfc.get_volume()*1e-30)
    print(f"HfC: C11={C11:.0f} C12={C12:.0f} C44={C44:.0f} GPa", flush=True)
    print(f"  B={B:.0f} G={G:.0f} GPa (mp_elastic: B=239 G=177)", flush=True)
    print(f"  Θ_D={ThD:.0f}K (mp_elastic: 531K)", flush=True)
    print(f"  [{time.time()-t0:.0f}s]", flush=True)

    # --- HfCN（岩盐 C/N 各半）---
    st = Structure.from_file('hfc_sg225.cif')
    # 2×2×2 超胞
    st.make_supercell([2, 2, 2])
    # 阴离子位（C）一半换 N
    n_c = sum(1 for s in st.species if s.symbol == 'C')
    cn = 0
    for i, s in enumerate(st.species):
        if s.symbol == 'C' and cn < n_c // 2:
            st.replace(i, 'N'); cn += 1
    from ase.io import write as ase_write
    from pymatgen.io.ase import AseAtomsAdaptor
    hfcn = AseAtomsAdaptor.get_atoms(st)
    hfcn.calc = calc
    e0 = hfcn.get_potential_energy()
    C2, V0_2 = elasticity(hfcn, calc)
    C2 = (C2 + C2.T) / 2
    # 非严格立方（C/N 有序排列破坏立方）——用一般公式
    C11_ = np.mean([C2[0,0], C2[1,1], C2[2,2]])
    C12_ = np.mean([C2[0,1], C2[0,2], C2[1,2], C2[1,0], C2[2,0], C2[2,1]])
    C44_ = np.mean([C2[3,3], C2[4,4], C2[5,5]])
    B2 = (C11_ + 2*C12_)/3
    Gv2 = (C11_ - C12_ + 3*C44_)/5
    Gr2 = 5*(C11_-C12_)*C44_/(4*C44_+3*(C11_-C12_))
    G2 = (Gv2+Gr2)/2
    rho2 = hfcn.get_masses().sum()*amu_kg/(hfcn.get_volume()*1e-30)/1e3
    M2 = hfcn.get_masses().sum()/len(hfcn)  # amu/atom
    ThD2, _, _ = debye_from_elastic(B2, G2, rho2, M2, len(hfcn), hfcn.get_volume()*1e-30)
    V_atom = M2 / rho2
    L2 = ThD2**2 * M2 * V_atom**(2/3)
    dchi = 1.74  # Hf-N
    Tm_pred = 14.8*(L2/1e6) + 425*dchi + 1484
    print(f"\nHfCN (HfC0.5N0.5): E0={e0/len(hfcn):.3f} eV/atom", flush=True)
    print(f"  C11={C11_:.0f} C12={C12_:.0f} C44={C44_:.0f} GPa", flush=True)
    print(f"  B={B2:.0f} G={G2:.0f} GPa ρ={rho2:.2f} g/cm³", flush=True)
    print(f"  Θ_D={ThD2:.0f}K M={M2:.1f} amu", flush=True)
    print(f"  L={L2/1e6:.1f}×10⁶ → T_m预测={Tm_pred:.0f}K", flush=True)
    print(f"  实验 HfCN=4383K / 2025 计算 4431K（Hf0.956Ta0.044C0.600N0.338）", flush=True)
    print(f"  [{time.time()-t0:.0f}s]", flush=True)

if __name__ == '__main__':
    main()


def batch_predict():
    """族内氮提升普适性：ZrC/ZrCN/TiC/TiCN"""
    import numpy as np
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    calc = get_calc()
    results = {}
    for base, metal in [('ZrC', 'Zr'), ('TiC', 'Ti')]:
        st = Structure.from_file(f'../hfc_sg225.cif') if False else None
        # 用 pymatgen 从组成构建岩盐（取 HfC 结构换金属）
        import re as _re
        from pymatgen.core import Composition
        st = Structure.from_file('hfc_sg225.cif')
        # 替换 Hf->金属
        st = st.copy()
        for i, sp in enumerate(st.species):
            if sp.symbol == 'Hf':
                st.replace(i, metal)
            if sp.symbol == 'C':
                st.replace(i, 'C')  # 保留 C
        st.make_supercell([2, 2, 2])
        # 半 C 换 N
        n_c = sum(1 for s in st.species if s.symbol == 'C')
        cn = 0
        for i, s in enumerate(st.species):
            if s.symbol == 'C' and cn < n_c // 2:
                st.replace(i, 'N'); cn += 1
        atoms = AseAtomsAdaptor.get_atoms(st)
        atoms.calc = calc
        e0 = atoms.get_potential_energy() / len(atoms)
        C, _ = elasticity(atoms, calc)
        C = (C + C.T) / 2
        C11 = np.mean([C[0,0], C[1,1], C[2,2]])
        C12 = np.mean([C[0,1], C[0,2], C[1,2], C[1,0], C[2,0], C[2,1]])
        C44 = np.mean([C[3,3], C[4,4], C[5,5]])
        B = (C11 + 2*C12)/3
        Gv = (C11 - C12 + 3*C44)/5
        Gr = 5*(C11-C12)*C44/(4*C44+3*(C11-C12))
        G = (Gv+Gr)/2
        rho = atoms.get_masses().sum()*amu_kg/(atoms.get_volume()*1e-30)/1e3
        M = atoms.get_masses().sum()/len(atoms)
        ThD, _, _ = debye_from_elastic(B, G, rho, M, len(atoms), atoms.get_volume()*1e-30)
        V_at = M/rho
        L = ThD**2 * M * V_at**(2/3)
        name = f"{metal}C" if cn == 0 else f"{metal}CN"
        results[name] = {'B': B, 'G': G, 'ThD': ThD, 'L': L/1e6, 'E0': e0}
        print(f"{name}: B={B:.0f} G={G:.0f} Θ_D={ThD:.0f} L={L/1e6:.1f}E6 E0={e0:.3f}", flush=True)
    import json
    json.dump(results, open('batch_elastic.json','w'), indent=1)
    print("落盘 batch_elastic.json", flush=True)

if __name__ == '__main__' and os.environ.get('BATCH') == '1':
    batch_predict()
