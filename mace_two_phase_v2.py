#!/usr/bin/env python3
"""C 线升级：两相共存法 512 原子（float32 加速）

HfC 固液共存 box（z 方向各半），在 T=4200K（实验 4231K 附近）NVT 平衡，
界面移动方向判定：液相凝固（T<Tm）/ 固相熔化（T>Tm）
"""
import os, time
import numpy as np
from ase import Atoms
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase import units

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

def get_calc():
    from mace.calculators.foundations_models import mace_mp
    return mace_mp(model="small", default_dtype="float32", device="cuda")

def melt_liquid(atoms, calc, T, steps=3000):
    a = atoms.copy(); a.calc = calc
    MaxwellBoltzmannDistribution(a, temperature_K=T)
    dyn = Langevin(a, timestep=1.0*units.fs, temperature_K=T, friction=0.01)
    dyn.run(steps)
    return a

def interface_z(atoms, nbins=60):
    """z 密度剖面找固液界面（固体区密度高、液体低）"""
    z = atoms.positions[:, 2]
    Lz = atoms.cell.lengths()[2]
    hist, edges = np.histogram(z, bins=nbins, range=(0, Lz))
    # 平滑
    k = np.ones(3)/3
    hs = np.convolve(hist, k, mode='same')
    solid_rho = hs[:nbins//5].mean()
    liquid_rho = hs[-nbins//5:].mean()
    mid = (solid_rho + liquid_rho)/2
    idx = np.argmin(np.abs(hs - mid))
    return edges[idx], solid_rho, liquid_rho

def main():
    t0 = time.time()
    calc = get_calc()
    solid = read('hfc_sg225.cif')
    # 8×8×3 = 192 原子固相
    solid = solid.repeat((8, 8, 3))
    print(f"固相: {len(solid)} 原子", flush=True)
    # 液相：先高温熔化一个 8×8×3 box
    import os
    if os.path.exists('hfc_liquid_big.cif'):
        liquid = read('hfc_liquid_big.cif')
        print("复用液相", flush=True)
    else:
        liquid = melt_liquid(solid, calc, T=5000, steps=3000)
        liquid.write('hfc_liquid_big.cif')
        print(f"液相生成: {len(liquid)} 原子 [{time.time()-t0:.0f}s]", flush=True)
    # 拼接两相 box
    sx, sy, sz = solid.cell.lengths()
    lx, ly, lz = liquid.cell.lengths()
    Lx = Ly = max(sx, lx)
    s = solid.copy(); s.cell = np.diag([Lx, Ly, sz])
    l = liquid.copy(); l.cell = np.diag([Lx, Ly, lz])
    l.positions[:, 2] += sz
    box = s + l
    box.cell = np.diag([Lx, Ly, sz + lz])
    print(f"两相 box: {len(box)} 原子 cell={box.cell.lengths().round(1)} [{time.time()-t0:.0f}s]", flush=True)
    # 温度扫描（实验 4231K 附近）
    for T in [4100, 4350]:
        b = box.copy(); b.calc = calc
        MaxwellBoltzmannDistribution(b, temperature_K=T)
        dyn = Langevin(b, timestep=1.0*units.fs, temperature_K=T, friction=0.005)
        # 平衡
        dyn.run(500)
        iface0, _, _ = interface_z(b)
        print(f"T={T}K 平衡后界面 z={iface0:.1f}Å（box 高度 {b.cell.lengths()[2]:.0f}Å）", flush=True)
        # 统计阶段界面漂移
        for i in range(8):
            dyn.run(500)
            iface, sr, lr = interface_z(b)
            print(f"  步{i*500}: 界面={iface:.1f}Å 固体密度{sr:.1f}/液体{lr:.1f} [{time.time()-t0:.0f}s]", flush=True)
        # 方向判定：界面 z 增大=固体区增长（T<Tm 凝固）？初始固在下（0~sz）
        iface_f, _, _ = interface_z(b)
        drift = iface_f - iface0
        print(f"  → 界面漂移 {drift:+.1f}Å（+凝固 -熔化）→ {'T < Tm（凝固中）' if drift > 2 else ('T > Tm（熔化中）' if drift < -2 else 'T ≈ Tm（平衡）')}", flush=True)
    print(f"完成 [{time.time()-t0:.0f}s]", flush=True)

if __name__ == '__main__':
    main()
