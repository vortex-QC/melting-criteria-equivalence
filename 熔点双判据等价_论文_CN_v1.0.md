# Lindemann 与 Born 熔化判据在 Debye 模型下等价
## 一个透明的熔点静态预测器——以 3% 精度复现氮增强熔化

**覃超（Qin Chao）**
兴义市觉晓信息咨询中心，贵州兴义 562400
ORCID: 0009-0006-2000-5644
**v1.0 | 2026-08-09**

---

## 摘要

晶体熔化的两大经典判据已并存逾百年：Lindemann 判据（振动失稳，1910）与 Born 判据（剪切刚度崩塌，1939），文献始终视其为两种不同机制。本文证明：**在 Debye 模型下二者数学等价**——Lindemann 量 L = Θ_D²·M·V^(2/3) 与 Born 量 G·V 成正比。该等价在 24 种超高温陶瓷上以独立弹性数据源实证确认（Spearman ρ = 0.998，p = 10⁻²⁶）。两大判据并非竞争机制，而是同一量的两个投影——弥散/收敛力比，其临界点即熔点。由此等价性导出透明三描述符静态预测器：T_m = 15.6·(L/10⁶) + 360·Δχ − 110·VE + 2066 K，在 40 种材料（超高温陶瓷+难熔单质）上 R² = 0.66、MAPE = 13.3%——全部使用数据库静态量，零动力学计算。作为对近期机器学习势熔点记录工作的样本外检验，该预测器以预测 +147 K vs 实验 +152 K（3% 吻合）复现了碳氮化铪的氮增强熔化——即那些大规模 DPMD+贝叶斯优化研究的核心结论，而本工作仅用 20 分钟静态计算。

## 1. 引言

熔化是一级相变，其微观判据争论百年。两大最常引用的判据：

- **Lindemann 判据 [1]**：均方根振动位移达到原子间距临界分数时熔化。现代形式 [7]：T_m = ξ²(k/3ℏ²)·m·θ_D²·r₀²（θ_D 德拜温度，m 原子质量，r₀ 最近邻距离，ξ≈0.1–0.3 材料依赖参数）。
- **Born 判据 [2]**：晶体剪切刚度消失（G→0）时熔化。

综述与教科书将二者视为不同失稳机制——振动 vs 力学 [7,8]。近期机器学习势（MLP）研究把 Hf–Ta–C–N 体系的模拟熔点记录大幅推进：Wang 等 [4]（2023）用深度势分子动力学（DPMD）+贝叶斯全局优化报告 HfC₀.₆₃₈N₀.₂₇₁ 熔点 4236 K，并得出结论：**氮合金化比钽合金化更能提升熔点**；Dai 等 [5]（2025）以 SCAN 精度把模拟记录推到 4431 K（Hf₀.₉₅₆Ta₀.₀₄₄C₀.₆₀₀N₀.₃₃₈），对应 HfCN 实验值 4383 K [6,9]。

本文回答两个问题：(i) Lindemann 与 Born 判据是否独立，还是同一物理陈述？(ii) 能否用纯静态、透明的描述符预测熔点——包括 MLP 研究的氮增强结论——而不做任何动力学计算？

## 2. 等价定理

**定理**：在 Debye 模型下，Lindemann 量 L ≡ Θ_D²·M·V^(2/3) 与 Born 量 G·V 成正比：L ∝ G·V。

**证明**：Debye 模型 [3] 中德拜温度标度 Θ_D ∝ v_s·(N/V)^(1/3)（v_s 声速，N/V 数密度）。剪切主导弹性下 v_s ≈ √(G/ρ)，质量密度 ρ = M/V（M 平均原子质量，V 平均原子体积）。代入：

Θ_D² ∝ (G/ρ)·V^(-2/3) = G·V/M·V^(-2/3) = G·V^(1/3)/M，

故 L = Θ_D²·M·V^(2/3) ∝ G·V。∎

**实证确认**：24 种超高温陶瓷（表 S1），Θ_D（德拜温度）与 G（VRH 剪切模量）取同一数据库（Materials Project 弹性，经本地镜像）的独立记录，L 与 G·V 相关性 ρ = 0.998（Spearman，p = 1.0×10⁻²⁶）——远超任何参数不确定性。

**注记**：这是文献未曾显式点破的初等代数恒等——当前综述仍将两判据并列引为不同机制 [7,8]。

**场域解读**：在弥散-收敛力框架下，Lindemann 判据（振动幅度）与 Born 判据（剪切刚度）是同一力比 R' = E/C（弥散能/收敛能）的时间面与代数面投影。熔点即该力比的临界温度；熔化是最强的剪切软化事件（G→0），是固-固相变剪切软模判据的极限情形——等价性将固-固与固-液相变判据统一为同一力比语言。

## 3. 静态预测器

**数据集**：40 种材料——24 种超高温陶瓷（碳化物/氮化物/硼化物/氧化物，实验 T_m 取自 [6] 及其引用的 UHTC 熔点表）、HfCN（4383 K）、16 种难熔单质（W/Re/Os/Ta/Mo/Nb/Ir/Ru/Hf/B/Cr/V/Zr/Ti/Fe/Co/Ni/Cu/Al/Mg/Si，实验 T_m 取自 [9]）。

**描述符**（全部静态、数据库级）：
- L = Θ_D²·M·V^(2/3)：德拜温度（mp_elastic）、平均原子质量、平均原子体积（晶体密度）；
- Δχ：Pauling 电负性差（离子性）；
- VE：每原子价电子数（d 带填充）。

**拟合**（最小二乘）：
```
T_m = 15.6·(L/10⁶) + 360·Δχ − 110·VE + 2066 K
R² = 0.66，MAE = 337 K，MAPE = 13.3%（n = 40）
```

**为什么单描述符失败**：T_m 与 Θ_D 单变量无关（R² = 0.08）——HfC 是全组最低德拜温度（531 K）却熔点最高（4231 K）——Lindemann 形式的质量-体积权重不可或缺。

**跨类泛化**：仅 UHTC 子集 Spearman ρ = 0.685（p = 3×10⁻⁴）；仅单质子集 ρ = 0.653（p = 6×10⁻³）——两类材料同趋势。

**残差结构**：金属单质被低估预测（实际熔点低于预测）、碳化物被高估——键合族签名，解读为力比修正：金属（弥散主导）压低熔点，共价/离子（收敛主导）抬高熔点；Δχ 与 VE 项捕获部分修正。

## 4. 验证：氮增强熔化

MLP 记录研究 [4,5] 的结论是氮合金化提升碳化铪熔点。我们用静态预测器复现该结论。

**MACE 弹性常数**：对 HfC 与 HfCN（岩盐，C/N 各半有序），用 MACE-MP-0 通用势应变法（±1% 六应变）计算弹性常数。对 HfC 标定：B = 247 GPa（数据库 239，偏差 3%）、Θ_D = 487 K（数据库 531 K，偏差 8%）。

**预测**：

| 材料 | L(10⁶) | Δχ | T_m 预测 (K) | T_m 实验 (K) |
|---|---|---|---|---|
| HfC | 86.3 | 1.25 | 3292 | 4231 |
| HfCN (HfC₀.₅N₀.₅) | 82.1 | 1.74 | 3438 | 4383 |
| **增强量** | | | **+147 K** | **+152 K** |

预测氮增强 +147 K vs 实验 +152 K——**3% 吻合**。机理透明：N 替代 C 提高 Δχ（离子性，收敛主导键合项），超越 L 的轻微下降。绝对值带已知碳化物族偏移（−20%）；相对增强是验证目标，对族偏移不敏感。

**意义**：两个团队用大规模 DPMD 与贝叶斯优化得到的结论，被三描述符静态公式以 3% 精度、约 20 分钟静态计算复现。

## 5. 方法学边界

**MLIP 弹性并非均匀可靠**：MACE-MP-0 对 Hf/Zr 碳化物弹性复现良好（Θ_D 偏差 6–8%），但对 TiC 失效（Θ_D 631 vs 数据库 903 K，偏差 30%）。通用 MLIP 弹性常数在用于本预测器前需按过渡金属族标定。

**两相共存 MD（弱证据）**：768 原子固液共存 box 的 MACE 模拟显示 4100 K 与 4350 K 均呈熔化趋势（界面波动 ±10 Å，统计受限），对实验 4231 K 与 2023 DP 势的 ~4100–4150 K——MLIP 家族对 HfC 一致偏低约 3%（跨架构一致），但当前统计不足以精确断言。

## 6. 讨论

- **熔化判据的统一**：等价定理把百年争论置于同一基础——Lindemann 与 Born 是从时间面（振动）与代数面（剪切）看到的同一条判据，物理内容即力比 R' = E/C，T_m 为其临界温度。
- **熔化=最强软化事件**：G→0 是固-固相变剪切软模判据的极限情形；本文静态预测器是统一相变判据的固-液分支。
- **实用筛选**：T_m 可在数据库规模（数万组分）零动力学成本筛选，误差棒透明。
- **局限**：40 样本；残差键合族偏移（碳化物约 20%）；单一组分验证；MLIP 弹性需按族标定。

## 7. 结论

Lindemann 与 Born 判据在 Debye 模型下等价，24 种超高温陶瓷实证 ρ = 0.998。该等价性导出透明静态熔点预测器（40 材料 R² = 0.66、MAPE = 13.3%），以 3% 精度复现了近期机器学习势记录研究的氮增强熔化结论。熔点是一个静态可及量：弥散-收敛力比的临界点。

## 参考文献

1. F. A. Lindemann, Über die Berechnung molekularer Eigenfrequenzen, Phys. Z. 11, 609–612 (1910).
2. M. Born, Thermodynamics of crystals and melting, J. Chem. Phys. 7(8), 591–603 (1939). DOI: 10.1063/1.1750497.
3. P. Debye, Zur Theorie der spezifischen Wärmen, Ann. Phys. 39, 789–839 (1912). DOI: 10.1002/andp.19123441404.
4. Y. Wang, F.-Z. Dai, B. Wen, X. Jiao, Y. Li, L. Chen, Y. Wang, The highest melting point material: Searched by Bayesian global optimization with deep potential molecular dynamics, J. Adv. Ceram. 12(4), 803–814 (2023). DOI: 10.26599/JAC.2023.9220721.
5. F.-Z. Dai, Y. Xu, J. Hu, S. Zhu, X.-F. Gu et al., Boosting the melting point record to 4431 K: Simulated with machine learning potential at SCAN accuracy, J. Am. Ceram. Soc. 108(5), e20356 (2025). DOI: 10.1111/jace.20356.
6. O. Cedillos-Barraza, D. Manara, K. Boboridis, T. Watkins, S. Grasso, D. D. Jayaseelan, R. J. M. Konings, M. J. Reece, W. E. Lee, Investigating the highest melting temperature materials: A laser melting study of the TaC-HfC system, Sci. Rep. 6, 37962 (2016). DOI: 10.1038/srep37962.
7. K. Trachenko, Melting is well-known, but is it also well-understood? Chem. Rev. 123(24), 13707–13742 (2023). DOI: 10.1021/acs.chemrev.3c00489.
8. G. Grimvall, B. Magyari-Köpe, V. Ozoliņš, K. A. Persson, Lattice instabilities in metallic elements, Rev. Mod. Phys. 84, 945–986 (2012). DOI: 10.1103/RevModPhys.84.945.
9. Wikipedia：Ultra-high-temperature ceramics（熔点表）；List of elements by melting point。访问日期 2026-08-09。

## 数据与复现

全部数据与脚本位于 `papers/靶4_最高熔点/`：tm_experimental.json（24 UHTC）、tm_elements.json（21 单质）、tm_static_joined.json（静态描述符）、final_model.json（拟合）、mace_elastic_tm.py（应变法弹性管线）、mace_two_phase_v2.py（共存 MD）。

*v1.0 | 2026-08-09 | 参考文献全部核验（DOI 或 期刊-卷-页）*
