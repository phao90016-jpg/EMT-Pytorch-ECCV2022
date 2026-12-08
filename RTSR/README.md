# RTSR 复现（WCNC 2023）

> *Real-Time Super-Resolution: A New Mechanism for XR over 5G-Advanced*（IEEE WCNC 2023）
> 的复现工程：**算法层**（轻量超分 + 在线训练）+ **网络层**（ns-3 + 5G-LENA，21 cell / 100 MHz / DDDSU）。

## 结论速览

| 指标 | 论文 | 本复现 |
|---|---|---|
| **阶段一**：6 UE/cell 满意率（传统 / RTSR）| 都 >90% | **96.83% / 99.21%** ✅ |
| **阶段一**：12 UE/cell 满意率 | 都 >90% | 传统 **2.78%** / RTSR **88.10%** ⚠️ 传统提前崩 |
| **阶段一**：容量（12 UE/cell）| ~350 Mbps | **197.5 Mbps**（MAC）/ **183.4**（净荷），TDMA + 模拟波束的天花板 |
| **阶段一**：MCS 分布 | — | 98.7% 的 TB 已用最高 MCS 28（256QAM）|
| **阶段一**：OFDMA | — | ❌ 不可行：BLER 27%，旁瓣比主瓣低 13.8 dB |
| **阶段一**：OFDMA 根因 | — | 所有 UE 共享空波束编号 → 1 个波束组 → 11 UE/符号（详见 `docs/stage1/07`）|
| **阶段一**：量化波束后 | — | BLER 27.6% → 2.3%（与 TDMA 持平），但有效吞吐仍输 TDMA 23%（详见 `docs/stage1/08`）|
| **阶段一**：数字波束（阶段 B）| — | ❌ **决定不做**：最多追平 TDMA，且到不了 350 |
| **阶段二**：6 UE/cell 满意率 | 都 >90% | **92.06% / 94.97%**（1000 s × 3 种子）✅ |
| **阶段二**：12 UE/cell 满意率 | 都 >90% | **90.87% / 95.90%** ✅ |
| **阶段二**：23 UE/cell 满意率 | RTSR 明显优 | **传统 78.12% / RTSR 93.93%（+15.8 pp）** ✅ |
| **阶段二**：传统拐点 | 17–18 | **14.8**（左移约 3）🟡 |
| **阶段二**：RTSR 拐点 | 23 | **>23**（23 点仍 93.93%）✅ |
| **阶段二**：90% 满意容量 | ~350 Mbps | **≈296 Mbps**（低 15%）🟡 |

> ✅ **容量已重算（2026-11-19）**：MAC 字节计数器的去重键曾碰撞，`scheduled_bytes` 系统性少算 20–35%。
> 修复后重跑 6 个点，12 UE/cell 的交付吞吐为 **197.5 Mbps/cell（MAC）/ 183.4（净荷）**，
> 全表与三个「硬容量上限」的权威定义见 [`docs/stage1/03_结果与对照.md`](docs/stage1/03_结果与对照.md) §4.3。
> 旧文档/历史小节里出现的 **191 Mbps 是修复前口径**，已被该表取代。
>
> ⚠️ **口径提示（2026-11-19）**：系统级仿真器**未建模 TDD 时隙结构**，阶段二/三的满意率与承载吞吐都按「全下行」口径算。按 DDDSU（×0.7）折算的对照数字见 [`docs/stage3/03_总结.md`](docs/stage3/03_总结.md) 第 12 节。

**一句话**：两阶段互补——阶段一（ns-3，6 s）复现趋势并把拐点左移的根因定位到
**TDMA 调度器 + 模拟波束约束**（11 条提容量路径全部实测无效，见
[`docs/stage1/06_ns3容量探查.md`](docs/stage1/06_ns3容量探查.md)）；阶段二（`sl/`，
1000 s × 3 种子，36 条）把 90% 满意容量推到 **≈296 Mbps**，在 23 UE/cell 处得到
**传统 78.12% vs RTSR 93.93%**，复现了论文的核心结论。

> 阶段二的数据全部是 2026-11-17 完成的 1000 s × 3 种子正式结果
> （`sl/results/m6/summary_m6.csv`）。2026-11-10 的旧数据（满意率 39–80%、容量 399）
> 已被模型修复作废，归档在 `sl/results/m6_icic0/`。

![阶段二 Fig.5](docs/figs/m6_fig5.png)

![Fig.5 与 Fig.6](docs/figs/p6_fig5_fig6.png)

## 文档导航

文档按**两个阶段**分开放，另有跨阶段的答辩材料。总索引见 [`docs/README.md`](docs/README.md)。

**阶段一：ns-3 + 5G-LENA（6 s 高保真）**

| 文档 | 内容 |
|---|---|
| [`stage1/01_论文与场景.md`](docs/stage1/01_论文与场景.md) | 论文参数逐项对照（唯一参数权威版）|
| [`stage1/02_实现与偏差.md`](docs/stage1/02_实现与偏差.md) | 实现决策、满意率口径、**14 条偏差总表**、踩坑清单 |
| [`stage1/03_结果与对照.md`](docs/stage1/03_结果与对照.md) | ns-3 结果数字与论文对照（唯一数字权威版）|
| [`stage1/04_执行手册.md`](docs/stage1/04_执行手册.md) | 编译、运行、看进度、排错 |
| [`stage1/05_FSR口径说明.md`](docs/stage1/05_FSR口径说明.md) | **FSR 判在哪一层、怎么算**（唯一口径权威版）|
| [`stage1/06_ns3容量探查.md`](docs/stage1/06_ns3容量探查.md) | 容量探查全过程（31 节，含去重 bug 重算）|
| [`stage1/07_OFDMA根因验证.md`](docs/stage1/07_OFDMA根因验证.md) | OFDMA 失败的根因验证 |
| [`stage1/08_阶段A量化波束结果.md`](docs/stage1/08_阶段A量化波束结果.md) | 量化波束网格实验（阶段 A）|
| [`stage1/09_容量扩展失败复盘.md`](docs/stage1/09_容量扩展失败复盘.md) | **提容量路径为什么全部无效**（16 条按因果归 6 类）|

**阶段二：系统级仿真器（1000 s 统计）**

| 文档 | 内容 |
|---|---|
| [`stage2/01_设计说明.md`](docs/stage2/01_设计说明.md) | 索引到 [`sl/README.md`](sl/README.md)（10 个未定假设、两档标定）|
| [`stage2/02_结果与对照.md`](docs/stage2/02_结果与对照.md) | **M6 正式结果**、两阶段对照图、与论文的诚实对照 |
| [`stage2/03_路线与后续.md`](docs/stage2/03_路线与后续.md) | 两阶段路线状态、未完成清单 |

**阶段三：容量与 FSR 拉齐论文（进行中）**

| 文档 | 内容 |
|---|---|
| [`stage3/README.md`](docs/stage3/README.md) | 三个目标与当前差距 |
| [`stage3/01_差距分析.md`](docs/stage3/01_差距分析.md) | 容量上限推导、论文口径推断、FSR 天花板根因 |
| [`stage3/02_实验计划.md`](docs/stage3/02_实验计划.md) | P0–P4 任务、验收标准、机时预算 |
| [`stage3/03_总结.md`](docs/stage3/03_总结.md) | **阶段三总结**（可独立阅读）|
| [`sl/README.md`](sl/README.md) | 系统级仿真器设计 + 10 轮迭代记录（代码目录内）|

**跨阶段**

| 文档 | 内容 |
|---|---|
| [`docs/README.md`](docs/README.md) | 文档总索引（按"我想查什么"编排）+ **术语表**（SL/LD/SR/TB/PDB/FSR）|
| [`docs/05_答辩材料.md`](docs/05_答辩材料.md) | 一页纸提纲 + 详稿 + 预设问答 |
| [`docs/06_FSR视角结果.md`](docs/06_FSR视角结果.md) | **FSR 指标的两阶段对照**（与满意率的关系）|
| [`docs/07_DNN算力基线.md`](docs/07_DNN算力基线.md) | **超分推理实测耗时**（决定 DNN 联仿的规模）|
| [`docs/08_DNN联仿方案.md`](docs/08_DNN联仿方案.md) | **带 DNN 的仿真方案**：判据、三种方案、推荐路径 |
| [`docs/09_端侧算力对FSR的影响.md`](docs/09_端侧算力对FSR的影响.md) | **算力约束下的有效 FSR**：GPU 打 8.1 折、CPU 打 0.017 折 |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | **文档结构调整记录** |
| [`algorithm/README.md`](algorithm/README.md) | 算法层工具与脚本 |

## 目录结构

```
RTSR/
├── README.md              ← 结论速览 + 文档导航
├── docs/
│   ├── README.md          文档总索引
│   ├── CHANGELOG.md       结构调整记录
│   ├── stage1/            阶段一：ns-3（01-09）
│   ├── stage2/            阶段二：系统级仿真器（01-03）
│   ├── 05_答辩材料.md     跨阶段
│   └── figs/              所有图
├── sl/                    阶段二代码 + 设计文档 + 结果
├── rtsr-simulation.cc     阶段一主仿真
├── rtsr-frame-agents.h    阶段一帧源/帧宿
├── layer_stats.py         阶段一五层账本
├── scripts/               运行与校验脚本
├── results/p6/            阶段一 10 条 run
├── algorithm/             算法层（EDSR）
└── archive/               历史材料
```

## 快速开始

```bash
# 1) 编译（只需一次）
cd ~/code/ns-allinone-3.39/ns-3.39
./ns3 configure --build-profile=optimized && ./ns3 build

# 2) 跑一批（并行 3 路）
cd ~/code/EMT-Pytorch-ECCV2022
setsid nohup bash RTSR/scripts/p6_run_parallel.sh \
  RTSR/scripts/p6_manifest_batch2.txt 3 > /tmp/p6.log 2>&1 &

# 3) 看进度
bash RTSR/scripts/p6_status.sh
```

详见 [`docs/04_执行手册.md`](docs/stage1/04_执行手册.md)。

## 文档规则

1. **一个事实只在一处定义**，其他地方用链接引用；
2. 参数 → `01`；实现与偏差 → `02`；数字 → `03`；操作 → `04`；讲稿 → `05`；计划 → `06`；
3. 数字必须能从 `results/p6/summary2.csv` 复算出来，不手抄。
