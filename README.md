# Slope Harbor

导数观测驱动的贝叶斯积分。将带噪点值和方向导数融合为核后验，以分区求积交付区域总量、跨区域协方差及对比。

## 快速运行

在 Node.js 20.20.2 下验证，使用 ESM 和 Node.js 标准库。进入本仓目录即可运行。

```bash
npm run build
npm run demo
```

`npm run demo` 每行输出一条 JSON，包含工作流名和实际结果。合成输入在 `examples/workflows.js`，库入口为 `src/index.js`。

## 分区片段批量预测

同一个已拟合场可接收一批按区域身份（`regionId`）分次送达的带符号矩形片段。`fitIntegral().regions(fragments, options)` 在同一拟合系统上汇齐片段，按各处净权重交付：

- 每个区域的后验均值与任意两区域的协方差；
- 按区域身份指定的线性对比（`contrasts`）与同种子可复现的联合样本（`draws`）；
- 两档求积精度（默认阶数 4 与 8）对整矩形同档参考的复核，使用调用方给定的绝对与相对容差；
- 首次失配的档位与区域/区域对定位，以及从低档到高档仍超过变化门槛的量（即使均值稳定也单列）；
- 高档超出节点预算时标记 `precisionConfirmed: false`、原因 `high-tier-unavailable`，不静默信任低档；
- 完全相消区域的均值、协方差和样本精确为零；重复引用同一区域共享同一次抽样值。

```bash
npm run demo:fragments   # 切分/重排/相消/抽样/预算/内存端到端演示
npm test                 # 独立测试套件（16 项）
```

内存计量单列系统、输入与输出驻留（`memory.residency`），预测阶段的峰值额外工作内存（`memory.working`）随同一逻辑区域批的片段数增长低于平方——协方差以片段对流式双积分计算，从不保留片段对节点矩阵，实测峰值在固定系统、区域数、维数和精度预算下为常量。


## 输入与运行结果

一至三维区域边界、点值或方向观测、噪声方差、每轴长度、先验均值。

| 工作流 | 单项命令 | 结果 |
| --- | --- | --- |
| 区域联合量 | `npm run demo -- integral` | 相邻区合并满足均值和方差可加恒等式 |
| 阶数精度对照 | `npm run demo -- refinement` | 报告阶数、节点数及均值和协方差差 |
| 区域线性对比 | `npm run demo -- contrast` | 均值与方差均为零 |
| 相关后验抽样 | `npm run demo -- draws` | 重复区域在每次抽样完全一致 |
| 后验边缘区间 | `npm run demo -- bands` | 区间宽度为四倍标准差 |
| 点值与方向算子 | `npm run demo -- direction` | 缩放方向时均值与互协方差相应缩放 |
| 独立观测评价 | `npm run demo -- holdout` | 返回有限测量损失 |
| 逐条留一 | `npm run demo -- leaveone` | 留一均值和测量方差一致 |
| 因子稳定性和似然 | `npm run demo -- factor` | 触发抖动且重构误差小于 1e-8 |

部署形态为进程内库。项目规格见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。合成演示覆盖公开接口和代表性边界，独立测试套件后续建设。
