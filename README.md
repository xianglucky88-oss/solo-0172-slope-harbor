# Slope Harbor

导数观测驱动的贝叶斯积分。将带噪点值和方向导数融合为核后验，以分区求积交付区域总量、跨区域协方差及对比。

## 快速运行

在 Node.js 20.20.2 下验证，使用 ESM 和 Node.js 标准库。进入本仓目录即可运行。

```bash
npm run build
npm run demo
```

`npm run demo` 每行输出一条 JSON，包含工作流名和实际结果。合成输入在 `examples/workflows.js`，库入口为 `src/index.js`。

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

## 校准归属与留出批双解释评价

同一轮校准的仪器测量多个试样时，拟合一个空间场并做留出预测，无法判断一批新读数是否沿用原校准。`src/calibration` 把每个区域总量与每个校准批的零均值高斯偏移建模为潜变量，读数是区域量的线性算子加上“有符号系数 × 校准偏移”与独立高斯噪声。

两种解释共用同一套已拟合潜变量后验：

- `inherited`（沿用指定校准）：留出读数引用研究中已登记的校准批偏移。
- `newCalibration`（全批一次新的独立校准）：全部留出读数共用一个新的零均值高斯偏移，与既有校准批独立，方差由调用方给定。

公开入口见 `src/calibration/index.js`，由主导出 `src/index.js` 转出。`createCalibrationCase(config)` 返回的句柄支持分批、乱序揭晓，并对同一已揭晓集合给出两解释的联合对数得分、分差、可信度、其余读数的联合预测（含按可信度的模型平均）、按登记顺序的逐条前缀轨迹、触发候选，以及不可变发布版本。

| 工作流 | 单项命令 | 结果 |
| --- | --- | --- |
| 双解释联合后验与得分 | `npm run calibration -- calibration` | 链式单步得分之和等于联合对数密度 |
| 分批/乱序一致性 | `npm run calibration -- batching` | 容差内区域后验、预测、得分一致，判定与身份相同 |
| 触发候选 | `npm run calibration -- trigger` | 解析触发概率与网格积分一致，并列按登记顺序 |
| 去重与冲突保留 | `npm run calibration -- conflicts` | 相同回传只计一次，冲突指出来源并保留上次有效报告 |
| 发布版本回溯 | `npm run calibration -- versions` | 确认后仍可取回原区域后验与历史版本预测 |

关键约定：

- 可信度用调用方给出的两解释先验概率（自动归一化），门槛须满足 `0.5 < threshold <= 1`。
- 同一读数相同回传只计一次；冲突回传记录来源并保留上次有效报告。
- 固定拟合与留出记录后，改变交接批次不改变同一已揭晓集合的身份、判定、后验、预测与得分；`compareIngestionPaths` 按调用方给定的绝对与相对容差核对，并报告首个偏离整批参考的读数及协方差涉及的读数对。
- 标准正态 CDF 采用 Abramowitz & Stegun 7.1.26，最大绝对误差 1.5e-7。
