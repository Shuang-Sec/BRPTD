# 离线文献对照的适用范围与复核方法

Chen 等研究离散标注。Huang 等研究连续传感器量。下面分别核验条件变错率与累计真值估计误差，两组结果不合并排名。所有处理只读取本地公开数据或半合成面板，方法本身不联网，也不访问线上服务。

## 运行

Python 3.10 及以上，安装项目已有依赖。连续分支接受仓库既有原始数据目录，二元分支接受 [作者公开仓库的指定提交](https://github.com/yongqiangyang/SubPac/tree/b30cf316ab48353cf837d8c0526a87f072d802a8) 的数据根目录。二元分支只需要其 datasets 与 outputPoisonAnswer 内的 CSV。第三方代码、原始数据和逐人轨迹不随本仓库分发。复现实验须自行取得可使用的原始数据并遵循来源条款。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m brptd.literature --data data/raw --output artifacts/literature --jobs 4
python -m brptd.literature --subpac data/SubPac --output artifacts/literature --jobs 4
python -m pytest -o addopts="" -q tests/literature --cov=brptd.literature --cov-report=term-missing
```

两个分支可单独执行或同时传入两个数据目录。已存在的同名结果目录会被拒绝，重复运行请选新目录。撤回时只需移除本次创建的输出及新模块，原始观测无需迁移。

## 连续量真值发现

使用 Huang、Pan 和 Gong 的 [GLOBECOM 2019 论文](https://doi.org/10.1109/GLOBECOM38437.2019.9013890) [公开全文](https://par.nsf.gov/servlets/purl/10183060) 中算法 1、算法 2 和式 (3b)、(4)。按当前轮存在的工人生成同一份连续量输入，然后将其交给所有聚合器。这里只复核该文的污染算法，未实现其额外防御。以下设置明确了与原研究的差别。

- 原文的对象映射到同一时刻的标准化特征。每轮独立求解，只使用当轮到场的诚实观测，先计算干净 CRH 结果。该知识条件比普通外部观察者更强。被测聚合器既不提供反馈，也不向构造过程传递评估真值。所有恶意向量均在诚实各坐标范围内，分箱与提交值一致。验证是数值语义下的一致声明。
- 每个 CRH 子问题从等初权开始，以标准化平方距离计算负对数权重，距离下限 10⁻¹²。初值按固定种子从各坐标可行区间均匀抽取。采用原文式 (4) 的冻结权重更新，步长 1，再投影到式 (3b) 的区间。内层检查相邻两次估计，外层检查相邻两次报告，两处都以最大绝对变化小于 10⁻⁷ 为停止条件，最多 150 和 16,384 次。保留触顶信息。收敛不表示取得全局最优解。
- 每个数据集保留 4 个扩展时间折，每折 5 个不重叠的 100 轮块。训练期拟合与评估相隔 15 轮。IBRL 选 50 人并要求每轮至少 70% 出席，BMAQ 用全部 12 站，至少 80% 出席。原始未污染观测的逐维中位数形成参考序列，半合成诚实报告沿用主实验噪声和种子。IBRL 名义比例 10%、20%、30%、40%、50% 对应 5、10、15、20、25 人。BMAQ 对应 1、2、4、5、6 人。另报实际出席者比例。
- 单雾节点，训练中心初始化，K=8192，表 IV 的冻结参数，不启用按出席归一化。每种方法在同一报告与掩码上运行。经典对照为均值、中位数和每侧 5%、10%、20% 的逐维截尾均值。另用七个原项目基线，TDADP 与 RCTD 保持项目的批处理模式，其他算法按各自在线接口执行。TGTD 仅读公开身份、分组种子与轮次信息。
- 每种配置先算单块标准化 cRSE，再对 20 块等权平均。difference 为当前方法减 BRPTD 的配对差，正值表示 BRPTD 误差更小。每折 5 块视为一个簇，穷举 4 簇有放回抽取 4 簇的 256 个有序结果，取均值的 2.5%、97.5% 分位。只有 4 个簇且训练期重叠，这些描述性区间不保证独立抽样覆盖率，未对多次比较做校正。

每个数据集的 metadata.json 记录哈希、种子、时间与配置。trials.csv、summary.csv 给出逐块配对值及聚合。block 文件是每项任务的单独副本。trial 开头的 NPZ 保留 13 条预测轨迹、有效更新掩码、输入、真值、迭代步数和 CRH 位移。只以 allow_pickle=False 打开。该位移用于诊断替代模型，与被测算法相对参考值的误差分开计算。

## 离散标注的原始输入重放

[Chen 等的 IJCAI 2023 论文](https://www.ijcai.org/proceedings/2023/332)研究未知标签聚合模型下的实例选择与标注。作者的[实验一入口](https://github.com/yongqiangyang/SubPac/blob/b30cf316ab48353cf837d8c0526a87f072d802a8/exp1_proportion_of_malicious_workers.py)调用已生成的标注，[绘图文件](https://github.com/yongqiangyang/SubPac/blob/b30cf316ab48353cf837d8c0526a87f072d802a8/plot/exp1.py)将 POAC 标为 SubPac。复核这组输出无需重新训练替代模型。原文另含 ER，实验一入口与已发布的对应输出仅覆盖 Temp、RTE、Sentiment。

1. 沿用作者的 5 名额外标注者、EM 替代模型、全部普通标注可见、种子 1 和 15% 到 45% 每 5 个百分点一档的每人题目预算。读取 POAC、TIA、Flip 和 Rand 的 84 份标注矩阵，逐份验证既有工人的标注与缺席记录未改变。该预算与连续实验的恶意人数比例含义不同。
2. 依[作者的二元 EM 判别](https://github.com/yongqiangyang/SubPac/blob/b30cf316ab48353cf837d8c0526a87f072d802a8/attackedMethods/c_EM/method.py)设置初始正确率 0.7、均匀类别先验及 20 次迭代，另算多数票。按[原评分脚本](https://github.com/yongqiangyang/SubPac/blob/b30cf316ab48353cf837d8c0526a87f072d802a8/utils.py)以干净聚合答对的题为分母，污染后答错的题为分子，平手判为 1。分母随方法而变，故同时报告前后准确率。
3. BRPTD 二元适配把每道题当作一轮，保留标注身份和缺席，值域 [0,1]，初值 0.5，阈值 0.5，沿用 IBRL 参数和 K=8192。干净与污染路径使用相同的注册人数，额外身份在干净路径中全部缺席。无有效更新时保留旧估计并记录。题号顺序没有传感器时间含义，另对预算 30% 的同一份 SubPac 标注做 20 个固定种子的配对重排。这里只检验题序敏感性，不能将它解释成 20 个独立污染样本。
4. subpac/original_order.csv 记录每组输入哈希、题目与标注预算、前后准确率和条件变错率。三个 NPZ 保留原序逐题判决。permutations.csv 与 order_sensitivity.csv 分别给出重排结果及范围。该适配的标签迁移结果只能说明这些题目上的行为。

## 来源筛选记录

2026-12-12 以 “Chen SubPac IJCAI 2023 GitHub label aggregation”、论文题名与作者仓库路径查作者脚本及输入。以 “Miao poisoning attacks truth discovery crowdsensing” 核对 [Miao 等 MobiHoc 2018 原文](https://clmiao.github.io/files/papers/MobiHoc2018Chenglin.pdf) 的第 4 节和算法 2。其优化内部虽用连续概率向量，最终选择离散答案。为直接评价连续读数，以 “continuous truth discovery data poisoning CRH Huang Pan Gong” 检索并核对上述 GLOBECOM 论文，依据连续观测模型、明确约束和完整算法选用。这里未把 Miao 等的分类方法称作连续量算法，也未把本实验的映射和数据集视为原论文结果。
