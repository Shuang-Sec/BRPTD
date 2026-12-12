# BRPTD

BRPTD 是面向参与式群智感知的鲁棒与隐私保护真值发现研究实现，提供本地数据处理、攻击模拟、鲁棒真值估计、残差分桶和密码学证明验证。

## 配对复验入口

新实验从[矩阵运行与复核](docs/evaluation.md)开始。各方法共享输入，固定分箱与主要参数，100 轮评估块互不重叠。按研究问题还可直接查阅[多噪声与恢复](docs/stress.md)、[分箱披露](docs/bin-privacy.md)、[文献对照](docs/literature.md)、[密文绑定与双范围证明](docs/range-proof.md)和[多雾节点串行计时](docs/round-costs.md)。

[重复参与的异质设备](docs/fleet.md)采用另外的评价时段，配对比较不同来源精度、间歇与持续偏移、两种分箱以及打乱身份关联后的估计误差。

[跨误差类型复验](docs/replication.md)在相同时间块重新生成四组样本，比较固定估计器在五类误差中的最大平均误差，并逐项报告原表筛出的场景能否复现。

数值重放、原生证明抽检和包含部分解密的整轮实测分别记录。历史命令和配置继续保留。复现当前矩阵应使用上述入口，勿将旧命令的默认值混入新批次。

## 功能

- **五种攻击**：Bias、Drift、Spike、Flip、Fang。
- **CIBP 场景**：支持偏置和尖峰两种载荷，以及伪装阶段到爆发阶段的切换。
- **BRPTD 核心**：实现 PP-CH 筛选、可靠性更新、真值估计和残差分桶。
- **对比算法**：包含 EPTD、TDADP、Opt-TF、BLIND-TD、RCTD、TGTD、IP-TD 七个外部方法。
- **证明验证**：通过 Python 接口和 Rust 原生后端完成 Ristretto255、密文绑定及残差分桶证明相关操作。
- **数据支持**：读取 IBRL、BMAQ 和 Stock 的本地输入，生成实验场景及 CSV、JSON 输出。

五攻击比较包含 BRPTD 与七个外部方法，共八个方案。

CIBP 比较包含下列三种 BRPTD 机制及七个外部方法，共十项：

| 机制 | 含义 |
| --- | --- |
| `proof_on_forged` | 伪造绑定场景，开启绑定验证 |
| `proof_off_forged` | 相同伪造场景，关闭绑定验证，用于机制对照 |
| `proof_on_consistent` | 证明材料与投毒报告保持一致，开启绑定验证 |

## 环境与安装

完整运行流程面向 Linux，Python 版本要求为 3.10 及以上。以下锁文件安装流程以 Python 3.10 为基准。

构建原生证明后端还需要 Rust 1.85 及以上版本、Cargo 和 C 编译工具链。

克隆仓库并创建虚拟环境：

```bash
git clone https://github.com/Shuang-Sec/BRPTD.git
cd BRPTD

python3.10 -m venv .venv
source .venv/bin/activate
```

安装已锁定的运行和开发依赖，再安装项目：

```bash
python -m pip install --require-hashes -r requirements-dev.lock
python -m pip install --no-build-isolation --no-deps -e .
```

`requirements.lock` 保存运行依赖，`requirements-dev.lock` 同时包含测试、静态检查和构建工具。

需要执行真实密码学证明或完整测试时，构建并安装原生后端：

```bash
cd native/ristretto_backend
maturin develop --release --locked
cd ../..
```

## 数据准备

通过 `--data-path` 指定本地输入。

| 数据集 | `--dataset` | `--data-path` 指向 |
| --- | --- | --- |
| IBRL | `ibrl` | 原始传感器 TXT 文件 |
| BMAQ | `bmaq` | 包含十二个站点 CSV 文件的目录 |
| Stock | `stock` | 包含 `clean_stock.zip` 和 `nasdaq_truth.zip` 的目录 |

以下示例使用这种本地目录布局：

```text
data/raw/
├── ibrl/
│   └── intel-berkeley-research-lab-sensor-data.txt
├── bmaq/
│   └── PRSA_Data_*.csv
└── stock/
    ├── clean_stock.zip
    └── nasdaq_truth.zip
```

Stock 输入直接从 ZIP 中读取，无需手动解压。当前适配器对应既定的 21 个采集日，前 5 日用于校准，后 16 日用于执行。

也可以使用其他存放位置，只需将命令中的 `--data-path` 改为实际文件或目录路径。

## 运行实验

四个实验入口如下：

| 命令 | 内容 | 配置文件 |
| --- | --- | --- |
| `brptd experiment attacks` | BRPTD 在五种攻击下的运行 | `configs/attacks.toml` |
| `brptd experiment compare` | 五种攻击下的八方案比较 | `configs/attacks.toml` |
| `brptd experiment cibp` | CIBP 两种载荷、三种机制 | `configs/cibp.toml` |
| `brptd experiment cibp-compare` | CIBP 三种 BRPTD 机制与七个外部方法的比较 | `configs/cibp.toml` |

四个入口均要求显式指定：

- `--dataset`：数据集格式。
- `--config`：TOML 配置文件。
- `--data-path`：本地输入。
- `--output-path`：本次运行的输出目录。

可通过 `--parallelism` 覆盖配置中的并行度，通过 `--proof-mode` 选择证明执行模式。

### 五攻击比较

以下命令使用 IBRL 数据运行八方案比较：

```bash
brptd experiment compare \
  --dataset ibrl \
  --config configs/attacks.toml \
  --data-path data/raw/ibrl/intel-berkeley-research-lab-sensor-data.txt \
  --output-path artifacts/ibrl_compare \
  --proof-mode contract
```

### CIBP 比较

以下命令使用 Stock 数据运行三种 BRPTD 机制与七个外部方法的比较：

```bash
brptd experiment cibp-compare \
  --dataset stock \
  --config configs/cibp.toml \
  --data-path data/raw/stock \
  --output-path artifacts/stock_cibp_compare \
  --proof-mode contract
```

CIBP 的 IBRL 和 BMAQ 场景使用 15 轮，其中前 5 轮为伪装阶段。Stock 使用完整的 16 个评估日，其中前 5 轮为伪装阶段，后 11 轮为爆发阶段。

各次运行应使用独立的输出目录。CIBP 相关命令要求输出目录尚不存在，以便在结果完整生成后统一写入。

配置文件包含攻击参数、协议参数、数据集设置、试验编号和统计设置。默认配置包含多次试验及 Bootstrap 重采样；初次检查运行流程时，可以在本地调整 `[trials].ids` 和 `[run].bootstrap_resamples`，缩小运行规模。

查看完整命令帮助：

```bash
brptd --help
brptd experiment compare --help
brptd experiment cibp-compare --help
```

## 证明模式

| 模式 | 执行内容 | 原生后端 |
| --- | --- | --- |
| `contract` | 数值约束与协议条件检查 | 无需构建 |
| `sampled` | 数值流程加选定样本的真实密码学证明 | 需要 |
| `full` | 对需要证明验证的 BRPTD 分支逐条生成并验证真实证明 | 需要 |

`contract` 适合检查数值流程，不代表已经执行真实密码学证明。两份运行配置默认使用 `sampled`，上述示例通过命令行显式切换为 `contract`。

原生后端安装完成后，可以单独检查真实证明正例和篡改负例：

```bash
brptd proof validate \
  --output-path artifacts/proof_check.json
```

## 输出文件

四种实验生成以下文件：

| 文件 | 内容 |
| --- | --- |
| `round_metrics.csv` | 逐轮指标 |
| `trial_metrics.csv` | 逐试验指标 |
| `summary.csv` | 汇总统计 |
| `manifest.json` | 运行配置、输入摘要和执行信息 |

`cibp` 额外生成 `paired_metrics.csv` 和 `proof_samples.csv`；`cibp-compare` 额外生成 `validation_paired_metrics.csv`、`baseline_paired_metrics.csv` 和 `proof_samples.csv`。

在 `contract` 模式下，CIBP 的 `proof_samples.csv` 只包含表头；真实证明样本由 `sampled` 或 `full` 模式生成。

## 项目结构

```text
BRPTD/
├── src/brptd/                 # Python 算法、输入处理和运行入口
├── native/ristretto_backend/  # Rust 原生证明后端
├── configs/
│   ├── attacks.toml          # 五攻击与八方案比较配置
│   └── cibp.toml             # CIBP 配置
├── tests/                    # 合成输入、算法和端到端测试
├── pyproject.toml            # Python 项目与工具配置
├── requirements.lock         # 运行依赖锁文件
├── requirements-dev.lock     # 开发依赖锁文件
└── LICENSE.txt
```

Python 包按职责划分为 `simulation`、`baselines`、`robustness`、`data`、`numeric`、`proofs` 和 `experiments` 等模块。

## 测试与检查

测试输入由代码生成。运行完整测试前，需要安装开发依赖并构建原生证明后端。

在仓库根目录执行：

```bash
python -m pytest
ruff check src tests
ruff format --check src tests
mypy src tests
```

项目配置的单项测试超时为 60 秒，覆盖率门槛为 90%。

运行 Rust 后端测试：

```bash
cargo test --manifest-path native/ristretto_backend/Cargo.toml --locked
```

## 许可证

项目代码采用 `LGPL-3.0-only` 许可证，详见 [LICENSE.txt](LICENSE.txt)。
