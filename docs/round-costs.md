# 单机多雾节点与门限解密计时

本模块测量从工人制作报告到更新一轮参考值的串行计算。所有工人、雾节点（FN）、协调方（OC）和参与部分解密的成员在同一 Linux 进程内按序工作。每次运行随机生成临时密钥，输出配置、计数、长度、耗时和合成数据的聚合诊断值。数值负载确定，密码随机数每次更新。请把全流程、取消证明的诊断对照、分项基准分开报告。

## 运行环境

沿用项目的 Python 开发环境与锁文件，在已激活的虚拟环境中依照 [README](../README.md) 构建 Rust 后端。额外计时组件只在本实验使用。运行实测需 Linux 的 `resource`，提供 Ristretto255 接口的系统 libsodium，以及能导入 MNT224、PBC 和 BLS01 的 Charm-Crypto 环境。测量时使用 Python 3.10.12、libsodium 1.0.18、Charm 的 PBC 配对后端。系统库和 Charm 本机构建独立于 Python 锁文件。仅安装项目默认依赖会跳过依赖缺失的专项测试。若复现实测，应确保下方导入成功，专项测试没有跳过。

```bash
(
  cd native/ristretto_backend
  maturin develop --release --locked
)
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python - <<'PY'
import brptd_ristretto_backend
from brptd.costs.group import message
from brptd.costs.round_costs import Signers
ring = Signers(1)
assert len(message(1)) == 32
assert ring.verify(0, b"test", ring.sign(0, b"test"))
PY
ruff check src/brptd/costs tests/costs
ruff format --check src/brptd/costs tests/costs
mypy src/brptd/costs tests/costs
python -m pytest -q -o addopts='' tests/costs --cov=brptd.costs --cov-report=term-missing --cov-fail-under=90
```

## 复现

以下为 Bash 命令。选择操作系统许可的空闲逻辑核，示例中默认从允许的 CPU 列表取第一个。输出目录须为新目录。单组执行失败后先保留现场，续算使用新目录以免覆盖证据。

```bash
set -eu
cpu=${CPU:-$(python -c 'import os; print(min(os.sched_getaffinity(0)))')}
out=${OUT:-round-costs}
mkdir "$out"
do_round() {
    mode="$1"
    if [ "$1" = history ]; then mode=full; fi
    taskset -c "$cpu" python -B -m brptd.costs.round_costs \
      --n "$2" --m "$3" --fog "$4" --mode "$mode" --repeats "$5" \
      --output "$out/$1-n$2-m$3-f$4"
}
for pair in "50 5" "200 5" "500 5" "1000 5" "200 4" "500 10" "1000 20"; do
    set -- $pair
    do_round full "$1" 1 "$2" 1
    for m in 1 4 10; do do_round no_zk "$1" "$m" "$2" 3; done
done
do_round full 100 1 5 1
do_round full 50 4 5 1
do_round full 50 10 5 1
do_round history 50 1 5 6
taskset -c "$cpu" python -B -m brptd.costs.micro --output "$out/micro" \
    --batch 100 --repeats 10 --participants 50 200 500 1000 --high-precision
taskset -c "$cpu" python -B -m brptd.costs.batch --output "$out/aggregate.csv" \
    --batch 100 --repeats 30
```

另测原生证明时，在仓库根目录执行 `python native/ristretto_backend/benchmark.py --output native-costs --warmup 3 --repeats 30`。它默认使用不同的精度与测量域。该组数据不参与上述整轮分项相加。

## 固定 5 个雾节点的独立重复

先完成上面的环境准备，沿用同一 `cpu`。每种规模测 3 个新进程，每个进程重新建表、生成密钥、初始化状态并执行一次首轮。整轮时长不含初始化。以下顺序在各次之间交错规模，同一时刻只启动一个进程。每个规模保留三个原值，计算中位数及最小至最大值，不将工人数当成整轮重复次数。

```bash
set -eu
cpu=${CPU:-$(python -c 'import os; print(min(os.sched_getaffinity(0)))')}
mkdir runs
for order in "1 50 200 500 1000" "2 500 1000 50 200" "3 1000 500 200 50"; do
    set -- $order
    r=$1
    shift
    for n in "$@"; do
        taskset -c "$cpu" python -B -m brptd.costs.round_costs \
          --n "$n" --m 1 --fog 5 --mode full --repeats 1 --output "runs/r$r-n$n"
    done
done
```

## 整轮的工作量

- 工人和对象均从 0 编号，轮次从 1 开始。工人 i 在第 t 轮对对象 j 的定点测量为 `(139i + 167j + 97t + 7ij) mod 1201 − 600`。初值全零，所有工人出席，每人提交一个 M 维报告。测量域为 [−2, 2]，测量及参考值的尺度为 1,000，标准化系数为 1，系数尺度为 1,000,000。全域残差上界为 4,000,000,000 M，K=8,192。每个 FN 接收连续的 N/F 个身份。本组针对计算开销，不用于评估攻击防御精度。
- `full` 为每个报告运行原生 Ristretto255 加密及双域证明。报文的 16 字节头以大端编码身份、轮次和标签，随后附上含密文的原生载荷和 BLS 签名。后端当前格式的 28 字节头后紧接 64M 字节的密文，验证时检查原生载荷与提交密文的一致性。签名输入绑定角色、上下文摘要和报文，Charm BLS01 签署 SHA-256 的十六进制字符串。FN 核验工人签名并检查证明、上界代理与标签。验证失败会中止计时。
- `no_zk` 保留加密、BLS、分箱与后续计算，跳过证明生成及校验，使用工人声明的箱号，仅作诊断。证明相关的保障不能从该模式推断。包更短，另有负载波动，故两个模式的总时间相减不能当作纯证明时间。
- 每个 FN 使用独立的默认 `PPCHState`，提交历史更新。以未在本地归一化的 `raw_weights` 乘 1,000 后取最近整数，恰好一半时远离零。各维密文按该整数权重相乘并累加。每个 FN 签署角色前缀、身份、轮次、局部权重和与聚合密文。OC 逐个验签，跨 FN 相加。
- 计时矩阵采用 5 名逻辑成员和 3 份门限。OC 和 4 个 FN 参与初始化，各自抽取多项式，核对系数承诺和各份额的一致性。OC 及前 2 个 FN 生成部分解密点，通过拉格朗日插值合成消息点。另有 2 个 FN 的测试用例，使用 2/3 门限。未部署隔离的密钥托管、恶意份额处理、成员间认证通道、网络传输或分布式调度，不据此宣称已验证这些机制。
- 每维在 [−B, B] 中做双向大步小步法（BSGS）恢复。B = 2 × 1,000 × 1,000 × N，单表含 ⌊√(2B)⌋+1 项。由零向两侧查找，接近零的和会明显早停。每轮用恢复的加权整数和除以总权重并取整，作为下一轮参考。计时结束后逐维与相同定点输入和权重的明文和对照，不相等即中止。
- `--repeats` 连续推进历史，不重新初始化。首轮是冷启动，后续轮次相互依赖。分析时区分完整单轮、连续历史、独立重复。所有误差校验仅涉及固定精度下的整数一致性。

## 如何阅读输出

原始耗时均由 `perf_counter_ns` 记录，转毫秒除以 10⁶，转秒除以 10⁹。批次时长、均摊时间和单次分布使用各自的样本。串行总时长无法直接预测并行部署的延迟。

| 输出 | 范围及单位 |
| --- | --- |
| `manifest.json` | 完成标识、参数、计数、一次性建表与密钥初始化。总初始化还包括状态创建，单列于各轮之外。 |
| `workers.csv` | 各工人的上下文和分箱、加密、证明生成、封包签名，以及 FN 针对该份报告的验签、解析和证明验证。FN 验签含上下文重建。 |
| `fogs.csv` | 各 FN 的工人验证合计、筛选和历史、密文带权累加及签名。逐 FN 总耗时已包含逐份报告验证，统计时避免重复。 |
| `rounds.csv` | 每轮串行时间、角色分项、未归类开销、峰值进程 RSS（KiB）、核验数和恢复误差。总时钟起于已生成合成输入、尚未制作报告，止于参考值更新。不含建表、密钥初始化、明文对照、文件读写或网络等待。 |
| `micro/signatures.csv` 与 `micro/batches.csv` | 第 0 批预热，之后 10 批，每批 100 个不同身份各签一次和验一次。使用与 M=1 完整报告同长度的合成签名输入。单次含散列、签名序列化或反序列化，整批另含循环与计时。逐条验签未做批量配对优化。 |
| `aggregate.csv` | 第 0 批预热，之后 30 批各 100 个一维密文。普通累加与带权累加是两条独立测量，后者已含加法。每批一次 3 份部分解密、合成与查表恢复，另核对普通累加。 |
| `micro/bounds.csv` | 逐组单次建表和 0、±B、±(B+1) 的独立查找。五行复用同一张表，`setup_ns` 仅计一次。启用 `--high-precision` 后额外测 N=50、域 ±10、测量尺度 10⁶、权重尺度 10³。 |

工人和 FN 上行长度均按实际序列化字节计，原生密文只计一次。当前 Charm 将签名编码成 42 字节。部分解密的 `quorum_core_bytes` 按每个远端成员接收 64M 字节和返回 32M 字节估算，数量为门限减一。该字段仅表示核心载荷，不含门限交互的身份认证、信封、初始化、下发参考值、重传及传输层开销。
