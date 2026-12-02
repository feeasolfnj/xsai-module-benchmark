# 跨架构传统 PHY 模块正确性验证套件

当前正式范围：原 benchmark 的八项传统指标（DL、UL、DFT、IDFT、PUSCH channel estimation、measurement、symbol processing、LLR computation）。神经解调器及神经接收机按本轮要求暂缓，原有插件测试入口不变。

## 机制

每个测试向量由固定输入、参数、独立参考输出、参考来源和验收策略组成。目标平台仅获得输入并计算，不能读取参考输出。benchmark 在计时区间外加载输入、导出实际结果，再使用统一 Python 比较器检查。参考不匹配则非零退出、保留原始日志和实际输出，不生成正式性能汇总。无 `--reference-vector` 时原有随机输入 benchmark 不变。

NVIDIA Aerial 官方 MATLAB 参考模型直接用于 5G NR 编码；UL 的独立 LLR 输入从同一官方参考编码结果构造，而不是使用待测 OAI 编码器。对于其它 OAI 定点内核，Aerial 可能使用不同估计算法、等化方法、缩放和精度，因此本套件使用独立数学/标准已知答案来验证 OAI 输出语义。这些参考不能宣称全部由 Aerial MATLAB 原函数生成。

## 验收指标及覆盖范围

| metric | 独立参考来源 / 测试输入 | 检查范围 | 验收规则 |
|---|---|---|---|
| DL | Aerial 26-2 `5GModel/nr_matlab` 的原函数 | 加扰前完整速率匹配编码 14400 bit | 逐比特一致 |
| UL | 官方 Aerial 码字，独立无噪声 `±80` LLR | 9480 bit 原始 TB，CRC | CRC 和逐比特一致；每次调用均须通过 |
| dft | 2048 点已知冲激的解析复数 DFT，单位化 | 4096 个 I/Q 定点值 | 每个值绝对误差 ≤8 |
| idft | 2048 点已知冲激的解析 IDFT，单位化 | 4096 个 I/Q 定点值 | 每个值绝对误差 ≤8 |
| estimation | 38.211 Gold/QPSK DMRS，已知平坦实信道 | 三个 DMRS 符号的 568 个中心 RE，各 I/Q，共 3408 数值 | 每个值绝对误差 ≤300（定点单位，保守容差） |
| measurement | 已知接收复数能量、信道能量和噪声 | 信号功率、噪声功率、RSSI、宽带 CQI 共 4 数值 | 每个值绝对误差 ≤2（原数值单位） |
| symbol | 独立标量定点复数补偿、16-QAM 阈值和解扰公式 | 27600 个 LLR + 6900 个有效复数补偿 RE 的 I/Q，共 41400 数值 | 每个值绝对误差 ≤1 |
| llr | 独立 16-QAM 定点 max-log 公式 | 600 RE × 4 = 2400 个 LLR | 逐数值一致 |

当前信道估计只验证平坦无噪声工况中的中心 RE，不是对边缘插值、随机多径、延迟、噪声估计的完整覆盖；DFT/IDFT 为已知冲激测试而非任意随机信号验证；measurement 检查四个明确字段。该套件提供独立功能正确性证据，但不是所有参数和信道的形式证明。

注意：独立 UL 验证配置为 MCS9、50 RB、载波 106 RB、13 符号、2 个 type-1 DMRS 符号、单层、QPSK、RV0、BG1/Zc224、9480 bit TB、14400 coded bits。此处与 DL 官方码字的编码参数一致，输入不经本机编码器。仅参考模式自动采用该固定配置；非参考 UL 性能测试保留主分支的默认策略（原生 24 RB、CUDA_LDPC 及其 CPU 移植版 50 RB、MCS14/BPSK-AWGN）。两种配置的性能不能直接混用。DFT/IDFT 的当前参考向量覆盖独立的单个 2048 点变换，不支持与 `--slot-symbols` 整槽选项混用。

## 使用

先按现有 `MULTIARCH.md` 重新构建目标平台的 benchmark（K3 使用对应的 `xsai` profile，x86/ARM 原版使用 `official` profile）：

```bash
python3 bench.py build --xsai /path/to/source --build /path/to/ran/build --profile official --only all
```

在任一支持的 Linux CPU 平台使用相同向量，不需要 MATLAB、Octave、CUDA、numpy 或 scipy：

```bash
# 快速完整正确性验证，包含故意错误的反向测试
python3 tests/module_reference_smoke.py --threads 1 --negative --out results/verify-single
# 第二组输入及八线程配置
python3 tests/module_reference_smoke.py --threads 1 --seed 0 --out results/verify-seed0
python3 tests/module_reference_smoke.py --threads 8 --out results/verify-pool8

# 单一模块
python3 bench.py run symbol --threads 1 --seconds 0.05 --warmup 0 \
  --reference-vector examples/reference-suite/reference-symbol-seed20261022.json
```

DL 使用 `examples/reference-dl-aerial-z224-seed20261022.json`；其余传统指标使用 `examples/reference-suite/reference-<metric>-seed20261022.json`（UL 文件名小写）。已支持种子 20261022、0 的两个设计输入。生成流程见 `generate_module_references.py`，DL 官方算法生成见 `REFERENCE_VALIDATION.md`。

需要硬件性能数据时，可在目标机确认正确性后，再运行相同配置的正式计时（例如固定输入、单线程、绑核、锁频、足够预热和采样、`--cycles required`）；或者使用原有随机输入测试。记录各平台相同的工作量、时间区间、实际核数、频率和硬件周期。验收比较本身不计入模块时间；本文档的短测是功能验证，不是锁频横向性能结论。

## 跨平台接入接口

外部 CUDA、Vortex 或 FPGA 执行器可独立使用以下工具，按向量的 `input_format` 解包实际输入，执行后导出相同 `output_format` 的二进制结果。不能使用 `expected.bin` 作为计算输入。

```bash
python3 reference_vectors.py extract examples/reference-suite/reference-llr-seed20261022.json /tmp/ref-llr
# 目标执行器读取 input.bin，实际计算后保存 actual.bin
python3 reference_vectors.py check examples/reference-suite/reference-llr-seed20261022.json actual.bin
```

统一格式以小端字节流存储定点数据，输入和输出长度须严格一致。`module_reference_smoke.py` 为本仓库 CPU benchmark 驱动；其他设备仍需各自的数据布局和执行接口。前一阶段已使用同一个官方编码参考完成 Vortex SimX、RTLsim 的实际验证，不代表其余指标的 Vortex 接入也已测通。

## 本地结果

2026-12-01 在 x86 WSL2/OAI 实际库上，第一组单线程八项正向通过，八个故意错误参考均拒绝；第二组单线程八项通过；第一组八线程请求配置八项通过（串行固有模块仍按原执行方式）。共 24 次正向实际模块验证、8 次错误注入验证。两组单线程最大绝对误差如下（编码以错误比特数计）：

| metric | 比较数量 | 第一组误差 | 第二组误差 | 结果 |
|---|---:|---:|---:|---|
| DL | 14400 bit | 0 bit | 0 bit | PASS |
| UL | 9480 bit | 0 bit | 0 bit | PASS |
| dft | 4096 值 | 2 | 1 | PASS |
| idft | 4096 值 | 2 | 1 | PASS |
| estimation | 3408 值 | 52 | 27 | PASS |
| measurement | 4 值 | 0 | 0 | PASS |
| symbol | 41400 值 | 0 | 0 | PASS |
| llr | 2400 值 | 0 | 0 | PASS |

原始记录：`results/reference-suite-20261201-final-single/summary.json`、`results/reference-suite-20261201-final-seed0/summary.json` 和 `results/reference-suite-20261201-final-pool8/summary.json`。所有独立参考的输入、实际输出、误差报告及运行日志留在相应结果目录中。

最终 Linux 单元测试共 72 项全部通过；原 `tests/official_smoke.py` 也全部通过（8 项传统指标单/八线程共 16 次原随机输入执行，另有 4 次周期策略检查）。本机 WSL 未提供硬件周期事件，`--cycles required` 按设计报告失败，未伪造周期数据。

## K3 X100 实机补测（2026-12-02）

K3 恢复连接后，在新建的 `/home/ubuntu/benchmark-reference-suite-20261202/repo` 中使用既有 XSAI 源码/库（`XSAI_AIRAN/.work/oai-a-github`，父仓库提交 `18276ae`、`xsai` 构建 profile、GCC 16）。本轮测试使用 RISC-V X100 CPU0（单核）及 CPU0–7（八核请求配置），未修改频率设置。只重新构建独立 benchmark，没有替换正式 XSAI 源码、软基站程序或库。

相同的两组参考向量分别进行单核验证，第一组额外进行八核请求配置及故意错误参考测试。24 次正向均通过、8 次反向均拒绝；72 项 Linux 单元回归均通过。第一组与 x86 OAI CPU 的输出还进行了实际二进制比较：

| metric | K3 第一组误差 | K3 第二组误差 | x86 第一组误差 | 第一组跨平台输出逐字节相同 |
|---|---:|---:|---:|---|
| DL | 0 bit | 0 bit | 0 bit | 是 |
| UL | 0 bit | 0 bit | 0 bit | 是 |
| dft | 1 | 0 | 2 | 否（均在容差内） |
| idft | 1 | 0 | 2 | 否（均在容差内） |
| estimation | 52 | 26 | 52 | 是 |
| measurement | 0 | 0 | 0 | 是 |
| symbol | 0 | 0 | 0 | 是 |
| llr | 0 | 0 | 0 | 是 |

原始结果已归档 `k3-reference-suite-20261202/validation.tar.gz`（实验工作目录，非发布数据）。校验确认 `nr-softmodem`、`nr-uesoftmodem`、`libldpc.so`、`libdfts.so` 四个原库文件前后 SHA256 一致。上述结果仅证明当前固定参考工况的功能正确性，不是单核锁频性能对比。DGX Spark 的 ARM 实机验证仍待恢复连接后补做。
