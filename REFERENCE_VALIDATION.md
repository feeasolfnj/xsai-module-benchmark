# 跨平台独立参考验证（第一阶段：DLSCH encoding）

本功能借鉴 NVIDIA Aerial cuPHY 的 Test Vector / Reference Check 机制：
提前准备固定输入、配置和独立标准输出；待测模块只读取输入并真实计算；运行后比对输出。正确性检查不计入编码调用的计时区间。

## 测试范围与参考来源

当前仅支持 RFsim 对齐的默认 MCS9 DLSCH 配置：50 RB、106 RB 载波、13 符号、1 个 type-1 DMRS、2 个无数据 CDM 组、单层、RV0、QPSK、BG1/Zc224、2 CB、9480 bit TB、14400 bit 编码输出（速率匹配、交织后，未加扰/调制）。

主参考模型使用 NVIDIA Aerial `5GModel/nr_matlab` 中原版 PDSCH 编码函数（`genPdsch.m` 的加扰之前路径）：`add_CRC_LUT.m`、`code_block_segment.m`、`LDPC_encode.m`、`rate_match.m`（速率匹配含交织）。仅增加输入/输出转换的适配器，不重写算法。`Tanner_BG1.mat` 与 `crcTable.mat` 同样来自官方原版目录。

官方模型生成结果保存在 `examples/reference-dl-aerial-z224-seed{20261022,42,0}.json`。每份 JSON 记录源码提交、原函数和数据表的逐文件 SHA256、生成引擎版本、输入摘要和各阶段输出摘要。生成使用 MATLAB 或 GNU Octave 执行原始 `.m` 文件，目标机器仅加载已生成的 JSON，不需要 MATLAB、Octave 或 CUDA。

此前的 `examples/reference-dl-z224-seed{20261022,42,0}.json` 保留为第三方交叉检查：源 HDF5 由 py3gpp 0.6.0 的 `sionna` 和 `thangaraj` 两种 LDPC 实现核验。主样本还包含官方 LDPC 参考向量的交叉核验。官方模型生成器仅使用这些向量的输入 payload，旧的标准答案不进入 MATLAB/Octave 模型，只在生成之后用于额外对照。两类完整编码向量均按本项目固定负载自建，官方模型向量不是 NVIDIA 发行版中的预生成默认案例。

JSON 中 `input_hex` 为 1185 字节原始 TB，`expected_hex` 为 1800 字节 LSB0 打包编码参考结果。运行不需要 MATLAB、CUDA、numpy 或 h5py。不同算法、不同精度或不同输出格式须先对齐，不应直接套用此逐比特判据。

## CPU：K3 / ARM / x86 通用入口

按已有平台说明重新构建 DL：

```bash
python3 bench.py build --xsai /path/to/source --build /path/to/oai/build --profile official --only DL
python3 bench.py run DL --threads 1 --warmup 0 --trials 1 --cycles off \
  --reference-vector examples/reference-dl-aerial-z224-seed20261022.json
```

对于 K3 原生 XSAI/RVV 构建，将 `--profile official` 换成该机器原使用的 `--profile xsai` 和实际源/构建路径。不是每个平台都能运行同一个二进制，必须在目标机按现有流程重新构建。

结果目录中的 `reference-verification.json` 记录比较比特数、错误比特数、状态和参考向量 SHA256。若长度错误或任意有效比特不同，则进程非零退出，不生成正式性能汇总；原始输出、日志和失败状态保留。

默认不提供 `--reference-vector` 时保持原随机输入及重复性验证行为。正式测量可继续使用原 benchmark，或使用同一已验证参考输入进行长时间测量；后者加载、文件输出和比较均处于单次编码计时之外。验证试验不应作为锁频性能对比数据。

## 其它设备的接入接口

对 CUDA、Vortex SimX/RTLsim 或 FPGA 等外部执行器，将同一 JSON 转成二进制，执行器仅输入 `input.bin`，输出 `actual.bin`（同口径的 14400 bit，LSB0）：

```bash
python3 reference_vectors.py extract examples/reference-dl-aerial-z224-seed20261022.json /tmp/dl-ref
# 由目标设备的适配器实际计算并导出 actual.bin
python3 reference_vectors.py check examples/reference-dl-aerial-z224-seed20261022.json actual.bin
```

`expected.bin` 仅供主机比较，严禁作为待测模块的计算输入。通用比较器的返回码 0 为全量一致、1 为不一致、2 为输入/格式错误。外部设备仍需连接本身的执行与输出导出接口；这并不意味着当前 `bench.py run DL` 能自动调用任意 GPU 或 FPGA。

## 自动正确性回归

```bash
python3 -m unittest discover -s tests -p test_reference_vectors.py
python3 tests/reference_smoke.py --threads 1 --out results/reference-smoke-single
python3 tests/reference_smoke.py --threads 8 --out results/reference-smoke-pool8
```

每轮默认使用三个 Aerial 官方模型 payload 和一个故意篡改参考结果 1 bit 的反向用例：三组必须 0 bit 错误；反向用例必须明确失败且检测到 1 bit 错误。通过 `--reference-family py3gpp` 可切换到之前的第三方参考。

## 重新生成官方模型参考

生成主机安装 MATLAB 或 GNU Octave，并准备同一版本 NVIDIA Aerial 源码：

```bash
python3 generate_aerial_matlab_reference.py \
  --aerial-root /path/to/aerial-cuda-accelerated-ran \
  --engine-kind octave \
  --input-vector examples/reference-dl-z224-seed20261022.json \
  --work-dir results/aerial-model-new \
  --output results/aerial-model-new-reference.json
```

如果已经安装 MATLAB，可改为 `--engine-kind matlab`。生成器拒绝被修改的官方函数/表文件，从原始输入中生成 TB CRC、码块、LDPC 和最终输出；然后将最终输出打包为通用 JSON。其它硬件可直接使用生成好的文件，无需执行 MATLAB 参考代码。

如需重新从已有 HDF5 导入，参考生成机安装 h5py/numpy 后使用 `import_aerial_reference.py source.h5 source.json output.json`；导入器核查源 SHA256、独立参考元数据、LDPC 参数、数组形状与数据格式。待测设备不需要这些依赖。

## 本地验证记录（2026-12-01）：官方模型

实际在一次性 Aerial 26-2 容器内使用 GNU Octave 8.4.0 执行本地未改动的 NVIDIA MATLAB 源码，提交 `4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c`。分别生成种子 20261022、42、0 的三套完整编码参考，三组均与原 py3gpp 参考的 14400 个有效输出比特一致。生成器输出与交叉检查记录在 `results/aerial-matlab-20261201-seed*/`。

使用**官方模型生成的数据**再次运行 CPU 的 `tests/reference_smoke.py`，并将官方各阶段输出经 `export_aerial_vortex_reference.py` 转为已有 Vortex 执行器的输入/参考格式（只改变存储布局，不修改算法）。实际结果：

| 执行平台 | 正向样本数 | 每样本最终输出比特 | 最终比特错误 | 结论 |
|---|---:|---:|---:|---|
| x86 OAI CPU（1 线程） | 3 | 14400 | 0 | PASS |
| x86 OAI CPU（8 线程） | 3 | 14400 | 0 | PASS |
| Vortex SimX（1 核，4 warp，4 线程/warp） | 1 | 14400 | 0 | PASS |
| Vortex RTLsim（同上） | 1 | 14400 | 0 | PASS |

CPU 单/八线程故意改错 1 bit 的反向测试均检测出 1 bit 错误并拒绝正式性能汇总；Linux 单元回归 70 项全通过。Vortex 两种模拟器的 TB CRC、CB CRC/分段、LDPC、速率匹配/交织等阶段均与官方参考一致。Vortex 使用已有执行器，并非本次新增 `bench.py` Vortex 后端。

尚未使用新官方参考在 K3、DGX Spark 或 FPGA 上重新执行；其余模块待逐项增加合适的参考与误差判据。

## 前一阶段记录（2026-12-01）：py3gpp 第三方参考

WSL2 Ubuntu x86-64，复用原 OAI CPU 库并重新构建 DL 包装器，未锁频：单/八线程各三组正向用例均逐比特一致（每组 14400 bit，0 错），且反向用例各检出 1 bit 错误并退出 2。完整 Linux 单元测试 68 项通过。另从新 JSON 提取主样本，核对原 Vortex `raw.bin` 前 1185 字节及完整 `final.bin` 分别逐字节一致；通过已有 Vortex 执行器复测同一样本，两种模拟器的全部阶段及最终输出均无比特错误。

| 执行平台 | 样本数量 | 每份最终输出比特 | 最终错误数 | 结论 |
|---|---:|---:|---:|---|
| x86 OAI CPU（1 线程） | 3 | 14400 | 0 | PASS |
| x86 OAI CPU（8 线程） | 3 | 14400 | 0 | PASS |
| Vortex SimX（1 核，4 warp，4 线程/warp） | 1 | 14400 | 0 | PASS |
| Vortex RTLsim（同上） | 1 | 14400 | 0 | PASS |

反向测试：x86 单/八线程各一例，均检测到 1 bit 错误并拒绝。Vortex 此次复测使用已有执行器，而非新增 `bench.py` Vortex 后端。未在本轮重新测试 K3、Spark 或 FPGA。其他模块的参考格式及验收误差阈值待逐项建立。

参考：[NVIDIA 5G MATLAB Models](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cuphy_developer_guide/5g_matlab_models_for_testing_and_validation.html)、[RANPerf Reference Checks](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/ranperf_testbench/ranperf_testbench.html#reference-checks)。
