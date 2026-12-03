# eca-harmony

为 ECA 项目定制的快速 Harmony 算法，借鉴了 brisc 等其他项目。

输入是算好的 PC 矩阵和每个细胞的批次标签，输出是校正后的同形状矩阵。模型是
Harmony2（与 [brisc](https://github.com/briscverse/brisc)、harmonypy 2.x 相同），
提供 CPU 和 GPU 两个实现。

```python
from eca_harmony import harmonize                  # CPU
Z = harmonize(PCs, batch_labels)

from eca_harmony.gpu import harmonize_gpu          # GPU（CUDA）
Z = harmonize_gpu(PCs, batch_labels)               # NumPy / CuPy / PyTorch 均可
```

## 性能

只计 Harmony 这一步：50 个 PC、100 个簇、各方法的默认参数，全部跑到收敛（3–5
轮）。机器是 i9-10900X（10 核）加 RTX 3090（24 GB）。

### 真实数据：时间

| 数据集 | 细胞数 | 批次 | harmonypy 2.1 | brisc | **eca（CPU）** | **eca（GPU）** | rapids-singlecell 0.18 |
|---|---|---|---|---|---|---|---|
| dkd | 3.9 万 | 11 | 0.81 s | 173 ms | **43 ms** | **5.9 ms** | 94 ms |
| gtex_v9 | 20.8 万 | 15 | 2.03 s | 554 ms | **192 ms** | **19.6 ms** | 263 ms |
| hypomap | 38.4 万 | 24 | 3.06 s | 560 ms | **214 ms** | **20.5 ms** | 412 ms |
| immune_cell_atlas | 32.5 万 | 12 | 2.53 s | 513 ms | **217 ms** | **22.0 ms** | 352 ms |
| mouse_pancreas_atlas | 29.1 万 | 56 | 3.93 s | 503 ms | **168 ms** | **19.8 ms** | 342 ms |

### 真实数据：内存峰值（不含输入）

CPU 方法是主机内存，GPU 方法是显存。

| 数据集 | 输入 | brisc | **eca（CPU）** | **eca（GPU）** | rapids-singlecell |
|---|---|---|---|---|---|
| dkd | 7 MiB | 47 MiB | **55 MiB** | **72 MiB** | 68 MiB |
| gtex_v9 | 40 MiB | 184 MiB | **176 MiB** | **286 MiB** | 298 MiB |
| hypomap | 73 MiB | 311 MiB | **298 MiB** | **516 MiB** | 684 MiB |
| immune_cell_atlas | 62 MiB | 269 MiB | **255 MiB** | **438 MiB** | 460 MiB |
| mouse_pancreas_atlas | 55 MiB | 245 MiB | **241 MiB** | **400 MiB** | 388 MiB |

### 大规模（合成数据）

| 细胞数 | brisc | **eca（CPU）** | **eca（GPU）** | rapids-singlecell |
|---|---|---|---|---|
| 100 万 | 2.40 s | **0.57 s** | **0.09 s** | 0.77 s |
| 1000 万 | 22.8 s | **4.6 s** | **0.62 s** | 3.27 s |
| 2400 万 | | | **1.9 s** | |
| 4000 万 | | | **2.9 s** | |

单卡 24 GB 最多跑到 4000 万细胞（在 GPU 上原地校正，显存用到 24.4 GB）。

### 整合质量

各方法的批次混合度、细胞类型纯度、宏平均纯度在种子波动范围内一致。以 hypomap
为例，三项分别约为 0.113 / 0.982 / 0.830。

### 这些数字怎么来的

- 时间取同一进程内首次调用之后的最快一次；每次运行单独一个进程，不并行。GPU 首次
  调用另需约 0.24 秒做 CUDA 初始化。
- GPU 方法用 CuPy 数组进出（rapids-singlecell 只接受 GPU 数组），不含主机与 GPU
  之间的传输。
- "brisc" 指本仓库内保留的 brisc 实现（`eca_harmony._brisc`，20 线程），不是通过
  brisc 包的 `SingleCell` 接口调用。
- 真实数据的 PC、批次和细胞类型标签都来自数据集本身。指标是在 3 万个抽样细胞上
  算的 30 近邻指标，不是 scIB 那样的标准基准。
- 100 万以上是把 hypomap 的 PC 加噪声和批次偏移扩增出来的（480 个批次），只能说明
  速度和内存，不能说明大图谱上的整合质量。2400 万和 4000 万是首次调用的时间。
- harmonypy 每个数据集只跑了一次，没有测内存；它在 mouse_pancreas_atlas 上跑满
  10 轮未收敛，纯度略低（0.970，其余方法 0.979）。
- 这块显卡热了会降频，GPU 时间有约 10% 的波动。

## 安装

```bash
pip install .                         # CPU 部分：需要 C++17 编译器、OpenMP、numpy、scipy、Cython>=3
ECA_HARMONY_MARCH= pip install .      # 不针对本机 CPU 优化的可移植构建

CUDA_HOME=/usr/local/cuda eca_harmony/gpu/build.sh     # GPU 部分：需要 CUDA 工具链（nvcc、cuBLAS、cuSOLVER）
```

GPU 部分运行时只依赖 NumPy；传入或要求返回 CuPy / PyTorch 数组时才需要它们。

## 用法

### CPU

```python
from eca_harmony import harmonize

Z = harmonize(PCs, batch_labels)                           # (细胞数, PC 数) float32
Z, info = harmonize(PCs, batch_labels, return_info=True)   # info 里有迭代轮数、是否收敛、各阶段耗时
```

### GPU

```python
from eca_harmony.gpu import harmonize_gpu, warmup

warmup()                                   # 可选：把 CUDA 启动开销提前付掉
Z = harmonize_gpu(PCs, batch_labels)       # 输入什么类型就返回什么类型

import cupy as cp
X = cp.asarray(PCs)
harmonize_gpu(X, batch_labels, out=X)      # 在 GPU 上原地校正，最省显存
```

输入在 GPU 上时不经过主机内存。输出在 GPU 上时函数不等计算结束就返回（和 CuPy /
PyTorch 的操作一样），自己计时要先同步。

### 主要参数

两个函数的参数和默认值一致。

| 参数 | 默认 | 含义 |
|---|---|---|
| `theta` | 2 | 多样性惩罚的权重，越大批次混合越强 |
| `sigma` | 0.1 | 软聚类的带宽 |
| `alpha` | 0.2 | 岭惩罚的系数：`lambda = alpha × E[批次, 簇]`（Harmony2 的动态 lambda） |
| `tau` | 0 | 大于 0 时对小批次的 `theta` 打折 |
| `num_clusters` | `min(100, 细胞数/30)` | 簇数 |
| `max_iterations` | 10 | Harmony 最大轮数 |
| `tolerance` | 0.01 | 目标函数相对变化小于它即收敛 |
| `max_clustering_iterations` | 2 | 每轮 Harmony 内的聚类遍数 |
| `block_proportion` | 0.1 | 每次更新的细胞比例 |
| `precision` | `'auto'` | `'half'` / `'float32'` / `'auto'`，见下 |
| `seed` | 0 | 随机种子 |

## 半精度存储

两个最大的中间数组（归一化后的 PC、"细胞 × 簇"的软分配矩阵）默认用 float16 存。
输入、校正量和输出始终是 float32，运算也在 float32 里累加。

| | CPU | GPU |
|---|---|---|
| 速度 | 与单精度持平（±3%） | 快约 18% |
| 内存 | 每细胞省 300 字节 | 每细胞 340 字节（单精度 640） |
| 需要 | F16C 指令（有 AVX2 的 x86-64 都有） | 张量核心（RTX 20 系及以后） |

`precision='auto'` 在硬件支持时用半精度，否则自动退回单精度。结果与单精度相差
0.02%–0.2%，而换一个种子的差别是 1.3%–5.9%；整合指标不变。

## 为什么快

- **顺序访问内存**：细胞被物理重排成随机块，块内按批次排序，每一遍都按顺序读写，
  而不是每个细胞随机取一行。
- **去掉重复计算**：多样性惩罚每块算一次；软分配矩阵只在每轮最后一遍聚类时保存，
  校正需要的累加在同一遍里完成；每轮沿用上一轮的软分配（原版 Harmony 的做法）。
- **每块更新一次质心**：每轮只需 2 遍聚类，而不是 4 遍。
- **GPU**：整个流程（排序、k-means、聚类、校正）都在 GPU 上，矩阵乘法用 cuBLAS 和
  张量核心，校正按块处理以节省显存。

## 注意事项

- **可复现性**：CPU 版对固定的种子和线程数结果完全相同，换线程数会有微小差别。
  GPU 版同一种子两次运行相差约 2e-5（半精度）或 1e-7（单精度）。
- **只支持一个批次变量**。需要同时校正多个变量时请用 rapids-singlecell 或原版
  Harmony。
- **与 brisc 的结果不逐位相同**，差别和换一个种子相当（随机数、初始化、每轮沿用
  软分配这几点不同）。
- **GPU**：库有全局状态，同一时间只跑一个调用、只用一块卡；缓冲区在调用之间保留，
  `free_gpu_memory()` 释放。`device=` 可选其他卡，但 0 号以外没有测过。
- **CPU 版比 brisc 多占一份 PC 大小的内存**。批次数达到几千时会走一条备用路径，
  只在小规模测试中覆盖过。
- `eca_harmony.gpu.pca_gpu` 是一个分块的 GPU PCA，属于实验性功能。

## 测试

```bash
pip install pytest harmonypy
pytest tests
```

GPU 测试在没有编译 GPU 库或没有 GPU 时自动跳过。

## 致谢与许可

- CPU 部分的 k-means 和内部用作基准的 Harmony 实现来自
  [brisc](https://github.com/briscverse/brisc)（MIT 许可，© Michael Wainberg 与
  Keon Arbabi），对应的上游提交记录在 `UPSTREAM_COMMIT`，已同步到 2026-12-02。
- 算法是 Korsunsky 等人的 [Harmony](https://github.com/immunogenomics/harmony)
  及其 Harmony2 版本。
- 本仓库沿用 MIT 许可，见 `LICENSE`。
