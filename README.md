# fast-research-numpy

> **不需要设置种子的 NumPy，做快科研专用**
>
> Seedless True-Random NumPy for Fast Research — forked from [NumPy](https://github.com/numpy/numpy) with a native hardware/OS True Random Number Generation (`TRNG`) module.

[![GitHub Repo](https://img.shields.io/badge/GitHub-kexinoh%2Ffast--research--numpy-blue)](https://github.com/kexinoh/fast-research-numpy)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-green)](LICENSE.txt)

## 为什么做 `fast-research-numpy`？

常规科研实验中，人们经常在 `np.random.seed(...)` 上反复纠结或陷入固定伪随机序列的隐患。**`fast-research-numpy`** 在完整保留 NumPy 全部数组计算与科学计算能力的基础上，内置了原生 C/Cython 实现的**真随机数生成模块（`numpy.random.trng` & `numpy.random.TRNG`）**：

- **不需要设置种子（Seedless by design）**：直接拒绝确定性 `seed`，每次采样均取自硬件物理噪声 / OS 密码学熵池，做快科研开箱即用。
- **全分布原生加速**：`TRNG` 继承自 `numpy.random.BitGenerator`，无缝对接 `numpy.random.Generator`，可直接用真随机熵驱动 `normal`、`uniform`、`integers`、`gamma`、`beta`、`choice`、`permutation` 等全部 NumPy 分布。
- **多硬件熵源自动探测**：运行时通过 CPUID / HWCAP 自动识别硬件指令，支持 `rdseed`、`rdrand`、`rndrrs`、`rndr`、`/dev/hwrng`、`os`（`getrandom` / `arc4random_buf` / `BCryptGenRandom`）以及纵深防御的 `hybrid`（硬件 TRNG XOR OS 内核熵）模式。
- **内置健康自检与前向安全**：缓冲熵字消费即清零，析构使用安全擦除；内置 NIST SP 800-90B 风格连续卡死检测与 `trng.health_check()` 统计健康诊断。

## 快速开始

```python
import numpy as np
from numpy.random import Generator, TRNG, trng

# 1. 不需要设置任何种子，直接创建真随机 Generator
rng = trng.default_trng()                 # 默认 source='auto'（自动选择最优硬件熵源）
rng_hybrid = trng.default_trng('hybrid')  # 硬件 TRNG XOR OS 内核熵

# 2. 使用全部 NumPy 分布做快科研采样
normal_samples = rng.normal(loc=0.0, scale=1.0, size=(1000,))
rand_ints = rng.integers(0, 100, size=10)
perm = rng.permutation(np.arange(100))

# 3. 直接生成真随机字节 / 数值
raw_bytes = trng.random_bytes(32, source='hybrid')
raw_u64 = trng.random_uint64(size=(4, 4))

# 4. 查看硬件熵源能力与统计健康自检
print(trng.hardware_info())
print(trng.health_check(n_bytes=8192))
```

## 支持的熵源（`source` 参数）

| 熵源 | 说明 |
| :--- | :--- |
| `'auto'` | 默认模式，按 `rdseed → rndrrs → rdrand → rndr → hwrng → os` 优先级自动选择，遇瞬时硬件下溢自动回退 OS 熵 |
| `'hybrid'` | 硬件 TRNG 与 OS 内核密码学熵按位 XOR 混合 |
| `'rdseed'` | x86 / x86_64 CPU `RDSEED` 指令（片上物理噪声真随机熵源） |
| `'rdrand'` | x86 / x86_64 CPU `RDRAND` 指令（硬件熵实时重播种 DRBG） |
| `'rndrrs'` / `'rndr'` | AArch64 ARMv8.5-A `FEAT_RNG` 硬件随机指令 |
| `'hwrng'` | POSIX 硬件随机字符设备（默认 `/dev/hwrng`，支持自定义 `device_path`） |
| `'os'` | 操作系统密码学熵池（Linux `getrandom(2)` / macOS & BSD `arc4random_buf` / Windows `BCryptGenRandom`） |

## 安装

从 [GitHub Releases](https://github.com/kexinoh/fast-research-numpy/releases) 直接安装（Python >= 3.13）：

```bash
# 安装预编译 wheel（Linux x86_64 / Python 3.13）
pip install https://github.com/kexinoh/fast-research-numpy/releases/latest/download/fast_research_numpy-2.7.0.dev0-cp313-cp313-linux_x86_64.whl

# 或从源码安装
pip install git+https://github.com/kexinoh/fast-research-numpy.git
```

## 测试

安装后可运行 TRNG 模块专项测试或 NumPy 完整测试套件：

```bash
pytest --pyargs numpy.random.tests.test_trng -v
```

## 致谢与许可

本项目基于 [NumPy](https://github.com/numpy/numpy)（[https://numpy.org](https://numpy.org)）构建，遵循 BSD-3-Clause 开源协议，详见 [LICENSE.txt](LICENSE.txt)。
