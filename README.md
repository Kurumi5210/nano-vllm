# `nano_dycp`

面向长短混合请求推理的 **原生动态上下文并行（DyCP-Native）** 轻量级推理框架原型。

本仓库先在 **WSL CPU 环境** 完成了全部核心控制面、调度器（Python 黄金参考 + C++17 GIL-Free 内核）、内存与前缀目录状态机、ZOS 一步异步流水、可切换迁移通道（`kv_pool_relay` / `p2p_direct` / `auto`）以及真多进程 `Gloo` + 无锁 `ShmBroadcast` 验证；迁移至昇腾 910B/A2/A3 机器时，仅需在 [`nano_dycp/backends/ascend/`](nano_dycp/backends/ascend/README.md) 接入六大硬件协议插件，无需改动核心引擎。

完整架构规范见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 快速开始（构建与单测）

### 1. 编译 C++17 扩展（无 `libtorch` 链接依赖）

使用系统 `g++`（C++17）与 PyTorch 内置 `pybind11` 头文件即可一键构建，无需额外 `pip install`：

```bash
cd /home/xiao/DyCP/nano_dycp
python csrc/build_ext.py
```

生成 `nano_dycp/_C.cpython-*.so`（仅依赖 `libstdc++`、`libgcc_s`、`libc`、`libm`）。

### 2. 运行全量单元测试与静态检查

```bash
pytest -v
ruff check .
mypy .
```

测试套件覆盖：
- `tests/test_oracle_mla.py`：Tiny-DeepSeek（3 层 Dense→MoE→MoE）vs FP64/FP32 稠密 Oracle、`W=1/2/4` Buddy 子组、非零 `home_rank`、前置 $W_h^{UV}$ 通信压缩（生产维精确 $3.977\times$）、空分片与 KV 投毒防污染、`home_only` / `replicated` MoE。
- `tests/test_mtp_causal.py`：MTP 跨块因果零泄漏回归（篡改未来 KV 对前序 Query 变化精确为 `0.0`）、`K=0..3` 全拒绝位置与 EOS 截断、多块原子预留与四重独立 Pin。
- `tests/test_zos_equivalence.py`：Sync vs ZOS 逐 Token 等价性、跨块拒绝写归属回退（Race 1）、中止重入/升维后五元组陈旧反馈过滤（Race 2）、`HOST_EXACT` 与 `HOST_UPPER_BOUND_WITH_DEVICE_MASK` 双 FIA 长度模式。
- `tests/test_prefix_and_promote.py` & `tests/test_promotion_channels.py`：L1/L2 跨宽度前缀复用、缓存感知选组、L2 LRU 淘汰精确字节回退、`LOADING_KV` 非阻塞防自锁（Race 3）、五态在线 `DP → CP` 升维与 $M_{\text{keep}}$ 零拷贝保留（Race 4）、`kv_pool_relay`（冷/热）/ `p2p_direct` / `auto` 三通道校验与回滚隔离、高并发四重 Pin 保护（Race 5）。
- `tests/test_sim_ascend_gate.py`：受限模拟昇腾后端（`B=128` 严格对齐、静态 `GraphKey` 签名区分、延迟栅栏）零核心改写门禁。
- `tests/test_abi.py` / `tests/test_cpp_abi.py` / `tests/test_cpp_shm.py` / `tests/test_cpp_conformance.py`：Python vs C++17 调度器逐 Tick `Plan v1` 二进制线格式与 `CanonicalState` 100% 差分一致性，以及加固版 `ShmBroadcast` 环回背压、立即 `unlink` 和崩溃超时保护。
- `tests/test_gloo_shm.py`：真多进程 `W=4` / `W=8` `GlooComm` + `ShmBroadcast` + `ShmPeerTransfer` 端到端正确性与 `SIGKILL` 崩溃监督回收。
- `tests/test_gpu_attn_update.py`：GPU `dycp_pack_for_gather` + `dycp_attention_update`（Triton + 原生 CUDA C++）单次 $P$-way 归并、散列写回、防 `0 * NaN` 投毒、C++ 主机核验证及有卡环境自动激活的 GPU 精度与 CUDA Graph 回放测试。

### 3. 运行微基准

```bash
# CPU 四段调度微基准（--quick 快速冒烟，省略参数跑 batch 1..512 完整扫描）
python benchmarks/bench_cpu_scheduler.py --quick
python benchmarks/bench_cpu_scheduler.py

# GPU DycpAttentionUpdate 对比微基准（vLLM 2-way 循环 vs PyTorch vs Triton vs CUDA C++）
python benchmarks/bench_gpu_attn_update.py --cpu-dry-run   # CPU 冒烟
python csrc/cuda/build_cuda_ext.py && python benchmarks/bench_gpu_attn_update.py  # GPU 实测
```

---

## 目录导航

- `nano_dycp/core/`：不可变数据契约（`types.py`）、`Plan v1` 扁平二进制 ABI（`abi.py`）、Buddy 拓扑与全局有序通信表（`collective.py`）
- `nano_dycp/scheduler/`：`PythonSchedulerCore` 黄金参考与 `CppSchedulerCore` 封装
- `nano_dycp/memory/`：四重 Pin 页表（`page_manager.py`）、L1/L2 前缀目录（`prefix_dir.py`）、五态可切换通道升维事务机（`migration.py`、`transfers.py`）
- `nano_dycp/engine/`：单入口锁步 `Worker`、`DomainEngine`、`speculative.py`
- `nano_dycp/model/`：显式传参 `TinyDeepSeekAdapter` 与独立非分页 `DenseOracle`
- `nano_dycp/backends/protocols.py`：六大硬件抽象协议
- `nano_dycp/backends/cpu/`：CPU 参考与多进程后端（含 `SimAscendRestrictiveBackend`）
- `nano_dycp/backends/cuda/`：NVIDIA GPU 后端（Triton + 原生 CUDA C++ 双版本 `DycpAttentionUpdate`，见 [backends/cuda/README.md](nano_dycp/backends/cuda/README.md)）
- `nano_dycp/backends/ascend/`：昇腾 910B/A2/A3 生产后端接入指南与准入门禁
- `csrc/`：纯 C++17 GIL-Free 调度内核、BLAKE2b-64 / Plan v1 编解码、加固版 `ShmBroadcast` 及 `csrc/cuda/` 原生 CUDA 核函数
