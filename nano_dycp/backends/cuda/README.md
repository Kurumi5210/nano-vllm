# NVIDIA GPU 后端与双版本 `DycpAttentionUpdate` 算子

本目录提供与昇腾 AscendC `DycpAttentionUpdate` 数学完全等价的 **NVIDIA GPU 双实现**（**Triton** 与 **原生 CUDA C++**），用于将 `nano_dycp` 的动态 CP 合并路径直接运行在 CUDA GPU 上并做算子级性能对比。

---

## 1. 核心算子与特性

- **`dycp_pack_for_gather`**（`AllGather` 前融合打包）：按任意 `merge_indices` 抽取 CP 行、按 `local_kv_lens == 0` 清洗空分片（规范化 FA2 `+inf` / `NaN` 为 `-inf` 并置零值槽）、打包为 `packed`（`[T_g, H, D+1]` FP32，适配前置 $W_h^{UV}$ 的 $129$ 维通信）或 `split`（保留原精度 `[T_g, H, D]` + FP32 `[T_g, H]` LSE）。
- **`dycp_attention_update`**（单次 $P$-way 在线 Softmax 归并 + 原地散列写回）：
  - 单次 kernel launch 完成 $P \in \{2, 4, 8\}$（及任意 $P$）多路归并，取代 vLLM `merge_attn_states` 的 $P-1$ 次 2 路串行循环；
  - 按 `merge_indices[t]` 原地散列写回 `output[row, h, :]`，同批 DP 短请求行完全不动、无需强排批首；
  - 严格屏蔽空分片读取（`lse_r > -inf` 谓词门控），彻底杜绝 `0 * NaN` 污染，全空 padding 行安全写零；
  - 全程零 Host-Device 同步，天然支持 **CUDA Graph** 捕获与回放。
- **CUDA C++ 特有优化**（[csrc/cuda/dycp_attention_update.cuh](../../../csrc/cuda/dycp_attention_update.cuh)）：
  - 对齐路径自动启用 `uint4` 128-bit 向量化访存；
  - 编译期展开 $P \in \{2, 4, 8\}$ 寄存器常驻规约，并以精确 IEEE 选项（`-fno-fast-math --ftz=false --prec-div=true`）保证 `-inf` 语义可靠。

---

## 2. 在 GPU 机器上构建、单测与压测

```bash
cd nano_dycp

# 1. 编译 CPU 调度器扩展 + 原生 CUDA C++ 扩展（生成 nano_dycp/_C_cuda*.so）
python csrc/build_ext.py
python csrc/cuda/build_cuda_ext.py

# 2. 运行完整 GPU 精度、防 0*NaN 投毒与 CUDA Graph 回放测试
#    （有 CUDA 设备时自动激活全部 12 条 GPU 测试用例）
pytest -v tests/test_gpu_attn_update.py

# 3. 运行 4 路线 GPU 微基准对比（vLLM 2-way 循环 vs PyTorch Eager vs Triton vs CUDA C++）
python benchmarks/bench_gpu_attn_update.py
```

### 在代码中切换算子实现

```python
from nano_dycp.backends.cuda import CudaDycpAttentionBackend, dycp_attention_update

# kernel 可选 "auto" | "cuda" | "triton" | "torch"
backend = CudaDycpAttentionBackend(spec, pre_w_uv=True, packed=True, kernel="cuda")
```
