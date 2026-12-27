# 昇腾 NPU 后端插件接入清单（Phase 5）

本目录用于挂载昇腾 910B / A2 / A3 生产后端实现。`nano_dycp/core/`、`scheduler/`、`memory/`、`engine/`、`model/` 与 `csrc/` 均已在 CPU 上通过受限后端门禁（`tests/test_sim_ascend_gate.py`）和真多进程分布式校验，**上机对接时只需在此目录实现以下 6 个协议插件，无需改动核心控制面代码**。

---

## 1. 六大协议插件映射

| 目标文件（建议） | 实现协议（`backends/protocols.py`） | 对接昇腾底层组件 | 关键注意事项 |
| :--- | :--- | :--- | :--- |
| `attention.py` | `AttentionBackend` | `torch_npu.npu_fused_infer_attention_score` + 自研 AscendC `DycpAttentionUpdate` + `DycpMtpMetaKernel` | 首版声明 `length_mode="HOST_EXACT"`（异步 D2H 接受计数事件同步后生成 `list[int]`）；`block_size=128`；空分片在投影前清零 $Z_r \leftarrow 0, \ell_r \leftarrow -\infty$；`_v_up_proj` 保持 batch-major 显式转置 |
| `comm_hccl.py` | `CommBackend` | `torch.distributed` HCCL + `CPManager` 预分配连续通信桶 | 全体 World Rank 按 `BuddyGroupRegistry` 规范升序建组；`broadcast_` 显式转换 `group_src -> global_rank`；Scratch 槽位必须等待最后一个消费者事件完成再复用 |
| `kv_pool_mooncake.py` | `KVPoolBackend` | `MooncakeDistributedStore` + `TransferEngine("ascend")` | 采用按 `region_id` 的幂等注册表（避免 `GlobalTE.is_register_buffer` 全局布尔跳过第二次注册）；严格校验 `batch_get_into_multi_buffers` 返回字节数等于 `expected_bytes`，绝不吞异常或负返回码 |
| `peer_mooncake.py` | `PeerTransferBackend` | `TransferEngine("ascend")` 单边 HCCS/RDMA 显存直传（或独立侧 HCCL 组兜底） | 严禁与主计算 `CommBackend` 共用集合通信流；传输前等待源卡 `compute_fence`；超时未确认 DMA 静止时返回超时回执由上层隔离目标块 |
| `stream_npu.py` | `StreamEventBackend` | `torch_npu.npu.Stream` / `Event` / `ACLGraph` | 分配 2 MiB 对齐的分离式 `k_nope`/`k_pe` 连续 `KVRegion`；图缓存键使用完整多维 `GraphKey`（含 `collective_schedule_sig` 与 `ep_capacity`），异构组切换不混图 |
| `model_deepseek.py` | `ModelAdapter` | `DeepSeek-V2-Lite`（27 层 MLA + MoE，参考 `cann-recipes-infer`）+ 可控接受率 / 蒸馏 1 层 MTP | 彻底剥离全局 `ForwardContext`，纯显式传参；优先开启 `pre_w_uv=True`（通信载荷 `513 -> 129` FP32/head）与 `moe_mode="home_only"` 对比消融 |

---

## 2. 上机硬件准入验证关卡（Qualification Gates）

在昇腾机器上跑完整论文实验前，按顺序通过以下 5 项实机准入测试：

1. **C++ 扩展原生编译与基线复跑**：在昇腾宿主机（ARM64/x86_64）运行 `python csrc/build_ext.py && pytest -v`，确保 CPU/C++ 核心控制面在目标宿主机 100% 绿灯。
2. **FIA 长度与掩码实机核验**：
   - 验证 `HOST_EXACT` 模式下 `npu_fused_infer_attention_score` 对 `actual_seq_lengths_kv == 0` 的空分片行行为（确认输出中性 $LSE=-\infty$ 或由 `DycpAttentionUpdate` 按 `local_kv_len==0` 掩码兜底）；
   - 若启用进阶档位 `HOST_UPPER_BOUND_WITH_DEVICE_MASK`，须实测确认 FIA 对越界读地址合法且被掩码槽位零污染。
3. **自研 AscendC `DycpAttentionUpdate` 精度与带宽验收**：以 `DenseOracle` 与 `CpuMlaAttentionBackend` 为黄金对照，校验前/后置 $W^{UV}$ 精度在 FP16/BF16 标定容差内，并实测 $3.98\times$ 通信载荷缩减收益。
4. **Mooncake 实机字节回执与单边 P2P 验收**：
   - 核实 `batch_get_into_multi_buffers` 命中/淘汰/异常三种情况下的精确返回值；
   - 同机 4/8 卡实测 `MigrationChannel.KV_POOL_RELAY`（冷/热）与 `MigrationChannel.P2P_DIRECT` 迁移后 KV 字节逐比特一致与暂停毫秒数对比。
5. **ACLGraph + HCCL 互操作与 MoE EP 验收**：验证不同 Buddy 通信拓扑图键独立捕获/回放无地址越界；检查固定容量填充 EP 与变长 Eager 回退路径。
