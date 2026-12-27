# `nano_dycp`：CPU 优先的原生动态上下文并行（DyCP-Native）推理框架架构设计

> 本文档承接自前期对 `vllm#44967`、`vllm-ascend#10225`、`DeepInfer`、`Nano-vLLM` 及昇腾开源算子库的源码剖析与架构研讨（源自会话 `bb4e5276-e5aa-4150-9dfe-78de170d52db`），并经本地 WSL CPU 环境核实与架构不变量审查后定稿。
>
> **核心定位**：先在本地 WSL CPU 环境（`Python 3.12.7`、`PyTorch 2.7.0+cpu`、`Gloo=True`、`g++ 12.2.0`、PyTorch 内置 `pybind11 2.13.6`）完成全部控制面、调度器、内存/前缀状态机、ZOS 一步异步流水、Tiny-DeepSeek（MLA + MoE + MTP）数值黄金基准及多进程分布式正确性验证；后续迁移至昇腾 910B/A2/A3 NPU 时，**仅替换后端插件实现（`torch_npu` FIA、自研 AscendC `DycpAttentionUpdate` / `DycpMtpMetaKernel`、HCCL、Mooncake Store、`DeepSeek-V2-Lite`）而无需重写核心引擎**。

---

## 1. 背景承接与毕设三章铁三角

### 1.1 前期源码剖析提炼的核心结论

基于本地四个参考仓库（`vllm-pr44967`、`vllm-ascend-pr10225`、`DeepInfer`、`nano-vllm`），以下设计决策已锁定：

1. **只做 Decode 动态 CP，Prefill 保持标准 DP（`width=1`）**：
   - 彻底绕开 Prefill CP 的首尾对称折叠切分（`PCPManager`）、`npu_ring_mla` 以及原 PR 未闭环的混批 `split_attn_metadata`（`vllm-ascend-pr10225/vllm_ascend/attention/context_parallel/mla_cp.py:1445-1603`）。
   - 全系统保持整块交错不变量：`block_size = cp_kv_cache_interleave_size = hash_block_size = B`（昇腾生产为 `128`，CPU 单元测试为 `4`）。
2. **原生 DyCP 解决现有框架的结构性短板**：
   - `DeepInfer` 官方文档（`DeepInfer/doc/inference_deployment_qa.md:65-68`）明确指出静态 CP 端到端比 DP 慢最多 5% 且恶化 MoE EP 均衡，且 `DeepInfer` 目前仅支持 Prefill CP（`llm_engine.py:249-250`、`attn.py:828`）。
   - `vllm#44967` 与 `vllm-ascend#10225` 将动态 CP 强行嫁接在单副本槽位模型上，暴露出一系列架构级与实现级缺陷，本框架需从根源规避：
     - 混批中把请求数 $C$ 当作 token 数 $T_{CP}$ 切片（`vllm-pr44967/vllm/v1/worker/block_table.py:231-258`、`mla_cp.py:1170-1179`）；
     - `_v_up_proj` 对 batch-major `[T, H, D]` 误用 `view` 未做轴转置（`mla_cp.py:794-801`）；
     - 跨块边界 MTP 因果掩码因 `upper >= 0` 条件漏遮蔽导致未来 KV 泄漏（`vllm-ascend` `dcp_utils.py:685-691`）；
     - `execute_model` / `sample_tokens` 双 RPC 在闲忙混跑下引发 MTP Drafter 死锁；
     - `CrossDPScheduler` 将 `enable_caching=False` 写死且单线程 Python 构造 + 全量 `pickle` 广播 $W$ 份 `SchedulerOutput`；
     - `CrossDPScheduler.select_dp` 对 `WAITING_FOR_REMOTE_KVS` 归队请求重复检查容量导致自锁（`cross_dp_scheduler.py:84-96,1206-1218`），且硬编码 `cp_rank == 0` 推进进度导致非 0 起始子组失效（`cross_dp_scheduler.py:306-310`）；
     - `Mooncake` 封装吞掉负返回码与异常（`mooncake_backend.py:80-96`），`GlobalTE.is_register_buffer` 全局布尔位静默跳过第二次显存注册（`mooncake_transfer_engine.py:31-43`）。

### 1.2 毕设三章结构与可量化消融目标

| 论文核心章节 | 核心机制 | CPU 原型可验证内容 | 昇腾 NPU 最终实验指标 |
| :--- | :--- | :--- | :--- |
| **第 3 章：原生动态 CP 架构与算子协同** | 一等公民 `Placement` + Buddy 子组（`1→2→4→8`）；MLA 前置 $W_h^{UV}$ 投影（**通信量直降 $3.98\times$**）；`Target DyCP + MTP 单卡 DP`；`home_only` MoE 去重；`Virtual-1Q` 精确因果掩码 | Tiny-DeepSeek 全不变量等价性（FP64 校准容差）、跨块 MTP 零泄漏回归、前置 $W^{UV}$ 通信字节统计、MoE 负载统计 | 4/8 卡 `DeepSeek-V2-Lite` 双峰混合负载（80% 短 + 20% 长）：Pure DP vs Static CP vs `Nano-DyCP` Goodput/TPOT 交叉曲线、AscendC `DycpAttentionUpdate` 加速、MTP 接受率 $\alpha$ 扫描曲线 |
| **第 4 章：集中式 C++ 调度与 ZOS 零开销异步运行时** | 单入口锁步 `run_tick`；C++17 GIL-free 调度器 + 无锁 SPMC 共享内存环 `ShmBroadcast`；DeepInfer 风格 ZOS 一步异步流水（`remap` + 乐观预留 + 两种 FIA 长度修正档位） | **WSL 16 核 CPU 真实压测**：`Python Sync` vs `Python Async` vs `C++ Sync` vs `C++ + ZOS` 调度/打包/IPC 延迟分项对比；ZOS 与 Sync 逐 token 确定性等价 | NPU 端到端 Timeline 空泡（Idle Gap）压缩与高并发 TPOT 收益；Host 异步计数回传 vs 设备端掩码两档 ZOS 消融 |
| **第 5 章：基于 Mooncake 的跨并行度 Prefix Cache 与弹性 KV Pool / P2P 升维** | L1（Per-Rank HBM）+ L2（KV Pool）统一 `PrefixDirectory`；并行度无关 Key + 缓存感知选组；PD 分离 `DP→CP` 零重排拉取；**可切换迁移通道**（`kv_pool_relay` 冷中转 / 后台增量预刷盘热拉取 vs `p2p_direct` 同机卡间直传 vs `auto` 混合策略）的在线 `DP→CP` 升维 | `LocalShmKVPool` + `ShmPeerTransfer` 完整仿真：跨 `DP↔CP` 命中率、LRU 淘汰回退、三种迁移通道字节/回执一致性与回本步数模型 | 真实 `MooncakeDistributedStore` + `TransferEngine` 同机 P2P：多轮/Agent 负载 TTFT 下降、跨宽度复用率、**KV Pool 冷/热中转 vs 同机 HCCS P2P 直传** 升维暂停毫秒数与回本步数对比 |

---

## 2. 六条冻结的架构铁律

在编写任何实现代码前，以下 6 条约束作为全仓库不可违背的架构基线：

1. **逻辑计划与后端物化严格分离**：调度器只产出不可变、纯值类型的逻辑 `StepPlan`；每个 Worker 后端在执行前通过 `AttentionBackend.prepare(plan, prev_feedback, slot)` 结合上一步设备反馈物化出槽位绑定的 `PreparedStep`（修正位置、写槽位、本地可见长度、Host 长度数组或设备掩码）。
2. **全链路显式携带五元组标识**：所有跨步反馈（ZOS `remap`）、传输回执与提交记录均携带 `(request_id, incarnation, placement_epoch, prev_tick, model_role)`。请求取消重入、升维切换 epoch 后，任何迟到反馈均视为不匹配并安全丢弃，绝不污染新状态。
3. **跨后端统一的全局有序集合通信表**：单入口 `run_tick()` 本身不足以消除死锁；所有集合通信（CP LSE 合并、MoE EP dispatch/combine、授权采样广播、home 广播）统一编入 `CollectiveSchedule`，按全局唯一键 `(tick, phase, layer_id, group_id, collective_ordinal)` 执行。`InProcessComm`、Gloo 与 HCCL 共享完全一致的调度序；空闲 Rank 仍须参与所属通信组已排程的通信（如接收他卡路由来的 MoE Expert token）。
4. **KV 状态四元分离与四重独立钉扎（Pinning）**：
   - 严格区分 `committed_kv_frontier`（逻辑已提交边界）、`reserved_kv_frontier`（乐观预留边界）、`resident_mask`（物理驻留副本位图）与 `active_owner`（当前 `epoch` 唯一生效的注意力计算归属卡，防止同一块在 LSE 分母中被重复计入）。
   - 物理块可回收条件严格为四重计数同时归零：
     ```text
     recyclable = (logical_ref_count == 0)
               && (io_pin_count == 0)
               && (migration_pin_count == 0)
               && (outstanding_compute_fences == 0)
     ```
5. **结构精确等价 + 数值校准容差等价**：由于浮点加法与乘法结合律不成立，分片 LSE 合并及前置 $W_h^{UV}$ 投影与单卡稠密 FP32 注意力在理论上**不可能**保证通用 FP32 逐比特一致（例如权重相等的 `[2^26, 0, 0, 0, -2^26, 1, 0, 0]` 即可构造出 0 vs 1/8 的舍入分叉）。因此验收标准分为两层：
   - **必须 100% 精确一致**：调度计划、物理块映射、可见长度、因果掩码、KV Pool/迁移字节、同构确定性回放；
   - **以 FP64 稠密参考为真值按校准容差检验**：FP32 中间注意力输出（初始基准 `atol=1e-5, rtol=1e-5`）与端到端 Logits（初始基准 `1e-4`），有足够裕度的 Greedy 采样结果精确一致。
6. **单写者调度内核（Single-Writer `SchedulerCore`）**：只有 `SchedulerCore` 可以修改逻辑请求状态、物理块分配、前缀目录与 Placement Epoch；后台 I/O 线程、准入查询线程与异步完成通道只能向有序 `EventBatch` 队列投递完成回执，严禁直接并发修改调度器状态。

---

## 3. 硬件与后端抽象边界（CPU → 昇腾 NPU 零核心改写）

为确保 `engine/`、`scheduler/`、`memory/`、`model/` 四个核心目录在迁移至昇腾时**零修改**，必须将**内存分配、元数据物化、计算图回放、异步生命周期**与计算/传输内核一并纳入抽象层，冻结以下 6 个 Protocol 契约（5 个基础运行时协议 + 1 个独立的同机卡间直传协议 `PeerTransferBackend`）：

### 3.1 六大后端协议定义

```python
class AttentionBackend(Protocol):
    def capabilities(self) -> AttentionCapabilities: ...
    def kv_layout(self, model_spec: ModelSpec) -> list[KVRegionSpec]: ...
    def prepare(
        self,
        rank_plan: RankPlan,
        prev_feedback: DeviceFeedback | None,
        slot_id: int,
    ) -> PreparedStep: ...
    def write_kv(
        self,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
        k_nope: Tensor,
        k_pe: Tensor,
        layer_id: int,
    ) -> None: ...
    def local_attention(
        self,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
        q_nope: Tensor,
        q_pe: Tensor,
        layer_id: int,
    ) -> tuple[Tensor, Tensor]: ...  # (local_out, local_lse_fp32)
    def merge(
        self,
        prepared: PreparedStep,
        local_out: Tensor,           # 已完成前置 W_UV 投影或原始潜变量，按配置决定
        local_lse: Tensor,
        comm: CommBackend,
        layer_id: int,
    ) -> Tensor: ...

class CommBackend(Protocol):
    def create_groups(self, registry: BuddyGroupRegistry) -> None: ...
    def session(self, group_id: int, slot_id: int) -> AbstractContextManager[CommSession]: ...
    def all_gather_into(self, group_id: int, out: Tensor, inp: Tensor) -> WorkHandle: ...
    def broadcast_(self, group_id: int, tensor: Tensor, group_src: int) -> WorkHandle: ...
    def all_to_all_v(
        self,
        group_id: int,
        out: Tensor,
        inp: Tensor,
        out_splits: list[int],
        in_splits: list[int],
    ) -> WorkHandle: ...
    def all_reduce_(self, group_id: int, tensor: Tensor, op: str = "sum") -> WorkHandle: ...
    def close(self) -> None: ...

class KVPoolBackend(Protocol):
    def register(self, regions: list[KVRegion]) -> None: ...
    def lookup(self, keys: list[str]) -> list[bool]: ...
    def submit_get(self, cmd: TransferGetCmd) -> TicketId: ...
    def submit_put(self, cmd: TransferPutCmd) -> TicketId: ...
    def poll(self) -> list[TransferReceipt]: ...
    def cancel(self, ticket: TicketId) -> None: ...
    def drain(self) -> None: ...
    def unregister(self) -> None: ...

class PeerTransferBackend(Protocol):
    """同机卡间异步 P2P 块直传通道（与主计算流 CommBackend 严格解耦，不阻塞其他 RUNNING 请求）。"""
    def register(self, regions: list[KVRegion]) -> None: ...
    def can_direct_transfer(self, src_rank: int, dst_rank: int) -> bool: ...
    def submit_peer_copy(self, cmd: PeerCopyCmd) -> TicketId: ...
    def poll(self) -> list[TransferReceipt]: ...  # 与 KVPoolBackend 共用同一套 TransferReceipt 回执结构
    def cancel(self, ticket: TicketId) -> None: ...
    def drain(self) -> None: ...
    def unregister(self) -> None: ...

class StreamEventBackend(Protocol):
    def allocate(self, spec: TensorSpec, pinned: bool = False) -> Tensor: ...
    def stream(self, kind: Literal["compute", "comm", "copy", "io"]) -> StreamHandle: ...
    def copy_(self, dst: Tensor, src: Tensor, stream: StreamHandle) -> EventHandle: ...
    def record(self, stream: StreamHandle) -> EventHandle: ...
    def wait(self, stream: StreamHandle, event: EventHandle) -> None: ...
    def query(self, event: EventHandle) -> bool: ...
    def synchronize(self, event: EventHandle) -> None: ...
    def capture(self, key: GraphKey, fn: Callable[[], None]) -> GraphHandle: ...
    def replay(self, handle: GraphHandle) -> None: ...

class ModelAdapter(Protocol):
    def spec(self) -> ModelSpec: ...
    def load_weights(self, checkpoint_or_seed: Any, rank: int, world_size: int) -> None: ...
    def embed(self, token_ids: Tensor) -> Tensor: ...
    def project_qkv(self, layer_id: int, hidden: Tensor, positions: Tensor) -> QKVProjection: ...
    def project_value(self, layer_id: int, attn_latent: Tensor) -> Tensor: ...
    def finish_attention(self, layer_id: int, attn_v: Tensor, residual: Tensor) -> Tensor: ...
    def route(self, layer_id: int, hidden: Tensor) -> RoutingPlan: ...
    def experts(self, layer_id: int, hidden: Tensor, routing: RoutingPlan, comm: CommBackend, moe_mode: str) -> Tensor: ...
    def logits(self, hidden: Tensor) -> Tensor: ...
    def draft(self, hidden: Tensor, token_ids: Tensor, prepared: PreparedStep, kv_regions: RegionHandles) -> DraftOutput: ...
    def verify(self, target_logits: Tensor, draft_tokens: Tensor, rng_state: Tensor) -> VerifyOutput: ...
```

### 3.2 前置建模的昇腾专属硬件契约（避免后期返工）

1. **FIA 长度能力分级（`AttentionCapabilities.length_mode`）**：
   - `HOST_EXACT`（Phase 1/首版昇腾必选）：`prepare()` 消费由独立异步事件拷回 Host 的上一步接受计数 `accepted_counts_host`，精确生成 `actual_seq_lengths_kv: list[int]`（匹配 `aclnn` 将 `at::IntArrayRef` 转为 `aclIntArray` 的约束）。
   - `DEVICE_EXACT`（FlashMLA / 自定义 CATLASS 内核模式）：直接消费设备端张量长度。
   - `HOST_UPPER_BOUND_WITH_DEVICE_MASK`（昇腾算子协同进阶模式）：Host 传乐观上界长度，由 `DycpMtpMetaKernel` 在设备侧根据 `prev_num_accepted_tokens` 生成精确因果掩码。上线前须在 NPU 实测通过“越界读地址合法 + 掩码零污染”硬件准入关。
2. **显式注册的连续 KV 区域（`KVRegion`）**：
   - 描述为 `KVRegion(region_id, generation, model_role, layer, component, dtype, block_count, block_stride_bytes, alignment, storage)`；支持 Target / Draft 分离以及 MLA `k_nope` / `k_pe` 独立注册（对齐 `model_runner_v1.py:3064-3151` 的 2 MiB 对齐与分组件注册，采用按 `region_id` 幂等注册表彻底消灭 `GlobalTE.is_register_buffer` 全局布尔陷阱）。
3. **多维计算图键与 Scratch 消费者生命周期**：
   - 异构 Buddy 子组下，`(T, C)` 二维键不再唯一，图签名升级为：
     `GraphKey = (model_role, phase, query_bucket, layout, dtype, collective_schedule_sig, ep_capacity, buffer_slot)`。
   - 通信 Scratch 缓冲区（对齐 `DeepInfer/deepinfer/model_executor/parallel_utils/cp.py:34-95`）严格满足：**只有最后一个消费者事件完成后，才允许下一 session 复用该 scratch 槽位**（仅通信本身完成不足以释放）。
   - MoE EP 同时支持 **固定容量填充 EP（Graph 友好）** 与 **变长 `all_to_all_v` Eager 回退**（规避 `token_dispatcher.py:507-542` 内部 Host 同步破坏静态图）。

### 3.3 CPU 原型 ↔ 昇腾 NPU 插件映射表

| 协议 | WSL CPU 原型实现（本阶段开发） | 昇腾 910B/A2/A3 生产插件（后期替换） |
| :--- | :--- | :--- |
| `AttentionBackend` | `CpuMlaAttentionBackend`（`Virtual-1Q` + 显式预置 $W^{UV}$ + 安全 LSE 合并）+ `SimAscendRestrictiveBackend`（刻意强制 `B=128` 静态缓冲、Host 长度、延迟事件、图键校验以验收零核心改写） | `AscendFiaDycpBackend`（`torch_npu` FIA + 自研 AscendC `DycpAttentionUpdate` + `DycpMtpMetaKernel`） |
| `CommBackend` | `InProcessComm`（单进程协程/分阶段确定性仿真）+ `GlooComm`（真多进程 `torch.distributed` Gloo） | `HcclComm`（HCCL + `CPManager` 预分配连续桶） |
| `KVPoolBackend` | `LocalShmKVPool`（共享内存/进程内 KV 池：精确字节回执、可注入 LRU 淘汰与模拟 RDMA 带宽/延迟） | `MooncakeKVPool`（~250 行直连 `MooncakeDistributedStore` + `TransferEngine`） |
| `PeerTransferBackend` | `InProcessPeerTransfer`（单进程跨 Rank 块直拷）+ `ShmPeerTransfer`（多进程共享内存 `KVRegion` 带外零拷贝直传，支持延迟/故障注入） | `MooncakeP2PBackend`（复用 `TransferEngine("ascend")` 单边 HCCS/RDMA 显存直传，不占主计算 HCCL 流）或 `HcclSideP2PBackend`（独立侧通信组兜底） |
| `StreamEventBackend` | `CpuStreamEventBackend`（支持确定性事件重排/延迟注入以暴露竞争条件） | `NpuStreamEventBackend`（`torch_npu.npu.Stream` / `Event` / `ACLGraph`） |
| `ModelAdapter` | `TinyDeepSeekAdapter`（3 层 Dense→MoE→MoE，MLA + 1 层递归 MTP） | `DeepSeekV2LiteAdapter`（27 层 MLA + MoE，权重复用 HF/Safetensors + 可控接受率/蒸馏 MTP） |

---

## 4. 核心子系统详细设计

### 4.1 一等公民 `Placement` 与 Buddy 通信组拓扑

```python
@dataclass(frozen=True)
class Placement:
    epoch: int                         # 每次扩缩容单调递增
    home_rank: int                     # 唯一逻辑进度权威、唯一采样权威、MTP 与 home_only MoE 归属卡
    target_team: tuple[int, ...]       # 规范化升序 Buddy 团队，如 (2, 3) 或 (0, 1, 2, 3)
    draft_team: tuple[int, ...]        # 默认 (home_rank,)；支持未来扩展为多卡草稿
    moe_mode: Literal["replicated", "home_only"]
```

- **Buddy 二叉子组（$W$ 为 2 的幂，全局预建 $W-1$ 个多卡组）**：
  - 例如 $W=4$ 时预建：`G0=[0,1]`、`G1=[2,3]`、`G2=[0,1,2,3]`（以及各单卡组）。
  - **PyTorch Gloo / HCCL 建组规范**：所有 World Rank（含非成员）按完全一致的顺序调用 `dist.new_group(ranks)`；组内 Rank 规范化为升序；`broadcast_` 显式区分全局 `src` 与组内 `group_src`（测试强制覆盖非零主卡如 `team=[2,3], home_rank=3`）。
  - **逻辑进度唯一权威**：彻底废除 `cp_rank == 0` 硬编码，所有 `committed_kv_frontier` 推进与外部输出去重统一由 `rank == placement.home_rank` 负责；采样结果按 `(target_team, home_rank)` 分组从 `home_rank` 广播至 `target_team`。
- **Gloo 集合通信可移植策略**：
  - 严禁调用 Gloo 未实现的 list 版 `all_to_all`（`torch/csrc/distributed/c10d/Backend.hpp:265-271` 会抛异常）；统一使用 `all_to_all_single`（`alltoall_base`）打包张量，并保留“定长填充 `all_gather` + 本地筛选”作为变长零切片兜底。

### 4.2 Query-Centric 执行与 MLA 前置 $W^{UV}$ 通信压缩

1. **不再强制批首重排，按 Buddy 组维护有序索引向量 $I_g$**：
   - 显式分离 $N$（请求数）、$C$（CP 请求数）、$T = \sum_{i=0}^{N-1} q_i$（本地验证 Query 行数）以及每个活跃 Buddy 组 $g$ 的参与行索引 $I_g$（长度 $T_g$，一般 $T_g \neq C$）。
   - 对全局位置 $p$（可见长度 $m = p + 1$）、团队宽度 $P$、块大小 $B$、团队内序号 $r \in [0, P)$，本地精确可见 KV 长度及写归属公式为：
     $$L_r(m) = B\left\lfloor\frac{m}{PB}\right\rfloor + \operatorname{clip}\!\Big(m \bmod (PB) - rB,\; 0,\; B\Big), \qquad \sum_{r=0}^{P-1} L_r(m) = m$$
     $$\text{owner\_team\_idx}(p) = \left\lfloor\frac{p}{B}\right\rfloor \bmod P, \quad \text{local\_col}(p) = \left\lfloor\frac{p}{PB}\right\rfloor$$
   - 展平为 `Virtual-1Q`（每条验证 query 独立一行，携带自己的 `local_kv_len` 与重复后的 `block_table` 行），天然杜绝 `sparse_mode=3` 跨块因果泄漏。
2. **前置 $W_h^{UV}$ 线性投影（通信字节直降 $3.98\times$）**：
   - 利用无偏置线性映射交换律：$\left(\sum_r \alpha_{r,h} Z_{r,h}\right) W_h^{UV} = \sum_r \alpha_{r,h}\left(Z_{r,h} W_h^{UV}\right)$。
   - **安全空分片清洗（防 `0 * NaN` 与全空 Padding）**：
     - 对 `local_kv_len == 0` 的行，在投影**之前**强制清零 $Z_{r,h} \leftarrow 0$ 且 $\ell_{r,h} \leftarrow -\infty$；
     - 在调用 `project_value`（显式将 `[T, H, d_latent]` 转置为 `[H, T, d_latent]` 做 BMM 再转回，彻底修掉 `view` 错位 Bug）后，仅对 $I_g$ 切片打包 `[v_out (d_v), lse (1)]` 执行 `all_gather_into`；
     - 归并时计算 $m = \max_r \ell_r$：对全空 padding 行（$m = -\infty$）直接输出全零跳过 `exp(lse - m)`；对真实请求若出现所有分片皆空则断言报错。
   - 生产维（`kv_lora_rank=512, v_head_dim=128`）下，每头通信从 `513 FP32` 降至 `129 FP32`（减少 **74.9%**），同时保留开关支持与后置投影路径做 A/B 消融验证。

### 4.3 集中式调度内核、共享二进制 ABI 与 ZOS 一步异步流水

#### (1) 双执行模式与统一 `SchedulerCore` 契约

- **双执行模式**（共用同一份 Worker 执行程序与 `CollectiveSchedule`）：
  1. `InProcessComm`：单进程协作式多 Rank 执行器（在集合通信边界挂起并校验全体参与者的组号、序数、shape、dtype 与无环依赖，防止顺序执行死锁），用于毫秒级单元测试与确定性 Fuzz；
  2. `GlooComm + ShmBroadcast`：真实 `mp.spawn` 多进程（WSL 上默认 `W=4`、每进程 `torch.set_num_threads(1)`，附加 `W=8` 冒烟），验证真实跨进程集合通信、无锁 SPMC 共享内存环及异常退出回收。
- **`ShmBroadcast` 健壮性加固（改良自 `DeepInfer/csrc/shm_broadcast.cpp`）**：
  - 每次进程组启动生成唯一 POSIX 名称；全员 attach 确认后由 creator 立即 `shm_unlink`；
  - 传输**定界、带版本号的扁平二进制帧**（彻底替换 `DeepInfer` Python 层的 `pickle` 封包）；
  - 独立实现执行完成通道（ring 读游标仅代表字节已拷贝，不代表模型已算完）与监督进程/超时中止机制，防止某 worker 异常退出导致其余进程无限 `cpu_relax()` 自旋；避免与 Python 3.12 `multiprocessing.shared_memory` 的 `resource_tracker` 混用。

#### (2) Python 黄金参考与 C++17 GIL-Free 调度器的共享 ABI

- **Phase 1** 先用纯 Python 实现 `PythonSchedulerCore` 作为行为真值；
- **Phase 2** 用本地 `g++ 12.2.0` + PyTorch 内置 `pybind11 2.13.6`（不链接 `libtorch`，不引入 GCC 12 缺失的 `<format>`）编译独立 C++17 扩展 `nano_dycp._C`，实现 `CppSchedulerCore` + `ShmBroadcast`；
- 绑定层遵循 **“校验缓冲 → 持有归属存储 → `py::gil_scoped_release` → 纯 C++ 状态迁移与不可变计划编码 → 重新获取 GIL → 返回自有/租借槽位计划视图”**（规避 `DeepInfer` `pybind_scheduler.cpp:44-58` 借用缓冲区被下次调用覆写的重叠风险）。
- 核心扁平值结构（固定宽度整型、显式字节序与偏移，零 Python 对象与裸指针）：
  - `PlanHeader(abi_version, total_bytes, tick, world_size, section_offsets...)`
  - `RequestHandle(request_id, incarnation)`
  - `Placement(epoch, home_rank, target_group_id, draft_group_id, moe_mode)`
  - `QueryPlan(req_handles, q_offsets, spec_offsets, remap_keys, reserved_frontiers)`
  - `RankPlan(block_tables, block_owners, per_group_merge_indices, transfer_cmds)`
  - `CollectiveOp(tick, phase, layer_id, group_id, ordinal, op_kind, src_rank, shape, dtype)`
  - `Completion(tick, request_id, incarnation, epoch, op_id, status, accepted_count, verified_bytes)`

#### (3) ZOS 一步异步流水与多块原子预留

对齐 `DeepInfer/deepinfer/worker/worker.py:115-204` 的四步重叠，但补齐动态 CP + MTP 交叉竞争约束：
1. **Step 1（提交第 $N$ 步前向）**：`AttentionBackend.prepare()` 基于 `StepPlan(N)` 与第 $N-1$ 步设备反馈，**联合重算**真实位置、写块归属 `owner`、写槽位 `write_slot` 及本地可见长度 $L_r$（拒绝采样若导致跨块退回，不能只改长度不改写归属！）。
2. **Step 2（重叠后处理第 $N-1$ 步）**：等待 `sample_end_evt(N-1)`，推进 `committed_kv_frontier`（$F' = F + 1 + a$，经 EOS 与最大长度截断），将新跨过完整块边界且已提交的不可变块加入 L2 `PUT` 队列（先加 `io_pin_count++`），释放不再钉扎的块。
3. **Step 3（执行第 $N$ 步验证采样 + 单卡 MTP 草稿）**：在 `home_rank` 上执行拒绝采样，打包定长 `[C_g, K+1]` 广播给所属 `target_team`；在 `home_rank` 上执行单卡 MTP 草稿步 $0 \dots K-1$ 并打点 `sample_end_evt(N)`。
4. **Step 4（提交或延后）**：ZOS 开启时将 `curr_step_state` 存为 `prev_step_state` 立即返回下一轮；关闭时原地同步后处理；全局空队列时仍需触发 Flush Tick 以退休上一步在途状态。
5. **多块原子预留公式**：在途窗口总上限 $R = F + \sum_{\text{inflight}}(K_i + 1)$（单步重叠为 $F_{N-2} + 2(K+1)$）。**严禁沿用 `DeepInfer` `_append_slot` 每次最多分配 1 块的假设**（`scheduler.hpp:863-875`），在 `B=4` 或 $K=3$ 跨越多个块时必须一次原子预留所需的全部跨 Rank 块增量。

### 4.4 统一 L1/L2 `PrefixDirectory`、容错回执与在线 `DP → CP` 升维

#### (1) 并行度无关两级前缀目录

- 规范 Key：`dycp-v1/{model_ver}/b{B}-pa-{dtype}/target/{xxh64_hex}`（Key 不含 `dp_rank`、`cp_rank`、`cp_size`；仅对**已提交且写完的不可变满块**计算链式哈希，绝不对投机预留区或调度长度提前哈希）。
- 目录项 `PrefixEntry(prefix_hash, l1_rank_mask, l1_block_id[W], l2_state)`：
  - 请求准入时在异步查询线程调 `KVPoolBackend.lookup(keys)` 后以事件入队，热路径零网络 RPC；
  - 分配目标团队 `team`（宽 $P$）时，优先评估各候选 Buddy 子组的 L1 本地命中块数（**缓存感知选组**）；
  - 按全局逻辑块号 $b$ 映射：`owner = team[b % P]`，`local_col = b // P`——若 `owner` 已在 `l1_rank_mask` 命中则直接 `logical_ref_count++` 零拷贝复用，否则分配本地空页并下发 L2 `GET`；
  - 保留至少最后 1 个 Prompt Token（即便全块命中）以确保产出首个 Logits。

#### (2) `LOADING_KV` 非阻塞与精确字节回执校验

- 解决原 PR 自锁：处于 `LOADING_KV` 的请求持有已分配的槽位与物理页租约；加载完成后复用原租约，仅校验增量需求，且允许其他短请求越过等待加载的长请求优先执行。
- 每条 `GET`/`PUT` 回执必须包含 `(key, expected_bytes, actual_bytes, status, dst_generation)`：
  - 若某块因 L2 LRU 淘汰或传输失败导致 `actual_bytes != expected_bytes`，保留“最长完全验证连续前缀”，从首个失败块起自动回退重算；
  - 若某传输超时未能确认 DMA 静止，必须隔离（Quarantine）目标物理块直至后端确认静止后再回收，绝不凭超时强行复用。

#### (3) 在线 `DP → CP` 升维五态事务机与可切换迁移通道

当单卡 DP 请求增长超过阈值（优先对齐满块边界 $F \bmod B = 0$）且收益模型 $\widehat{N}_{\text{remain}} \cdot (t_{\text{step}}(1) - t_{\text{step}}(P)) > t_{\text{migrate}}(\text{channel})$ 为正时，启动带 `epoch` 版本号的五态迁移。`TRANSFERRING` 阶段将**迁移事务控制面**与**底层搬运通道**解耦，支持通过配置在三种 `MigrationChannel` 模式间一键切换（同时保留 L1 本地命中短路）：

| 通道模式（`MigrationChannel`） | 搬运路径（针对 $M - M_{\text{keep}}$ 个需迁出的非本地块） | 适用场景与毕设对比定位 |
| :--- | :--- | :--- |
| **`kv_pool_relay`**（KV Pool 中转） | 若块在 `PrefixDirectory` 中已处于 `l2_state == AVAILABLE`（后台增量 `PUT` 已落盘），**跳过 `PUT`**，新成员直接并发 `KVPoolBackend.submit_get`；否则原卡先 `submit_put`，收齐回执后再由新成员并发 `submit_get` | 统一 PD 分离与 Prefix Cache；顺手把升维块沉淀进 L2 全局前缀池；可在实验中拆出“冷中转 (`PUT+GET`)”与“热预刷盘 (`GET-only`)”两条曲线 |
| **`p2p_direct`**（同机卡间 P2P 直传） | 原卡直接通过 `PeerTransferBackend.submit_peer_copy` 将已注册 `KVRegion` 中的源块**单跳直传**到目标卡物理页（不经 Host DRAM/Store 中转）；可选 `also_persist_l2=True` 在迁移关键路径之外异步顺手落盘 L2，不拖慢 `EPOCH_COMMIT` | 无外部 KV Pool 或冷数据（未预刷盘）同机升维；直接吃满同机 HCCS/SHM 带宽，将 2-hop 降为 1-hop |
| **`auto`**（混合代价感知策略） | 按块粒度动态分流：① 目标卡 L1 已命中 → 零拷贝复用；② `l2_state == AVAILABLE` → 走 L2 `GET` 避免争抢原卡显存带宽（或按估计带宽选优）；③ 冷块且同机可达（`can_direct_transfer == True`）→ 走 `p2p_direct`；④ 跨机/不可直达 → 自动回落 `kv_pool_relay` | 生产默认策略，兼顾 L2 预热命中与冷块 1-hop 低时延 |

五态事务契约与双通道共享安全铁律如下：

| 状态 | 核心动作与退出条件 |
| :--- | :--- |
| **`DRAINING`** | 冻结该请求新的 Decode 排程，排空上一步 ZOS/MTP 在途反馈与写操作，丢弃未决草稿，并记录源卡 `compute_fence` 确保最后一次 `write_kv` 对 DMA/P2P 读可见 |
| **`SNAPSHOT`** | 冻结已提交前沿 $F$、源卡不可变物理块快照与 `generation`；对全部源块加 `migration_pin_count++` |
| **`TRANSFERRING`** | 为新团队 `target_team`（宽 $P$，主卡在团队内序号 $h$）预留目标块并加目标侧 `io_pin_count++` + `migration_pin_count++`；原卡原地保留 $M_{\text{keep}} = |\{b \in [0, M) : b \bmod P = h\}|$ 个属于自己的块并压缩本地页表（零拷贝）；其余 $M - M_{\text{keep}}$ 块先查目标卡 L1 短路，未命中块按选定 `MigrationChannel`（`kv_pool_relay` / `p2p_direct` / `auto`）在等待源卡 `compute_fence` 后带外异步搬运，统一通过 `TransferReceipt` 做精确字节与 `generation` 校验；MTP Draft KV 留在 `home_rank` 不迁移；若有未满尾块则采用独占归属或写时复制（COW） |
| **`EPOCH_COMMIT`** | 全员确认就绪且全部回执校验通过后，原子发布 `epoch + 1` 的新 `Placement`、更新 `active_owner`、释放源卡已迁出块与目标块的迁移/IO Pin；若任一通道失败则回滚目标预留（超时未静止块先隔离 Quarantine）并保持旧 `epoch` 继续服务 |
| **`RUNNING`** | 在新 `epoch` 下以 1-token Target Decode 无缝恢复，随后自动重启 MTP |

> **P2P 直传防死锁铁律**：`PeerTransferBackend` 必须工作在独立于主计算 `CommBackend` 的带外传输流（CPU 下为共享内存 `KVRegion` 直拷或独立 P2P 线程，昇腾下为 Mooncake `TransferEngine` 单边 RDMA/HCCS 或独立侧通信组），确保某请求处于 `TRANSFERRING` 期间，同 Domain 内其余 `RUNNING` 请求照常全速推进，绝不互相阻塞。

---

## 5. 仓库目录结构、Tiny-DeepSeek 黄金基准与五阶段落地计划

### 5.1 `/home/xiao/DyCP/nano_dycp` 规划目录树

```text
/home/xiao/DyCP/nano_dycp/
├── docs/
│   └── ARCHITECTURE.md              # 本文档（架构规范与验收标准）
├── nano_dycp/
│   ├── core/                        # 核心不可变数据契约（与后端解耦）
│   │   ├── types.py                 # RequestHandle, Placement, KVRegion, StepPlan, PreparedStep
│   │   ├── abi.py                   # 扁平二进制编解码与规范化 State Snapshot（Py/C++ 共享）
│   │   └── collective.py            # BuddyGroupRegistry & CollectiveSchedule 全局拓扑序
│   ├── scheduler/                   # 单写者调度控制面
│   │   ├── interface.py             # SchedulerCore 协议与 EventBatch
│   │   ├── py_scheduler.py          # Phase 1: Python 黄金参考调度器（含预算、队列、升维决策）
│   │   └── cpp_scheduler.py         # Phase 2: 包装 nano_dycp._C 的 CppSchedulerCore
│   ├── memory/                      # KV 内存与前缀状态机
│   │   ├── page_manager.py          # 四重独立 Pin 计数物理页分配器 & DeferredRelease
│   │   ├── prefix_dir.py            # L1(rank_mask) + L2(KVPool) 统一 PrefixDirectory
│   │   └── migration.py             # DP -> CP 五态迁移事务机
│   ├── engine/                      # 执行驱动与异步流水
│   │   ├── worker.py                # 单入口锁步 run_tick + ZOS 四步重叠循环
│   │   ├── engine.py                # DomainEngine 顶层编排（支持 Sync/ZOS 切换）
│   │   └── speculative.py           # 拒绝采样器、定长 [C, K+1] 广播、单卡 MTP 控制
│   ├── model/                       # 纯净显式传参模型编排（零全局 ForwardContext）
│   │   ├── deepseek_mla.py          # Tiny-DeepSeek MLA + MoE + MTP 通用层编排
│   │   └── dense_oracle.py          # 独立非分页 FP64/FP32 稠密参考实现（真值 Oracle）
│   └── backends/                    # 可插拔硬件后端（未来昇腾仅在此新增 ascend/）
│       ├── protocols.py             # 六大 Backend Protocol 定义（含 KVPoolBackend & PeerTransferBackend）
│       ├── cpu/
│       │   ├── attention.py         # Virtual-1Q、前置/后置 W_UV、安全 LSE 合并
│       │   ├── comm_inproc.py       # 协作式单进程多 Rank 仿真通信器（含契约校验）
│       │   ├── comm_gloo.py         # 多进程 PyTorch Gloo + ShmBroadcast 封装
│       │   ├── kv_pool_shm.py       # LocalShmKVPool（精确字节回执 + 故障/LRU 注入）
│       │   ├── peer_transfer.py     # InProcessPeerTransfer & ShmPeerTransfer（同机带外 P2P 直传）
│       │   ├── stream_event.py      # CpuStreamEventBackend（可注入延迟/重排）
│       │   └── sim_ascend.py        # 刻意受限的 SimAscendRestrictiveBackend（零改写验收）
│       └── ascend/                  # Phase 5 占位：昇腾机器上接入 FIA/AscendC/HCCL/Mooncake(Store+P2P)
├── csrc/                            # Phase 2: 纯 C++17 GIL-free 调度器与 SPMC 共享内存环
│   ├── abi_layout.hpp
│   ├── block_prefix.hpp
│   ├── scheduler_core.hpp
│   ├── shm_broadcast.cpp
│   └── pybind_module.cpp            # 基于 PyTorch 内置 pybind11 2.13.6 + g++ 12.2 编译
├── tests/
│   ├── test_oracle_mla.py           # 稠密 vs 分页/DyCP/前置 W_UV/空分片/轴转置 数值与结构测试
│   ├── test_mtp_causal.py           # 跨块 MTP 因果零泄漏、各拒绝位置、异构宽度测试
│   ├── test_zos_equivalence.py      # Sync vs ZOS（含重排/EOS/拒绝改写归属/尾步 Flush）
│   ├── test_prefix_and_promote.py   # L1/L2 跨宽度复用、LRU 回退、四重 Pin、在线 DP->CP 升维
│   ├── test_cpp_conformance.py      # Python vs C++ 调度器逐 Tick 差分一致性测试
│   ├── test_gloo_shm.py             # 真多进程 Gloo + ShmBroadcast + 故障注入与清理测试
│   └── test_sim_ascend_gate.py      # 受限模拟昇腾后端零核心改写回归门禁
└── benchmarks/
    └── bench_cpu_scheduler.py       # Python Sync/Async vs C++ Sync/ZOS 四段耗时微基准
```

### 5.2 Tiny-DeepSeek 黄金数值 Oracle 参数与不变量测试矩阵

| 参数 | Tiny Oracle 值 | 生产维专项注意力单测值 | 设计理由 |
| :--- | :---: | :---: | :--- |
| World Size $W$ | `4` | `4` / `8` | 完整覆盖 Buddy 树 `{1, 2, 4}` 与非 0 主卡 `[2,3]` |
| Target 层数 | `3`（Dense → MoE → MoE） | `1`（MLA 单层） | 3 层可让漏广播的 `home_only` MoE 错误在下一层 Attention 暴露 |
| `hidden_size` / `num_heads` | `64` / `4`（`kv_heads=1`） | `2048` / `16` | $T \neq H$ 且轻量毫秒级跑完 |
| `kv_lora_rank` / `qk_nope` / `qk_rope` / `v_head_dim` | `32` / `12` / `4` / `8` | `512` / `128` / `64` / `128` | 保留吸收态缩放因子 $1/\sqrt{d_{\text{nope}}+d_{\text{rope}}}$（$1/\sqrt{16}$）与 $3.98\times$ 通信压缩比验证 |
| MoE 配置 | `8` routed (`top_k=2`) + `1` shared，`inter=32` | — | 覆盖跨卡负载倾斜、零 token 专家与并列门控分数 |
| `vocab_size` / `block_size` $B$ | `127` / `4` | `—` / `128` | 极小块 `B=4` 在短序列上即可高密度触发跨块与多块预留边界 |
| MTP 配置 | `1` 层递归预测器，`K = 0..3` | `K = 0..2` | 覆盖全部拒绝位置、全接受、EOS 截断与跨块写归属回退 |

**必测不变量清单**：
1. **Placement & Buddy 拓扑**：混合宽度 `1, 2, 4`、并行 `[0,1]+[2,3]`、全组 `[0,1,2,3]`、非零 `home_rank=3`、闲卡参与 EP/CP 同步无死锁；
2. **Query-Centric & 分页边界**：DP/CP 交错排列（不强排批首）、变长 $q_i \in \{1..4\}$、长度遍历 `1, B-1, B, B+1, PB-1, PB, PB+1`、随机物理块号打乱；
3. **空分片与投毒测试**：单有效分片 + 多空分片、在无效 KV 槽位填充 `NaN/1e30`（验证因果掩码与 `local_kv_len` 零读取污染）、全空 Padding 行安全处理；
4. **MLA 数学等价与通信压缩**：Dense（显式物化 $K^N, V$，FP64 Oracle）vs Absorbed vs 后置 $W^{UV}$ vs 前置 $W^{UV}$，验证前置压缩字节数精确降低；
5. **MoE 双模式**：`replicated` vs `home_only` 对输出 hidden state 与后续层一致性验证，以及零 token rank 仍参与 EP 通信；
6. **MTP 跨块零泄漏 & ZOS 竞争防护**：遍历每个拒绝位置 $a \in [0, K]$、覆盖“拒绝后写归属跨块退回另一张卡”的 Race 1、覆盖“取消重入/升维后迟到 ZOS 反馈”的 Race 2、覆盖 EOS 尾步 Flush；
7. **L1/L2 前缀与多通道在线升维**：DP 写入 → CP=4 跨宽度复用（1 块 L1 零拷贝 + 3 块 L2 拉取）、L2 LRU 淘汰触发精确字节校验失败并回退重算、`LOADING_KV` 非阻塞与防自锁（Race 3）、全块偏移上的在线 `DP→CP` 升维与 $M_{\text{keep}}$ 保留验证（Race 4，**同时覆盖 `kv_pool_relay` 冷/热、`p2p_direct` 与 `auto` 三种模式并校验迁移后 KV 字节 100% 一致、失败回滚与双端 Pin 释放**）、高并发 `PUT/GET/P2P` 下的四重 Pin 零提前复用（Race 5）。

### 5.3 五阶段研发与验证路线

```text
Phase 1（CPU 核心与黄金验证）
  └─ 冻结六大 Protocol + 核心类型 + PythonSchedulerCore + PageManager
  └─ Tiny-DeepSeek + Dense FP64 Oracle + InProcessComm + CpuMlaAttentionBackend
  └─ 跑通单卡/多卡混批、Buddy 子组、前置 W_UV、home_only MoE、MTP 因果零泄漏

Phase 2（C++17 GIL-Free 调度器与差分一致性）
  └─ 基于本地 g++ 12.2 + PyTorch 内置 pybind11 2.13.6 编译 csrc/ (CppSchedulerCore + 二进制 ABI)
  └─ Python vs C++ 调度器逐 Tick 全状态差分测试 100% 通过
  └─ 跑出 WSL 16 核 CPU 调度核心 / 绑定 / 传输四段延迟基准曲线

Phase 3（真多进程 Gloo + ShmBroadcast + 故障注入）
  └─ 实现 GlooComm + 加固版 C++ ShmBroadcast（唯一命名 + 立即 unlink + 独立完成通道 + 超时中止）
  └─ W=4 常规 CI + W=8 冒烟 + Worker 崩溃/背压/清理无残留测试

Phase 4（ZOS + PrefixDirectory + LocalShmKVPool / ShmPeerTransfer + 在线 DP->CP 全集成 + 昇腾准入门禁）
  └─ 接通 ZOS 四步重叠循环、L1/L2 统一前缀目录、五态 DP->CP 在线升维（支持 kv_pool_relay / p2p_direct / auto 一键切换）
  └─ 实现 SimAscendRestrictiveBackend 验收“零核心改写”门禁
  └─ 产出毕设第 4/5 章全部 CPU 侧机制验证与调度/迁移微基准数据

Phase 5（昇腾 NPU 硬件接入与准入关卡）
  └─ 仅在 backends/ascend/ 接入：AscendFiaDycpBackend、AscendC DycpAttentionUpdate、
     DycpMtpMetaKernel、HcclComm、MooncakeKVPool、MooncakeP2PBackend、DeepSeekV2LiteAdapter
  └─ 显式硬件准入验证项：Mooncake GET/P2P 字节返回契约、FIA 乐观掩码语义、
     AscendC 算子精度、ACLGraph/HCCL 互操作、DeepSeek-V2-Lite MTP 权重/受控接受率评测
```
