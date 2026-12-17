# KV-AllGather CP 支持（DeepSeek-V4.1 SFT）

分支：`wjc_1217`　日期：2026-12-17

本分支让 Relax 的 `fsdp_turbo` 后端在 **SFT** 场景下支持
`distributed.kv_allgather_parallel_size > 1`（序列维 CP），
用于降低长样本的激活/loss 峰值显存。FSDPTurbo 侧的 CP 能力原本已具备，
本次只改 Relax 与运行配置。

---

## 1. 改动清单

| 文件 | 类型 | 说明 |
|---|---|---|
| `relax/backends/fsdp_turbo/turbo_config_utils.py` | 修改 | CP 下的 dp 尺寸计算 + 放开启动守卫 |
| `relax/backends/fsdp_turbo/model_utils.py` | 修改 | CP 组获取、target/mask 分片、序列填充 |
| `relax/backends/fsdp_turbo/actor.py` | 修改 | CP 下每个 microbatch 只放一条样本 |
| `relax/backends/fsdp_turbo/checkpoint.py` | 修改 | V4.1 Host-Engram 的 DCP 模型状态存取 |
| `configs/turbo_config/deepseek_v41_flash_4l.yaml` | 新增 | V4.1 4 层 SFT 配置（kv=1） |
| `configs/turbo_config/deepseek_v41_flash_4l_kvcp.yaml` | 新增 | 同上的 CP 版本（kv=4，含 indexer/padding 相关设置） |
| `scripts/training/sft/run-deepseek-v4.1-flash-4l-sft-fsdp-turbo-16npu.sh` | 新增 | 16 卡单机启动脚本 |
| `docs/kv_allgather_cp_relax.md` | 新增 | 本说明 |

> 配置文件与脚本中的 `model_name_or_path` / `ROOT` 为实验环境路径，
> 复用时按需替换；`--hf-checkpoint` 会覆盖模型路径。

---

## 2. 各文件改动说明

### 2.1 `turbo_config_utils.py`

**(a) `get_turbo_dp_size()`：CP 参与 data mesh 尺寸**

```python
# 改动前：只用 ulysses 作为 CP 因子
context = int(distributed.get("ulysses_parallel_size") or 1)
# 改动后：kv_allgather 与 ulysses 同属 "data" 轴
kv_context = int(distributed.get("kv_allgather_parallel_size") or 1)
context = kv_context * int(distributed.get("ulysses_parallel_size") or 1)
```

fsdp_turbo 的 mesh 是 `('data', 'kvallgather', 'ulysses', 'ctp')`，输入数据组大小为
`world / (kv_allgather * ulysses * tp)`。若不改，kv=4 时此处会算成 16，而 actor 侧
`parallel_state.get_group_size("data")` 为 4，启动时直接抛
`Turbo data mesh size ... does not match Controller sampler DP size ...`。

**(b) `validate_turbo_config()`：放开 KV-AllGather 守卫**

```python
kv_size = int(getattr(distributed, "kv_allgather_parallel_size", 1) or 1)
if kv_size > 1:
    if not allow_cp:                      # 仅 SFT
        raise ValueError("KV-allgather context parallel is supported for SFT only ...")
    if int(getattr(distributed, "ulysses_parallel_size", 1) or 1) != 1:
        raise ValueError("KV-allgather CP owns the whole sequence axis; keep ...ulysses_parallel_size=1.")
```

RL（GRPO）的 logprob/advantage 路径未做 CP 感知，因此继续拒绝。

### 2.2 `model_utils.py`

新增 4 个辅助函数：

| 函数 | 作用 |
|---|---|
| `_kv_cp_context()` | 取 kv CP 组 `(group, rank, size)`；未初始化或 size<=1 时返回 `(None, 0, 1)` |
| `_kv_cp_shard()` | 用模型同一个 splitter（`split_tensor_to_group`，`cal_split_sizes`，允许不整除）切分 |
| `_kv_cp_local_mask()` | 把监督 mask 补到序列长度后取本 rank 片 |
| `_kv_cp_pad_multiple()` / `_kv_cp_pad_inputs()` | 按 `cp_size * lcm(compress_ratios>1)` 右侧填充 |

接入点：

1. **`_forward_token_nll()`**：CP 分支泛化。关键点是
   **先在完整序列上做 next-token shift，再切本 rank 片**，否则跨 rank 边界会错一位：

   ```python
   targets = torch.full(input_ids.shape, -100, ...)
   targets[:, :-1] = input_ids[:, 1:]
   if kv_size > 1:
       targets = _kv_cp_shard(targets, cp_group, dim=1)     # 与模型同一 splitter
   else:
       targets = _cp_shard_targets(targets, cp_group, logits.size(1))   # 原 Ulysses
   ```

   同时禁止 `sft_targets`（chunk_loss 快路径）与 kv CP 同时使用。

2. **`sft_microbatch_loss()` / `sft_microbatch_nll_stats()`**：mask 按 kv 分片，
   `nll_sums` 走 `cp_all_reduce_forward_backward`（前向 SUM、反向 ×CP-size，
   抵消 FSDP 在 CP rank 上的梯度平均），`token_counts` 走 `all_reduce(SUM)`。

3. **训练/评测 microbatch 构造**：在 `_pad_batch` 之后、多模态 collate 之前填充：

   ```python
   cp_multiple = _kv_cp_pad_multiple(model)
   if cp_multiple > 1:
       input_ids, attention_mask = _kv_cp_pad_inputs(input_ids, attention_mask, cp_multiple, pad_id)
   mm_kwargs = _collate_multimodal_for_model(model, ..., input_ids, device)
   ```

   必须在 collate 之前：`_collate_multimodal_inputs_v41` 以 `input_ids` 的形状生成
   `token_types`，模型侧会校验两者同形。

### 2.3 `actor.py`

**`_aligned_microbatches()`：CP 下强制单样本**

```python
kv_cp_size = int(self.parallel_state.get_group_size("kvallgather") or 1)
if kv_cp_size > 1:
    microbatches = build_microbatches(lengths, None, 1)   # data.batch_size == 1
else:
    microbatches = build_microbatches(lengths, max_tokens, ...)
```

fsdp_turbo 对 CP 硬校验 `data.batch_size == 1`；而带 `--max-tokens-per-gpu` 时
原逻辑会忽略 `--micro-batch-size`，可能把多条样本打进一个 microbatch。

数据面无需改动：`_dp_size/_dp_rank` 本就取自 CP mesh 的 `data` 轴，
`_build_same_data_group()` 让同一 CP 组的 rank 复现同一批样本。

### 2.4 `checkpoint.py`

V4.1 的 Host-Engram 表由 sparse optimizer 持有（`_engram_host_offload`），
仅保存模型状态时也必须落盘。新增 `_has_dcp_model_state_hook()`，并给
`_AppState` 增加 `include_optim` 开关，使 DCP 的 save/load 能覆盖这部分权重。

---

## 3. CP 的硬性约束（配置须满足）

| 约束 | 来源 |
|---|---|
| `length <= max_seq_len` 且 `length % cp_size == 0` | `models/deepseek/deepseek_v41/context_parallel.py:44` |
| `(length/cp_size) % compress_ratio == 0` | 同上 `:46` |
| 各 rank 等长分片；图像批次保留完整序列 | 同上 `:81` |
| 仅训练模式；仅允许右 padding、不允许 mask 空洞 | 同上 `:109,118` |
| indexer 必须支持 `query_start`（CP 起点） | `indexer.py:250` |
| `ulysses=1`、`kcp=1`、`tp=1`、`kda_p2p=1` | `fsdp_turbo_config.py:1085-1101` |
| `memory.chunk_batch=false` | `fsdp_turbo_config.py:1282` |
| `ops.engram_gate=eager`、`mhc_post!=tilekernels`、`inplace_rope/einsum/partial_rope=eager` | `fsdp_turbo_config.py:1284-1300` |
| `data.batch_size == 1` | `fsdp_turbo_config.py:1246` |

关于 indexer：`lightning_indexer_v2` / `sparse_lightning_indexer` 的 **ascendc 融合实现
拒绝 `query_start`**（`_validate_fused_inputs`），只有**量化 QLI/QSLI 对**或
**eager 实现**支持 CP。本分支配置使用 dense + eager：

```yaml
ops:
  lightning_indexer_v2: eager
  sparse_lightning_indexer: eager
```

选择 eager 而非量化对的理由：一是当前容器内 `cann_ops_transformer` 的
`quant_lightning_indexer_metadata` 只接受 17 个参数，而 fsdp_turbo 在
`candidate_topk_blocks > 0` 时会多传 1 个（ABI 不匹配）；二是 eager 实现是
浮点参考语义（`select_compressed_keys` 的 `model_reference` 分支），
与 kv=1 的浮点选择语义一致，不引入量化误差。代价是 indexer 不走融合算子、每步更慢。

---

## 4. 验证结果

环境：16 卡单机，DeepSeek-V4.1-Flash 4 层 / 384 专家，`gbs 16`，`seq 32768`，
数据 `mm_or1_8k_pq`（7689 条，最长 9182 token）。

### 4.1 分片数学（CPU/gloo 单测）

```text
L=   10  split=[3,3,2,2]              masked_sum/token 计数守恒   OK
L= 9182  split=[2296,2296,2295,2295]                             OK
L= 9183  split=[2296,2296,2296,2295]                             OK
```

### 4.2 与 kv=1 的数值一致性

| step | kv=1 loss | kv=4 loss | Δ |
|---:|---:|---:|---:|
| 0 | 13.309218 | 13.308998 | -0.0002 |
| 1 | 13.532615 | 13.530994 | -0.0016 |
| 2 | 13.226600 | 13.226963 | +0.0004 |
| 3 | 13.440581 | 13.440118 | -0.0005 |
| 4 | 13.418205 | 13.418612 | +0.0004 |
| 5 | 13.170351 | 13.171895 | +0.0015 |
| 6 | 13.288554 | 13.288324 | -0.0002 |
| 7 | 13.249124 | 13.248634 | -0.0005 |

差异 `1e-4 ~ 1e-3`，与 bf16 在不同切分下归约顺序不同一致。

### 4.3 全量 480 步

```text
步数 480/480，错误 0，峰值 HBM 57,507 MB（kv=1 时 65,533 MB 直接 OOM）
step_time 均值 8.32s（中位 8.08s，max 19.37s），总耗时 1.10 小时
吞吐 1,265 tok/s（79 tok/s/卡），每步约 9.66k token
loss 13.227 → 8.941
```

### 4.4 单步分段（15 步窗口，插桩开销 <0.5%）

| 环节 | 均值 | 占比 |
|---|---:|---:|
| backward | 6.221s | 74.5% |
| forward | 1.926s | 23.1% |
| optimizer | 0.169s | 2.0% |
| clip | 0.038s | 0.5% |

---

## 5. 已知限制

1. 仅 SFT；RL 路径未做 CP 感知，启动即拒绝。
2. 仅 `data.sfa_layout=BSND`；TND 需要 `ops.sparse_flash_mla=ascendc`。
3. `chunk_loss` 与 kv CP 互斥（`sft_targets` 快路径未做 CP 适配）。
4. `ulysses` 与 `kv_allgather` 不能叠加。
5. 视觉塔与 Engram 哈希在 CP 组内重复计算（模型先融合再切分），
   正确性无影响，但这两部分算力被放大 `cp_size` 倍。
6. 稳态显存不变（权重/梯度/优化器状态由 FSDP+EP 切分），CP 只压缩随序列长度
   增长的部分，因此若稳态已接近 57GB，CP 后峰值仍在 60GB 附近。

---

## 6. 运行方式

```bash
# 16 卡单机
bash scripts/training/sft/run-deepseek-v4.1-flash-4l-sft-fsdp-turbo-16npu.sh
```

关键参数（详见脚本与 `configs/turbo_config/deepseek_v41_flash_4l_kvcp.yaml`）：

```text
--turbo-config configs/turbo_config/deepseek_v41_flash_4l_kvcp.yaml
--hf-checkpoint <V4.1 权重目录>
--global-batch-size 16 --max-tokens-per-gpu 32768 --rollout-max-context-len 32768
```
