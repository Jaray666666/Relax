#!/bin/bash
# DeepSeek-V4.1-Flash 4L SFT on the private Relax tree (fsdp_turbo backend).
# KV-AllGather CP = 4; same data/profile as the validated 1214 run.
# Only the data path and sequence length differ from run_v41_1node_1214_23.sh.
set -o pipefail

ROOT=/mnt/sfs_turbo/wjc/dsv41_sft_2node
LOG=$ROOT/logs_v41_wjc_kvcp
mkdir -p "$LOG"

source /usr/local/Ascend/cann-9.2.1/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
if command -v hyper_multicore_set_env.bash >/dev/null 2>&1; then
    source "$(command -v hyper_multicore_set_env.bash)"
fi
if [ -f /opt/fused-ops/env.sh ]; then
    source /opt/fused-ops/env.sh
fi

set -euo pipefail

export MEGATRON=/root/Megatron-LM
export MEGATRON_BRIDGE_SRC=/root/Megatron-Bridge/src
export MINDSPEED=/root/MindSpeed
export TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions_v41_cann921
export PYTHONPATH=/usr/local/Ascend/cann-9.2.1/python/site-packages:/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe:$ROOT/wjc_relax:/mnt/sfs_turbo/wjc/FSDPTurbo-main:$MEGATRON_BRIDGE_SRC:$MINDSPEED:$MEGATRON:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_SOCKET_IFNAME=enp23s0f3
export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export RAY_memory_usage_threshold=0.97
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address 172.16.0.23 \
    --resources='{"NPU": 16}' \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265
sleep 5
ray status

python3 -m relax.entrypoints.train \
  --train-backend fsdp_turbo \
  --turbo-config "$ROOT/wjc_relax/configs/turbo_config/deepseek_v41_flash_4l_kvcp.yaml" \
  --hf-checkpoint "$ROOT/model_v41_bf16_1214_overlay" \
  --save /data/v41_wjc_kvcp \
  --save-interval 100000 \
  --max-actor-ckpt-to-keep 1 \
  --no-save-optim \
  --num-epoch 1 \
  --no-load-optim \
  --max-tokens-per-gpu 32768 \
  --loss-type sft \
  --prompt-data "$ROOT/data/mm_or1_8k_pq" \
  --input-key prompt \
  --label-key solution \
  --apply-chat-template \
  --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}' \
  --multimodal-keys '{"image":"images"}' \
  --image-max-token-num 1024 \
  --global-batch-size 16 \
  --sft-invalid-multimodal-strategy skip \
  --rollout-max-context-len 32768 \
  --calculate-per-token-loss \
  --seq-length 32768 \
  --use-dynamic-batch-size \
  --sft-oversize-strategy skip \
  --balance-data \
  --per-rank-fetch \
  --sft-prefetch-num-workers 16 \
  --data-pad-size-multiplier 128 \
  --sft-train-data-prefetch \
  --sft-prefetch-buffer-size 2048 \
  --sft-tq-timeout-minutes 90 \
  --seed 1234 \
  --freeze-params-name-list \
    '(^|\.)vision\.' \
    '(^|\.)aligner\.' \
    '(^|\.)image_start$' \
    '(^|\.)image_end$' \
    '(^|\.)image_newline$' \
  --colocate \
  --resource '{"sft": [1, 0], "actor": [1, 16]}' \
  --nnodes 1 \
  --num-gpus-per-node 16 \
  --sft-max-in-flight-steps 4 \
  --num-data-storage-units 1 \
  2>&1 | tee "$LOG/run.log"
