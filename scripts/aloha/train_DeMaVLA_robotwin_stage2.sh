#!/bin/bash
export NCCL_BLOCKING_WAIT=1
export NCCL_IB_GID_INDEX=3
export NCCL_TIMEOUT_MINUTES=10
export NCCL_SOCKET_IFNAME=eth0,en0
export NCCL_NSOCKS_PERTHREAD=1
export NCCL_P2P_LEVEL=NVL
export WORLD_SIZE=64
export MASTER_ADDR=$(cat /etc/volcano/worker.host | head -n 1 | awk '{print $1}')
cat /etc/volcano/worker.host | sed 's/$/& slots=8/g' > /etc/aiosjob.hostfile

# export NCCL_IB_HCA=mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5
# export NCCL_SOCKET_IFNAME=bond0
# export NCCL_IB_DISABLE=0
# export NCCL_IB_GID_INDEX=3
# export NCCL_P2P_LEVEL=NVL
# export NCCL_BLOCKING_WAIT=1
# # export NCCL_DEBUG=INFO
# export WORLD_SIZE=64
# # export NCCL_DEBUG=INFO
# # export NCCL_NVLS_ENABLE=0
# export MASTER_ADDR=$(cat /etc/volcano/worker.host | head -n 1 | awk '{print $1}')
# cat /etc/volcano/worker.host | sed 's/$/& slots=8/g' > /etc/aiosjob.hostfile

export PYTHONPATH=$(pwd)${PYTHONPATH:+:$PYTHONPATH}

## 预训练权重地址
mnop=${QWEN3_VL_PATH:-/data/public/models/base/Qwen/Qwen3-VL-2B-Instruct}

ANNO_DIR="None"
TASKNAME=robotwin

OUTPUT=/data/share/1919650160032350208/wangtj/robotwin_ckpt_2/${TASKNAME}_qwen3_eef_color_8w_funtune_4

if [ -d "$OUTPUT" ]; then
   echo 'output exists'
else
   echo '!!output not exists!!'
   mkdir -p $OUTPUT
fi

mkdir -p $OUTPUT/src
# cp -a ./ $OUTPUT/src/


# echo "Calculating norm stats..."
# python3 data_utils/get_norm_stats_by_task.py --task_name $TASKNAME --ckpt_dir $OUTPUT


#deepspeed --master_port 29604 --num_gpus=8 --num_nodes=8 --hostfile /etc/aiosjob.hostfile --no_ssh --node_rank ${VC_TASK_INDEX} --master_addr ${MASTER_ADDR} ./training_DeMaVLA/train_DeMaVLA.py \
deepspeed --master_port 29604 --num_gpus=2 --num_nodes=1  ./training_DeMaVLA/train_DeMaVLA.py \
  --deepspeed scripts/zero2.json \
  --use_reasoning_as_instructions False \
  --flash_attn False \
  --chunk_size 50 \
  --vla_model_name 'DeMaVLA' \
  --task_name $TASKNAME \
  --relative_control False \
  --annotation_dir $ANNO_DIR \
  --pretrain_vlm_backbone_path $mnop \
  --bf16 True \
  --output_dir $OUTPUT \
  --max_steps 800000 \
  --resize_image_size "(224,224)" \
  --per_device_train_batch_size 12 \
  --gradient_accumulation_steps 1 \
  --save_strategy "steps" \
  --save_steps 10000 \
  --save_total_limit 20 \
  --learning_rate 1e-6 \
  --weight_decay 0. \
  --warmup_ratio 0.001 \
  --lr_scheduler_type "cosine" \
  --logging_steps 10 \
  --tf32 True \
  --model_max_length 2048 \
  --gradient_checkpointing False \
  --dataloader_num_workers 4 \
  --data_cfg_path "yaml/cfg_stage2_robotwin.yaml" \
  --pretrain_vla_path "/data/share/1919650160032350208/foundation_model/checkpoint-350000" \
  --report_to tensorboard \
  --logging_dir $OUTPUT/log | tee $OUTPUT/log.log
