#!/bin/bash
# 启动训练并将日志输出到training.log

EXP_NAME=$1
CONFIG_FILE=$2
GPU_ID=${3:-0}

if [ -z "$EXP_NAME" ] || [ -z "$CONFIG_FILE" ]; then
    echo "用法: $0 <实验名称> <配置文件> [GPU_ID]"
    echo ""
    echo "示例:"
    echo "  $0 hyperparam_ade20k_lr0.00012_exp1 experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py 0"
    exit 1
fi

cd /root/autodl-tmp/SegNeXt
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

WORK_DIR="experiments/results/$EXP_NAME"
mkdir -p "$WORK_DIR"

# 创建training.log文件（如果不存在）
TRAINING_LOG="$WORK_DIR/training.log"
touch "$TRAINING_LOG"

echo "============================================================"
echo "启动训练: $EXP_NAME"
echo "配置文件: $CONFIG_FILE"
echo "工作目录: $WORK_DIR"
echo "GPU: $GPU_ID"
echo "日志文件: $TRAINING_LOG"
echo "============================================================"
echo ""

# 启动训练，将输出重定向到training.log
CUDA_VISIBLE_DEVICES=$GPU_ID python tools/train.py \
    $CONFIG_FILE \
    --work-dir "$WORK_DIR" \
    2>&1 | tee -a "$TRAINING_LOG" &

TRAIN_PID=$!

echo "训练进程 PID: $TRAIN_PID"
echo ""
echo "实时查看日志:"
echo "  tail -f $TRAINING_LOG"
echo ""
echo "查看最后50行:"
echo "  tail -n 50 $TRAINING_LOG"
echo ""
echo "查看进程状态:"
echo "  ps aux | grep $TRAIN_PID"

