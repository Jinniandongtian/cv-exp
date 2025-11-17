#!/bin/bash
# 启动第二个COCO2017超参数实验（在后台运行）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# GPU设置（使用GPU 0）
export CUDA_VISIBLE_DEVICES=0

# 实验配置
EXP_CONFIG="experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py"
EXP_WORK_DIR="experiments/results/hyperparam_coco2017_lr0.00003_exp2"

echo "============================================================"
echo "启动实验: hyperparam_coco2017_lr0.00003_exp2 (GPU 0)"
echo "配置文件: $EXP_CONFIG"
echo "============================================================"

# 创建工作目录
mkdir -p "$EXP_WORK_DIR"

# 检查checkpoint（查找最新的checkpoint）
LATEST_CKPT=$(find "$EXP_WORK_DIR" -name "iter_*.pth" -type f 2>/dev/null | sort -V | tail -1)
if [ -n "$LATEST_CKPT" ] && [ -f "$LATEST_CKPT" ]; then
    echo "找到checkpoint: $LATEST_CKPT"
    echo "从checkpoint恢复训练..."
    RESUME_ARG="--resume-from $LATEST_CKPT"
else
    echo "未找到checkpoint，从头开始训练..."
    RESUME_ARG=""
fi

# 启动训练（后台运行）
nohup python tools/train.py "$EXP_CONFIG" \
    --work-dir "$EXP_WORK_DIR" \
    $RESUME_ARG \
    > "$EXP_WORK_DIR/train_stdout.log" 2>&1 &

TRAIN_PID=$!

echo "训练进程 PID: $TRAIN_PID"
echo "日志文件: $EXP_WORK_DIR/train_stdout.log"
echo ""
echo "查看实时日志:"
echo "  tail -f $EXP_WORK_DIR/train_stdout.log"
echo "  或使用: python view_training_log.py hyperparam_coco2017_lr0.00003_exp2 -f"
echo ""
echo "检查训练状态:"
echo "  ps aux | grep $TRAIN_PID"
echo "  nvidia-smi"
echo "============================================================"


