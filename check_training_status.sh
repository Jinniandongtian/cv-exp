#!/bin/bash
# 检查训练状态

EXP_NAME=${1:-"hyperparam_coco2017_lr0.00003_exp2"}

echo "============================================================"
echo "检查训练状态: $EXP_NAME"
echo "============================================================"
echo ""

# 检查进程
echo "1. 检查训练进程:"
ps aux | grep -E "train.*${EXP_NAME}" | grep -v grep || echo "  未找到训练进程"
echo ""

# 检查GPU使用
echo "2. GPU使用情况:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
echo ""

# 检查最新日志
LOG_FILE="experiments/results/${EXP_NAME}/train_stdout.log"
if [ -f "$LOG_FILE" ]; then
    echo "3. 最新训练日志（最后5行）:"
    tail -5 "$LOG_FILE"
    echo ""
    echo "4. 日志文件大小:"
    ls -lh "$LOG_FILE"
    echo ""
else
    echo "3. 日志文件不存在: $LOG_FILE"
    echo ""
fi

# 检查checkpoint
echo "5. 最新checkpoint:"
LATEST_CKPT=$(find "experiments/results/${EXP_NAME}" -name "iter_*.pth" -type f 2>/dev/null | sort -V | tail -1)
if [ -n "$LATEST_CKPT" ]; then
    echo "   $LATEST_CKPT"
    ls -lh "$LATEST_CKPT"
else
    echo "   未找到checkpoint"
fi
echo ""

echo "============================================================"


