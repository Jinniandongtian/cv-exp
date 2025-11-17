#!/bin/bash
# 查看训练日志的便捷脚本

EXP_NAME=$1
LINES=${2:-20}

if [ -z "$EXP_NAME" ]; then
    echo "用法: $0 <实验名称> [行数]"
    echo ""
    echo "可用的实验:"
    echo "  - hyperparam_ade20k_lr0.00012_exp1"
    echo "  - hyperparam_ade20k_lr0.00003_exp2"
    echo "  - hyperparam_coco2017_lr0.00012_exp1"
    echo "  - hyperparam_coco2017_lr0.00003_exp2"
    echo ""
    echo "示例:"
    echo "  $0 hyperparam_ade20k_lr0.00012_exp1 50"
    echo "  $0 hyperparam_ade20k_lr0.00012_exp1  # 默认显示最后20行"
    exit 1
fi

LOG_FILE="experiments/results/$EXP_NAME/training.log"

if [ ! -f "$LOG_FILE" ]; then
    # 尝试查找其他日志文件
    LOG_FILE=$(find experiments/results/$EXP_NAME -name "*.log" -type f | head -1)
    if [ -z "$LOG_FILE" ]; then
        echo "错误: 未找到实验 $EXP_NAME 的日志文件"
        exit 1
    fi
fi

echo "============================================================"
echo "实验: $EXP_NAME"
echo "日志文件: $LOG_FILE"
echo "显示最后 $LINES 行"
echo "============================================================"
echo ""

tail -n $LINES "$LOG_FILE"

echo ""
echo "============================================================"
echo "实时查看日志: tail -f $LOG_FILE"
echo "============================================================"

