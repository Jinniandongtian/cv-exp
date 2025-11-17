#!/bin/bash
# 实时查看训练日志（自动处理JSON格式）

EXP_NAME=$1

if [ -z "$EXP_NAME" ]; then
    echo "用法: $0 <实验名称>"
    echo ""
    echo "可用的实验:"
    echo "  - hyperparam_ade20k_lr0.00012_exp1"
    echo "  - hyperparam_ade20k_lr0.00003_exp2"
    echo "  - hyperparam_coco2017_lr0.00012_exp1"
    echo "  - hyperparam_coco2017_lr0.00003_exp2"
    echo ""
    echo "示例:"
    echo "  $0 hyperparam_ade20k_lr0.00012_exp1"
    exit 1
fi

LOG_FILE="experiments/results/$EXP_NAME/training.log"

if [ ! -f "$LOG_FILE" ]; then
    echo "错误: 日志文件不存在: $LOG_FILE"
    echo "尝试设置日志文件..."
    python setup_training_log.py "$EXP_NAME"
    
    if [ ! -f "$LOG_FILE" ]; then
        echo "错误: 无法找到或创建日志文件"
        exit 1
    fi
fi

echo "============================================================"
echo "实时查看训练日志: $EXP_NAME"
echo "日志文件: $LOG_FILE"
echo "按 Ctrl+C 退出"
echo "============================================================"
echo ""

# 检查是否是JSON格式
if file "$LOG_FILE" | grep -q "JSON"; then
    # JSON格式，实时转换并显示
    echo "检测到JSON格式日志，正在实时转换..."
    echo ""
    tail -f "$LOG_FILE" | while read line; do
        # 尝试解析JSON并格式化输出
        echo "$line" | python3 -c "
import sys
import json
try:
    data = json.load(sys.stdin)
    if 'iter' in data:
        iter_num = data['iter']
        acc = data.get('decode.acc_seg', data.get('decode.acc_seg', 0))
        loss = data.get('loss', data.get('decode.loss_ce', 0))
        lr = data.get('lr', 0)
        print(f'Iter [{iter_num:6d}]  lr: {lr:.6f}  loss: {loss:.4f}  acc_seg: {acc:.2f}%')
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))
except:
    print(sys.stdin.read().strip())
" 2>/dev/null || echo "$line"
    done
else
    # 普通文本格式，直接显示
    tail -f "$LOG_FILE"
fi

