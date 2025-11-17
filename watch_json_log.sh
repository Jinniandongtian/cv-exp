#!/bin/bash
# 实时监控JSON日志并转换为文本格式输出到training.log

EXP_NAME=$1

if [ -z "$EXP_NAME" ]; then
    echo "用法: $0 <实验名称>"
    echo ""
    echo "示例:"
    echo "  $0 hyperparam_ade20k_lr0.00012_exp1"
    exit 1
fi

JSON_LOG=$(find experiments/results/$EXP_NAME -name "*.log.json" -type f | head -1)
TEXT_LOG="experiments/results/$EXP_NAME/training.log"

if [ -z "$JSON_LOG" ]; then
    echo "错误: 未找到JSON日志文件"
    exit 1
fi

echo "监控JSON日志: $JSON_LOG"
echo "输出到文本日志: $TEXT_LOG"
echo "按 Ctrl+C 退出"
echo ""

# 实时转换
tail -f "$JSON_LOG" | while read line; do
    if [ -n "$line" ]; then
        python3 -c "
import json
import sys
from datetime import datetime

try:
    data = json.loads('$line')
    if 'iter' in data:
        iter_num = data['iter']
        lr = data.get('lr', 0)
        loss = data.get('loss', data.get('decode.loss_ce', 0))
        acc = data.get('decode.acc_seg', 0)
        time_val = data.get('time', 0)
        data_time = data.get('data_time', 0)
        memory = data.get('memory', 0)
        eta_str = data.get('eta', 'N/A')
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
        
        log_line = (
            f'{timestamp} - mmseg - INFO - '
            f'Iter [{iter_num}/160000]      '
            f'lr: {lr:.6e}, '
            f'eta: {eta_str}, '
            f'time: {time_val:.3f}, '
            f'data_time: {data_time:.3f}, '
            f'memory: {memory}, '
            f'decode.loss_ce: {loss:.4f}, '
            f'decode.acc_seg: {acc:.4f}, '
            f'loss: {loss:.4f}'
        )
        print(log_line)
        # 同时追加到文件
        with open('$TEXT_LOG', 'a') as f:
            f.write(log_line + '\n')
    else:
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
        print(f'{timestamp} - mmseg - INFO - $line')
        with open('$TEXT_LOG', 'a') as f:
            f.write(f'{timestamp} - mmseg - INFO - $line\n')
except:
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
    print(f'{timestamp} - mmseg - INFO - $line')
    with open('$TEXT_LOG', 'a') as f:
        f.write(f'{timestamp} - mmseg - INFO - $line\n')
" 2>/dev/null || echo "$line"
    fi
done

