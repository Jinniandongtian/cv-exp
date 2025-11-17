#!/bin/bash
# 启动后台日志转换服务，实时将JSON日志转换为文本格式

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
PID_FILE="experiments/results/$EXP_NAME/log_converter.pid"

if [ -z "$JSON_LOG" ]; then
    echo "错误: 未找到JSON日志文件"
    exit 1
fi

# 检查是否已经在运行
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "日志转换器已在运行 (PID: $OLD_PID)"
        exit 0
    else
        rm -f "$PID_FILE"
    fi
fi

echo "启动日志转换器..."
echo "JSON日志: $JSON_LOG"
echo "文本日志: $TEXT_LOG"

# 先转换已有内容
python3 convert_json_log_to_text.py "$JSON_LOG" "$TEXT_LOG" > /dev/null 2>&1

# 获取当前行数（用于增量转换）
CURRENT_LINES=$(wc -l < "$TEXT_LOG" 2>/dev/null || echo "0")

# 启动后台转换进程
(
    cd /root/autodl-tmp/SegNeXt
    while true; do
        # 检查JSON日志是否有新内容
        if [ ! -f "$JSON_LOG" ]; then
            sleep 5
            continue
        fi
        
        JSON_LINES=$(wc -l < "$JSON_LOG" 2>/dev/null || echo "0")
        if [ "$JSON_LINES" -gt "$CURRENT_LINES" ]; then
            # 只转换新行
            tail -n +$((CURRENT_LINES + 1)) "$JSON_LOG" | \
            python3 -c "
import json
import sys
from datetime import datetime

max_iters = 160000
last_time = None

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        data = json.loads(line)
        if 'iter' in data:
            iter_num = data['iter']
            lr = data.get('lr', 0)
            loss = data.get('loss', data.get('decode.loss_ce', 0))
            acc = data.get('decode.acc_seg', 0)
            time_val = data.get('time', 0)
            data_time = data.get('data_time', 0)
            memory = data.get('memory', 0)
            
            eta_str = 'N/A'
            if 'eta' in data:
                eta_str = data['eta']
            elif last_time and time_val > 0:
                remaining_iters = max_iters - iter_num
                eta_seconds = remaining_iters * time_val
                hours = int(eta_seconds // 3600)
                minutes = int((eta_seconds % 3600) // 60)
                seconds = int(eta_seconds % 60)
                eta_str = f'{hours:02d}:{minutes:02d}:{seconds:02d}'
            
            last_time = time_val
            
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
            log_line = (
                f'{timestamp} - mmseg - INFO - '
                f'Iter [{iter_num}/{max_iters}]      '
                f'lr: {lr:.6e}, '
                f'eta: {eta_str}, '
                f'time: {time_val:.3f}, '
                f'data_time: {data_time:.3f}, '
                f'memory: {memory}, '
                f'decode.loss_ce: {loss:.4f}, '
                f'decode.acc_seg: {acc:.4f}, '
                f'loss: {loss:.4f}'
            )
            print(log_line, flush=True)
            with open('$TEXT_LOG', 'a') as f:
                f.write(log_line + '\n')
                f.flush()
    except Exception as e:
        pass
" 2>/dev/null
            CURRENT_LINES=$JSON_LINES
        fi
        sleep 2  # 每2秒检查一次
    done
) &

CONVERTER_PID=$!
echo $CONVERTER_PID > "$PID_FILE"

echo "✅ 日志转换器已启动 (PID: $CONVERTER_PID)"
echo "停止转换器: kill $CONVERTER_PID 或删除 $PID_FILE"

