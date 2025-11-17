#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将JSON格式的日志转换为文本格式
"""
import json
import sys
from pathlib import Path

def convert_json_log_to_text(json_log_file, output_file=None):
    """将JSON格式日志转换为文本格式"""
    json_log = Path(json_log_file)
    
    if not json_log.exists():
        print(f"错误: 日志文件不存在: {json_log}")
        return False
    
    if output_file is None:
        output_file = json_log.parent / 'training.log'
    else:
        output_file = Path(output_file)
    
    print(f"转换日志: {json_log} -> {output_file}")
    
    # 计算总迭代次数（从配置或默认值）
    max_iters = 160000
    
    with open(json_log, 'r', encoding='utf-8', errors='ignore') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        line_count = 0
        last_time = None
        
        for line_num, line in enumerate(f_in, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                
                # 格式化输出
                if 'iter' in data:
                    iter_num = data['iter']
                    lr = data.get('lr', 0)
                    loss = data.get('loss', data.get('decode.loss_ce', 0))
                    acc = data.get('decode.acc_seg', 0)
                    time_val = data.get('time', 0)
                    data_time = data.get('data_time', 0)
                    memory = data.get('memory', 0)
                    
                    # 计算eta（剩余时间估算）
                    eta_str = "N/A"
                    if 'eta' in data:
                        eta_str = data['eta']
                    elif last_time and time_val > 0:
                        # 估算剩余时间
                        remaining_iters = max_iters - iter_num
                        eta_seconds = remaining_iters * time_val
                        hours = int(eta_seconds // 3600)
                        minutes = int((eta_seconds % 3600) // 60)
                        seconds = int(eta_seconds % 60)
                        eta_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                    
                    last_time = time_val
                    
                    # 格式化输出为: 2025-11-06 19:53:57,560 - mmseg - INFO - Iter [900/160000]      lr: 1.788e-05, eta: 12:15:25, time: 0.276, data_time: 0.006, memory: 13995, decode.loss_ce: 2.6216, decode.acc_seg: 28.0761, loss: 2.6216
                    from datetime import datetime
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
                    
                    log_line = (
                        f"{timestamp} - mmseg - INFO - "
                        f"Iter [{iter_num}/{max_iters}]      "
                        f"lr: {lr:.6e}, "
                        f"eta: {eta_str}, "
                        f"time: {time_val:.3f}, "
                        f"data_time: {data_time:.3f}, "
                        f"memory: {memory}, "
                        f"decode.loss_ce: {loss:.4f}, "
                        f"decode.acc_seg: {acc:.4f}, "
                        f"loss: {loss:.4f}\n"
                    )
                    
                    f_out.write(log_line)
                    line_count += 1
                    
                    if line_count % 1000 == 0:
                        print(f"  已转换 {line_count} 行...")
                else:
                    # 非训练迭代日志，格式化输出
                    from datetime import datetime
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
                    f_out.write(f"{timestamp} - mmseg - INFO - {json.dumps(data, ensure_ascii=False)}\n")
                    
            except json.JSONDecodeError as e:
                # 如果不是JSON格式，直接写入
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
                f_out.write(f"{timestamp} - mmseg - INFO - {line}\n")
    
    print(f"✅ 转换完成: {line_count} 行")
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python convert_json_log_to_text.py <json_log_file> [output_file]")
        print("\n示例:")
        print("  python convert_json_log_to_text.py experiments/results/hyperparam_ade20k_lr0.00012_exp1/20251106_193906.log.json")
        sys.exit(1)
    
    json_log_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    convert_json_log_to_text(json_log_file, output_file)

