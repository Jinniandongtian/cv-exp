#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
查看训练日志（支持JSON和文本格式）
"""
import sys
import json
import os
from pathlib import Path

def view_log(exp_name, lines=None, follow=False):
    """查看训练日志"""
    log_file = Path(f'experiments/results/{exp_name}/training.log')
    
    # 如果training.log不存在，尝试设置
    if not log_file.exists():
        print(f"⚠️  training.log不存在，尝试设置...")
        os.system(f'python setup_training_log.py {exp_name}')
        log_file = Path(f'experiments/results/{exp_name}/training.log')
        
        if not log_file.exists():
            # 查找其他日志文件
            result_dir = Path(f'experiments/results/{exp_name}')
            log_files = list(result_dir.glob('*.log')) + list(result_dir.glob('*.log.json'))
            if log_files:
                log_file = max(log_files, key=os.path.getmtime)
                print(f"使用日志文件: {log_file}")
            else:
                print(f"❌ 未找到日志文件")
                return False
    
    if not log_file.exists():
        print(f"❌ 日志文件不存在: {log_file}")
        return False
    
    # 检查是否是JSON格式
    is_json = log_file.suffix == '.json' or log_file.name.endswith('.log.json')
    
    if follow:
        # 实时跟踪
        print(f"实时查看日志: {log_file}")
        print("按 Ctrl+C 退出\n")
        
        import subprocess
        try:
            if is_json:
                # JSON格式，实时转换
                process = subprocess.Popen(
                    ['tail', '-f', str(log_file)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=1
                )
                for line in iter(process.stdout.readline, b''):
                    line_str = line.decode('utf-8').strip()
                    if line_str:
                        try:
                            data = json.loads(line_str)
                            if 'iter' in data:
                                iter_num = data['iter']
                                acc = data.get('decode.acc_seg', data.get('acc_seg', 0))
                                loss = data.get('loss', data.get('decode.loss_ce', 0))
                                lr = data.get('lr', 0)
                                print(f'Iter [{iter_num:6d}]  lr: {lr:.6f}  loss: {loss:.4f}  acc_seg: {acc:.2f}%')
                            else:
                                print(json.dumps(data, indent=2, ensure_ascii=False))
                        except:
                            print(line_str)
            else:
                # 普通文本格式
                process = subprocess.Popen(
                    ['tail', '-f', str(log_file)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )
                for line in iter(process.stdout.readline, b''):
                    print(line.decode('utf-8'), end='')
        except KeyboardInterrupt:
            print("\n\n已停止查看日志")
            process.terminate()
    else:
        # 显示最后几行
        try:
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                all_lines = f.readlines()
                
            if lines:
                display_lines = all_lines[-lines:]
            else:
                display_lines = all_lines
            
            print(f"日志文件: {log_file}")
            print(f"{'='*80}\n")
            
            if is_json:
                # JSON格式，格式化输出
                for line in display_lines:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            if 'iter' in data:
                                iter_num = data['iter']
                                acc = data.get('decode.acc_seg', data.get('acc_seg', 0))
                                loss = data.get('loss', data.get('decode.loss_ce', 0))
                                lr = data.get('lr', 0)
                                print(f'Iter [{iter_num:6d}]  lr: {lr:.6f}  loss: {loss:.4f}  acc_seg: {acc:.2f}%')
                            else:
                                print(json.dumps(data, indent=2, ensure_ascii=False))
                        except:
                            print(line)
            else:
                # 普通文本格式
                print(''.join(display_lines))
        except Exception as e:
            print(f"读取日志出错: {e}")
            return False
    
    return True

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='查看训练日志')
    parser.add_argument('exp_name', help='实验名称')
    parser.add_argument('-n', '--lines', type=int, help='显示最后N行（默认20）')
    parser.add_argument('-f', '--follow', action='store_true', help='实时跟踪日志')
    
    args = parser.parse_args()
    
    view_log(args.exp_name, lines=args.lines or 20, follow=args.follow)

