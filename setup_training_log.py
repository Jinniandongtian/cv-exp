#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
设置训练日志文件，创建training.log符号链接
"""
import os
import glob
from pathlib import Path

def setup_training_log(exp_name):
    """为实验设置training.log符号链接"""
    result_dir = Path(f'experiments/results/{exp_name}')
    
    if not result_dir.exists():
        print(f"❌ 实验目录不存在: {result_dir}")
        return False
    
    # 查找最新的日志文件
    log_files = list(result_dir.glob('*.log'))
    json_logs = list(result_dir.glob('*.log.json'))
    
    if not log_files and not json_logs:
        print(f"⚠️  未找到日志文件: {result_dir}")
        return False
    
    # 优先使用.log文件，如果没有则使用最新的
    if log_files:
        latest_log = max(log_files, key=os.path.getmtime)
    else:
        latest_log = max(json_logs, key=os.path.getmtime)
    
    training_log = result_dir / 'training.log'
    
    # 如果training.log已存在，检查是否是符号链接
    if training_log.exists():
        if training_log.is_symlink():
            print(f"✅ training.log 已存在（符号链接）: {training_log} -> {training_log.readlink()}")
            return True
        else:
            print(f"⚠️  training.log 已存在但不是符号链接，跳过")
            return False
    
    # 创建符号链接
    try:
        training_log.symlink_to(latest_log.name)
        print(f"✅ 已创建符号链接: {training_log} -> {latest_log.name}")
        return True
    except Exception as e:
        print(f"❌ 创建符号链接失败: {e}")
        # 如果符号链接失败，尝试复制文件
        try:
            import shutil
            shutil.copy2(latest_log, training_log)
            print(f"✅ 已复制日志文件: {latest_log} -> {training_log}")
            return True
        except Exception as e2:
            print(f"❌ 复制日志文件也失败: {e2}")
            return False

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python setup_training_log.py <实验名称>")
        print("\n示例:")
        print("  python setup_training_log.py hyperparam_ade20k_lr0.00012_exp1")
        sys.exit(1)
    
    exp_name = sys.argv[1]
    setup_training_log(exp_name)

