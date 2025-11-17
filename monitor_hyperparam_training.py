#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
监控训练进度，训练完成后自动保存结果和生成图表
"""
import os
import time
import subprocess
import sys
from pathlib import Path

# 实验配置
experiments = [
    {
        'name': 'hyperparam_ade20k_lr0.00012_exp1',
        'checkpoint': 'experiments/results/hyperparam_ade20k_lr0.00012_exp1/iter_160000.pth',
        'description': 'ADE20K - 学习率0.00012 (实验1)'
    },
    {
        'name': 'hyperparam_ade20k_lr0.00003_exp2',
        'checkpoint': 'experiments/results/hyperparam_ade20k_lr0.00003_exp2/iter_160000.pth',
        'description': 'ADE20K - 学习率0.00003 (实验2)'
    }
]

def check_training_completed(exp):
    """检查训练是否完成"""
    checkpoint = exp['checkpoint']
    return os.path.exists(checkpoint)

def check_training_running(exp_name):
    """检查训练是否在运行"""
    try:
        result = subprocess.run(
            ['pgrep', '-f', f"train.py.*{exp_name}"],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except:
        return False

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='监控训练进度并自动保存结果')
    parser.add_argument('--check-interval', type=int, default=1800, help='检查间隔（秒），默认1800秒（30分钟）')
    parser.add_argument('--once', action='store_true', help='只检查一次，不持续监控')
    
    args = parser.parse_args()
    
    print("="*80)
    print("训练进度监控")
    print("="*80)
    print(f"检查间隔: {args.check_interval}秒")
    print("")
    
    while True:
        all_completed = True
        all_stopped = True
        
        for exp in experiments:
            exp_name = exp['name']
            is_completed = check_training_completed(exp)
            is_running = check_training_running(exp_name)
            
            if is_completed:
                status = "✅ 已完成"
            elif is_running:
                status = "🔄 运行中"
                all_stopped = False
            else:
                status = "⏸️  已停止"
            
            print(f"{exp['description']}: {status}")
            
            if not is_completed:
                all_completed = False
        
        print("")
        
        # 如果所有实验都完成，保存结果
        if all_completed:
            print("="*80)
            print("所有实验训练完成！开始保存结果...")
            print("="*80)
            
            # 保存实验结果和生成图表
            print("\n保存实验结果和生成图表...")
            result = subprocess.run(
                [sys.executable, 'save_all_hyperparam_results.py'],
                cwd='/root/autodl-tmp/SegNeXt'
            )
            
            if result.returncode == 0:
                print("✅ 实验结果保存和图表生成完成")
            else:
                print("⚠️  保存结果时出错")
            
            print("\n" + "="*80)
            print("所有任务完成！")
            print("="*80)
            break
        
        # 如果所有实验都停止但未完成，提示用户
        if all_stopped and not all_completed:
            print("⚠️  所有训练已停止，但未完成。请检查训练状态。")
            if args.once:
                break
        
        if args.once:
            break
        
        # 等待下次检查
        print(f"\n等待 {args.check_interval} 秒后再次检查...\n")
        time.sleep(args.check_interval)

if __name__ == '__main__':
    main()

