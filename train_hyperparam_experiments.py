#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超参数调整实验训练脚本
"""
import os
import sys
import subprocess
import time
from pathlib import Path

# 实验配置
experiments = [
    {
        'name': 'hyperparam_ade20k_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00012 (实验1)'
    },
    {
        'name': 'hyperparam_ade20k_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00003 (实验2)'
    },
    {
        'name': 'hyperparam_coco2017_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00012 (实验1)'
    },
    {
        'name': 'hyperparam_coco2017_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00003 (实验2)'
    }
]

def check_experiment_completed(exp_name):
    """检查实验是否已完成"""
    checkpoint_path = f'experiments/results/{exp_name}/iter_160000.pth'
    return os.path.exists(checkpoint_path)

def train_experiment(exp):
    """训练单个实验"""
    exp_name = exp['name']
    config_file = exp['config']
    
    print(f"\n{'='*80}")
    print(f"开始训练: {exp['description']}")
    print(f"配置文件: {config_file}")
    print(f"{'='*80}\n")
    
    # 检查是否已完成
    if check_experiment_completed(exp_name):
        print(f"⚠️  实验 {exp_name} 已完成，跳过训练")
        return True
    
    # 检查配置文件是否存在
    if not os.path.exists(config_file):
        print(f"❌ 配置文件不存在: {config_file}")
        return False
    
    # 构建训练命令
    cmd = [
        sys.executable, 'tools/train.py',
        config_file,
        '--work-dir', f'experiments/results/{exp_name}'
    ]
    
    print(f"执行命令: {' '.join(cmd)}\n")
    
    try:
        # 运行训练
        result = subprocess.run(cmd, check=False)
        
        if result.returncode == 0:
            print(f"\n✅ 实验 {exp_name} 训练完成")
            return True
        else:
            print(f"\n❌ 实验 {exp_name} 训练失败，返回码: {result.returncode}")
            return False
    except Exception as e:
        print(f"\n❌ 训练过程中出错: {e}")
        return False

def main():
    """主函数"""
    print("="*80)
    print("超参数调整实验训练")
    print("="*80)
    print(f"总共 {len(experiments)} 个实验需要训练\n")
    
    # 显示实验列表
    for i, exp in enumerate(experiments, 1):
        status = "✅ 已完成" if check_experiment_completed(exp['name']) else "⏳ 待训练"
        print(f"{i}. {exp['description']} - {status}")
    
    print("\n开始训练...\n")
    
    # 逐个训练实验
    completed = []
    failed = []
    
    for exp in experiments:
        exp_name = exp['name']
        
        if check_experiment_completed(exp_name):
            print(f"\n跳过已完成的实验: {exp_name}")
            completed.append(exp_name)
            continue
        
        success = train_experiment(exp)
        
        if success and check_experiment_completed(exp_name):
            completed.append(exp_name)
        else:
            failed.append(exp_name)
        
        # 实验之间稍作停顿
        if exp != experiments[-1]:
            print("\n等待5秒后继续下一个实验...\n")
            time.sleep(5)
    
    # 总结
    print("\n" + "="*80)
    print("训练总结")
    print("="*80)
    print(f"✅ 成功完成: {len(completed)}/{len(experiments)}")
    if completed:
        print("完成的实验:")
        for name in completed:
            print(f"  - {name}")
    
    if failed:
        print(f"\n❌ 失败的实验: {len(failed)}/{len(experiments)}")
        for name in failed:
            print(f"  - {name}")
    
    # 如果所有实验都完成，提示保存结果
    if len(completed) == len(experiments):
        print("\n" + "="*80)
        print("所有实验训练完成！")
        print("="*80)
        print("请运行以下命令保存实验结果和生成图表:")
        print("  python save_hyperparam_results.py")
        print("="*80)

if __name__ == '__main__':
    main()

