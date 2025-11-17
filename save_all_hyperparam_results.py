#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练完成后自动保存超参数调整实验结果和生成图表
"""
import os
import sys
import subprocess
from pathlib import Path

def main():
    """主函数"""
    print("="*80)
    print("保存超参数调整实验结果和生成图表")
    print("="*80)
    
    # 1. 保存实验结果
    print("\n1. 保存实验结果...")
    print("-" * 80)
    result = subprocess.run(
        [sys.executable, 'save_hyperparam_results.py'],
        cwd='/root/autodl-tmp/SegNeXt'
    )
    
    if result.returncode == 0:
        print("\n✅ 实验结果保存完成")
    else:
        print("\n⚠️  保存实验结果时出错")
        return
    
    # 2. 生成训练图表（如果脚本存在）
    plot_script = Path('/root/autodl-tmp/SegNeXt/generate_hyperparam_plots.py')
    if plot_script.exists():
        print("\n" + "="*80)
        print("2. 生成训练图表...")
        print("-" * 80)
        result = subprocess.run(
            [sys.executable, 'generate_hyperparam_plots.py'],
            cwd='/root/autodl-tmp/SegNeXt'
        )
        
        if result.returncode == 0:
            print("\n✅ 训练图表生成完成")
        else:
            print("\n⚠️  生成训练图表时出错")
    else:
        print("\n⚠️  图表生成脚本不存在，跳过图表生成步骤")
    
    print("\n" + "="*80)
    print("所有任务完成！")
    print("="*80)
    print("\n结果保存在 results/ 文件夹中:")
    print("  - results/hyperparam_ade20k_lr0.00012_exp1/")
    print("  - results/hyperparam_ade20k_lr0.00003_exp2/")
    print("\n每个实验文件夹包含:")
    print("  - checkpoints/ : 模型checkpoint")
    print("  - logs/ : 训练日志")
    print("  - configs/ : 配置文件")
    print("  - evaluation/ : 评估结果和图表")
    print("="*80)

if __name__ == '__main__':
    main()

