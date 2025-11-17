#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成超参数调整实验的训练图表
"""
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 实验配置
experiments = [
    {
        'name': 'hyperparam_ade20k_lr0.00012_exp1',
        'log': 'results/hyperparam_ade20k_lr0.00012_exp1/logs/train.log',
        'result_dir': 'results/hyperparam_ade20k_lr0.00012_exp1',
        'dataset': 'ADE20K',
        'config': 'results/hyperparam_ade20k_lr0.00012_exp1/configs/hyperparam_ade20k_lr0.00012_exp1.py'
    },
    {
        'name': 'hyperparam_ade20k_lr0.00003_exp2',
        'log': 'results/hyperparam_ade20k_lr0.00003_exp2/logs/train.log',
        'result_dir': 'results/hyperparam_ade20k_lr0.00003_exp2',
        'dataset': 'ADE20K',
        'config': 'results/hyperparam_ade20k_lr0.00003_exp2/configs/hyperparam_ade20k_lr0.00003_exp2.py'
    }
]

def parse_log_file(log_file):
    """解析日志文件，提取训练数据"""
    if not os.path.exists(log_file):
        return [], [], [], []
    
    iterations = []
    losses = []
    accuracies = []
    learning_rates = []
    
    # 匹配train_stdout.log格式: 2025-11-06 20:23:13,327 - mmseg - INFO - Iter [50/160000]	lr: 3.919e-06, eta: 14:47:46, time: 0.333, data_time: 0.007, memory: 13995, decode.loss_ce: 3.9671, decode.acc_seg: 2.3686, loss: 3.9671
    # 注意：Iter和数字之间可能有制表符或空格
    pattern = r'Iter\s+\[(\d+)/(\d+)\][\s\t]+lr:\s+([\d.e+-]+).*?eta:.*?time:\s+([\d.]+).*?data_time:\s+([\d.]+).*?memory:\s+(\d+).*?decode\.loss_ce:\s+([\d.]+).*?decode\.acc_seg:\s+([\d.]+).*?loss:\s+([\d.]+)'
    
    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                iter_num = int(match.group(1))
                max_iter = int(match.group(2))
                lr = float(match.group(3))
                time_val = float(match.group(4))
                data_time = float(match.group(5))
                memory = int(match.group(6))
                loss_ce = float(match.group(7))
                acc = float(match.group(8))
                loss = float(match.group(9))
                
                iterations.append(iter_num)
                losses.append(loss)
                accuracies.append(acc)
                learning_rates.append(lr)
    
    return iterations, losses, accuracies, learning_rates

def extract_config_params(config_file):
    """从配置文件中提取参数"""
    params = {
        'lr': 0.00006,
        'embed_dim': 512,
        'dropout': 0.1
    }
    
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                content = f.read()
                # 提取学习率
                lr_match = re.search(r"lr=([\d.e+-]+)", content)
                if lr_match:
                    params['lr'] = float(lr_match.group(1))
        except:
            pass
    
    return params

def generate_plots(exp):
    """为单个实验生成图表"""
    print(f"\n{'='*80}")
    print(f"生成图表: {exp['name']}")
    print(f"{'='*80}")
    
    print("📂 解析训练日志...")
    iterations, losses, accuracies, learning_rates = parse_log_file(exp['log'])
    
    if len(iterations) == 0:
        print("❌ 没有找到训练数据，跳过")
        return False
    
    print(f"✅ 总共提取了 {len(iterations)} 个数据点")
    
    # 转换为numpy数组
    iterations = np.array(iterations)
    losses = np.array(losses)
    accuracies = np.array(accuracies)
    learning_rates = np.array(learning_rates)
    
    # 对数据进行排序（确保按迭代顺序）
    sort_idx = np.argsort(iterations)
    iterations = iterations[sort_idx]
    losses = losses[sort_idx]
    accuracies = accuracies[sort_idx]
    learning_rates = learning_rates[sort_idx]
    
    max_iter = int(iterations.max())
    
    print(f"   迭代范围: {iterations.min()} - {iterations.max()}")
    print(f"   准确率范围: {accuracies.min():.2f} - {accuracies.max():.2f}")
    print(f"   损失范围: {losses.min():.4f} - {losses.max():.4f}")
    
    # 提取配置参数
    config_params = extract_config_params(exp['config'])
    
    # 创建图表
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f"Dataset: {exp['dataset']} | Experiment: {exp['name']} | "
                 f"LR: {config_params['lr']}", 
                 fontsize=14, fontweight='bold')
    
    # 1. 训练损失图
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(iterations, losses, 'b-', alpha=0.7, linewidth=1.5)
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss (LR={})'.format(config_params['lr']), fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max_iter)
    
    # 2. 训练准确率图
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(iterations, accuracies, 'g-', alpha=0.7, linewidth=1.5)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training Accuracy (LR={})'.format(config_params['lr']), fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, max_iter)
    
    # 3. 学习率图
    ax3 = plt.subplot(2, 2, 3)
    if np.any(learning_rates > 0):
        ax3.plot(iterations, learning_rates, 'r-', alpha=0.7, linewidth=1.5)
    ax3.set_xlabel('Iteration', fontsize=12)
    ax3.set_ylabel('Learning Rate', fontsize=12)
    ax3.set_title('Learning Rate Schedule', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, max_iter)
    if np.any(learning_rates > 0):
        ax3.set_yscale('log')
    
    # 4. Loss vs Accuracy 散点图
    ax4 = plt.subplot(2, 2, 4)
    ax4.scatter(losses, accuracies, c=iterations, cmap='viridis', s=10, alpha=0.6)
    ax4.set_xlabel('Loss', fontsize=12)
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Loss vs Accuracy', fontsize=12)
    ax4.grid(True, alpha=0.3)
    if len(losses) > 0:
        cbar = plt.colorbar(ax4.collections[0], ax=ax4)
        cbar.set_label('Iteration', fontsize=10)
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = Path(exp['result_dir']) / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'training_plots.png'
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 图表已保存: {output_file}")
    return True

def main():
    """主函数"""
    print("="*80)
    print("开始生成超参数调整实验训练图表")
    print("="*80)
    
    success_count = 0
    
    for exp in experiments:
        if generate_plots(exp):
            success_count += 1
    
    print("\n" + "="*80)
    print(f"✅ 完成! 成功生成 {success_count}/{len(experiments)} 个实验的图表")
    print("="*80)
    
    if success_count > 0:
        print("\n生成的图表文件:")
        for exp in experiments:
            output_file = Path(exp['result_dir']) / 'evaluation' / 'training_plots.png'
            if output_file.exists():
                print(f"  - {output_file}")

if __name__ == '__main__':
    main()


