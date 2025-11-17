#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保存COCO2017超参数调整实验的完整结果
包括：实验数据、评估结果和训练图表
"""
import os
import json
import shutil
import re
from pathlib import Path
import subprocess

# 实验配置
experiment = {
    'name': 'hyperparam_coco2017_lr0.00003_exp2',
    'config': 'experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py',
    'checkpoint': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2/iter_160000.pth',
    'log': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log',
    'result_dir': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2',
    'dataset': 'COCO2017',
    'description': 'COCO2017 - 学习率0.00003 (实验2)'
}

def extract_metrics_from_log(log_file):
    """从日志文件中提取评估指标"""
    metrics = {}
    if not os.path.exists(log_file):
        return metrics
    
    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # 提取最终验证结果
    val_pattern = r'Iter\(val\)\s+\[(\d+)\]\s+aAcc:\s+([\d.]+),\s+mIoU:\s+([\d.]+),\s+mAcc:\s+([\d.]+)'
    matches = list(re.finditer(val_pattern, content))
    if matches:
        last_match = matches[-1]
        metrics['final_validation'] = {
            'iter': int(last_match.group(1)),
            'aAcc': float(last_match.group(2)),
            'mIoU': float(last_match.group(3)),
            'mAcc': float(last_match.group(4))
        }
    
    # 提取所有验证结果
    metrics['validation_history'] = []
    for match in matches:
        metrics['validation_history'].append({
            'iter': int(match.group(1)),
            'aAcc': float(match.group(2)),
            'mIoU': float(match.group(3)),
            'mAcc': float(match.group(4))
        })
    
    # 提取训练过程中的数据点
    train_pattern = r'Iter\s+\[(\d+)/(\d+)\][\s\t]+lr:\s+([\d.e+-]+).*?decode\.loss_ce:\s+([\d.]+).*?decode\.acc_seg:\s+([\d.]+).*?loss:\s+([\d.]+)'
    train_matches = list(re.finditer(train_pattern, content))
    
    metrics['training_data'] = []
    # 采样训练数据（每1000次迭代采样一次，避免数据过多）
    sampled_iterations = set()
    for match in train_matches:
        iter_num = int(match.group(1))
        max_iter = int(match.group(2))
        lr = float(match.group(3))
        loss_ce = float(match.group(4))
        acc_seg = float(match.group(5))
        loss = float(match.group(6))
        
        # 每1000次迭代采样一次，或者在最后10000次迭代中每100次采样一次
        if iter_num % 1000 == 0 or (iter_num > max_iter - 10000 and iter_num % 100 == 0):
            if iter_num not in sampled_iterations:
                sampled_iterations.add(iter_num)
                metrics['training_data'].append({
                    'iter': iter_num,
                    'lr': lr,
                    'loss': loss,
                    'loss_ce': loss_ce,
                    'acc_seg': acc_seg
                })
    
    return metrics

def save_experiment_results(exp):
    """保存实验的完整结果"""
    print(f"\n{'='*80}")
    print(f"保存实验结果: {exp['name']}")
    print(f"{'='*80}")
    
    # 创建结果目录
    result_base = Path('results')
    exp_result_dir = result_base / exp['name']
    exp_result_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'configs', 'evaluation']
    for subdir in subdirs:
        (exp_result_dir / subdir).mkdir(exist_ok=True)
    
    print(f"\n📁 结果将保存到: {exp_result_dir.absolute()}")
    
    # 1. 复制检查点文件
    if os.path.exists(exp['checkpoint']):
        checkpoint_dest = exp_result_dir / 'checkpoints' / 'iter_160000.pth'
        print(f"\n📦 复制检查点...")
        print(f"   源: {exp['checkpoint']}")
        print(f"   目标: {checkpoint_dest}")
        shutil.copy2(exp['checkpoint'], checkpoint_dest)
        print(f"   ✅ 检查点已保存")
    else:
        print(f"\n⚠️  检查点不存在: {exp['checkpoint']}")
    
    # 2. 复制日志文件
    if os.path.exists(exp['log']):
        log_dest = exp_result_dir / 'logs' / 'train.log'
        print(f"\n📝 复制训练日志...")
        print(f"   源: {exp['log']}")
        print(f"   目标: {log_dest}")
        shutil.copy2(exp['log'], log_dest)
        print(f"   ✅ 训练日志已保存")
    else:
        print(f"\n⚠️  日志文件不存在: {exp['log']}")
    
    # 3. 复制配置文件
    if os.path.exists(exp['config']):
        config_dest = exp_result_dir / 'configs' / os.path.basename(exp['config'])
        print(f"\n⚙️  复制配置文件...")
        print(f"   源: {exp['config']}")
        print(f"   目标: {config_dest}")
        shutil.copy2(exp['config'], config_dest)
        print(f"   ✅ 配置文件已保存")
    else:
        print(f"\n⚠️  配置文件不存在: {exp['config']}")
    
    # 4. 提取并保存指标
    print(f"\n📊 提取评估指标...")
    metrics = extract_metrics_from_log(exp['log'])
    
    if metrics:
        metrics_file = exp_result_dir / 'evaluation' / 'metrics.json'
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"   ✅ 指标已保存到: {metrics_file}")
        
        if 'final_validation' in metrics:
            final = metrics['final_validation']
            print(f"\n   📈 最终评估结果:")
            print(f"      - aAcc: {final['aAcc']:.4f} ({final['aAcc']*100:.2f}%)")
            print(f"      - mIoU: {final['mIoU']:.4f} ({final['mIoU']*100:.2f}%)")
            print(f"      - mAcc: {final['mAcc']:.4f} ({final['mAcc']*100:.2f}%)")
    else:
        print(f"   ⚠️  无法提取指标")
    
    # 5. 创建实验摘要
    summary = {
        'experiment_name': exp['name'],
        'dataset': exp['dataset'],
        'description': exp['description'],
        'config_file': exp['config'],
        'checkpoint': exp['checkpoint'],
        'final_iteration': 160000,
        'metrics': metrics.get('final_validation', {}),
        'validation_history': metrics.get('validation_history', [])
    }
    
    summary_file = exp_result_dir / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n📋 实验摘要已保存到: {summary_file}")
    
    return exp_result_dir, metrics

def generate_training_plots(exp, result_dir, metrics):
    """生成训练图表"""
    print(f"\n{'='*80}")
    print(f"生成训练图表")
    print(f"{'='*80}")
    
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        matplotlib_available = True
    except ImportError:
        print("⚠️  matplotlib未安装，跳过图表生成")
        return False
    
    if not metrics or 'training_data' not in metrics or len(metrics['training_data']) == 0:
        print("⚠️  没有训练数据，跳过图表生成")
        return False
    
    print(f"\n📊 准备生成图表...")
    
    # 提取训练数据
    training_data = metrics['training_data']
    iterations = [d['iter'] for d in training_data]
    losses = [d['loss'] for d in training_data]
    accuracies = [d['acc_seg'] for d in training_data]
    learning_rates = [d['lr'] for d in training_data]
    
    print(f"   数据点数量: {len(iterations)}")
    print(f"   迭代范围: {min(iterations)} - {max(iterations)}")
    
    # 转换为numpy数组
    iterations = np.array(iterations)
    losses = np.array(losses)
    accuracies = np.array(accuracies)
    learning_rates = np.array(learning_rates)
    
    # 对数据进行排序
    sort_idx = np.argsort(iterations)
    iterations = iterations[sort_idx]
    losses = losses[sort_idx]
    accuracies = accuracies[sort_idx]
    learning_rates = learning_rates[sort_idx]
    
    # 创建图表
    # 从实验名称中提取学习率
    lr_match = re.search(r'lr([\d.]+)', exp['name'])
    lr_str = lr_match.group(1) if lr_match else '0.00003'
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f"Dataset: {exp['dataset']} | Experiment: {exp['name']} | LR: {lr_str}", 
                 fontsize=14, fontweight='bold')
    
    # 1. 训练损失图
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(iterations, losses, 'b-', alpha=0.7, linewidth=1.5)
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max(iterations))
    
    # 2. 训练准确率图
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(iterations, accuracies, 'g-', alpha=0.7, linewidth=1.5)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training Accuracy', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, max(iterations))
    
    # 3. 学习率图
    ax3 = plt.subplot(2, 2, 3)
    if np.any(learning_rates > 0):
        ax3.plot(iterations, learning_rates, 'r-', alpha=0.7, linewidth=1.5)
    ax3.set_xlabel('Iteration', fontsize=12)
    ax3.set_ylabel('Learning Rate', fontsize=12)
    ax3.set_title('Learning Rate Schedule', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, max(iterations))
    if np.any(learning_rates > 0):
        ax3.set_yscale('log')
    
    # 4. Loss vs Accuracy 散点图
    ax4 = plt.subplot(2, 2, 4)
    scatter = ax4.scatter(losses, accuracies, c=iterations, cmap='viridis', s=10, alpha=0.6)
    ax4.set_xlabel('Loss', fontsize=12)
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Loss vs Accuracy', fontsize=12)
    ax4.grid(True, alpha=0.3)
    if len(losses) > 0:
        cbar = plt.colorbar(scatter, ax=ax4)
        cbar.set_label('Iteration', fontsize=10)
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = result_dir / 'evaluation'
    output_file = output_dir / 'training_plots.png'
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ 图表已保存: {output_file}")
    
    # 如果有验证历史，生成验证指标图表
    if 'validation_history' in metrics and len(metrics['validation_history']) > 0:
        val_history = metrics['validation_history']
        val_iters = [v['iter'] for v in val_history]
        val_miou = [v['mIoU'] * 100 for v in val_history]
        val_macc = [v['mAcc'] * 100 for v in val_history]
        val_aacc = [v['aAcc'] * 100 for v in val_history]
        
        fig2 = plt.figure(figsize=(12, 8))
        fig2.suptitle(f"Validation Metrics: {exp['name']}", fontsize=14, fontweight='bold')
        
        ax = plt.subplot(1, 1, 1)
        ax.plot(val_iters, val_miou, 'b-o', label='mIoU (%)', linewidth=2, markersize=8)
        ax.plot(val_iters, val_macc, 'g-s', label='mAcc (%)', linewidth=2, markersize=8)
        ax.plot(val_iters, val_aacc, 'r-^', label='aAcc (%)', linewidth=2, markersize=8)
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Metric Value (%)', fontsize=12)
        ax.set_title('Validation Metrics Over Training', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        
        plt.tight_layout()
        
        val_plot_file = output_dir / 'validation_metrics.png'
        plt.savefig(val_plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ 验证指标图表已保存: {val_plot_file}")
    
    return True

def run_evaluation(exp, result_dir):
    """运行验证集评估"""
    print(f"\n{'='*80}")
    print(f"运行验证集评估")
    print(f"{'='*80}")
    
    eval_dir = result_dir / 'evaluation'
    eval_log = eval_dir / 'eval.log'
    
    config_file = exp['config']
    checkpoint = exp['checkpoint']
    
    print(f"\n🔍 运行评估...")
    print(f"   配置文件: {config_file}")
    print(f"   Checkpoint: {checkpoint}")
    print(f"   日志文件: {eval_log}")
    print("")
    
    # 激活conda环境并运行测试命令
    shell_cmd = (
        'source /root/miniconda3/etc/profile.d/conda.sh && '
        'conda activate segnext && '
        f'cd {os.getcwd()} && '
        'export CUDA_VISIBLE_DEVICES=0 && '
        f'python tools/test.py {config_file} {checkpoint} --eval mIoU'
    )
    
    try:
        with open(eval_log, 'w', encoding='utf-8') as f:
            result = subprocess.run(
                shell_cmd,
                shell=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=3600,  # 1小时超时
                executable='/bin/bash'
            )
        
        # 提取评估结果（无论返回码如何，都尝试提取）
        eval_results = {}
        with open(eval_log, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            # 查找Summary表格 - 尝试多种格式
            patterns = [
                r'Summary:\s*\n\s*\+\-+\+\n\s*\|\s*aAcc\s*\|\s*mIoU\s*\|\s*mAcc\s*\|\s*\n\s*\+\-+\+\n\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|',
                r'Summary:\s*\n\s*\+\-+\+\n\s*\|\s*aAcc\s*\|\s*mIoU\s*\|\s*mAcc\s*\|\s*\n\s*\+\-+\+\n\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*\n',
                r'Summary:\s*\n.*?\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|',
            ]
            
            match = None
            for pattern in patterns:
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    break
            
            if match:
                # 评估结果以百分比形式存储，需要转换为小数
                eval_results = {
                    'aAcc': float(match.group(1)) / 100.0,
                    'mIoU': float(match.group(2)) / 100.0,
                    'mAcc': float(match.group(3)) / 100.0
                }
                print(f"✅ 评估完成，日志保存到: {eval_log}")
                print(f"\n   📊 最终评估结果:")
                print(f"      - aAcc: {eval_results['aAcc']:.4f} ({eval_results['aAcc']*100:.2f}%)")
                print(f"      - mIoU: {eval_results['mIoU']:.4f} ({eval_results['mIoU']*100:.2f}%)")
                print(f"      - mAcc: {eval_results['mAcc']:.4f} ({eval_results['mAcc']*100:.2f}%)")
                
                # 更新summary.json
                summary_file = result_dir / 'summary.json'
                if summary_file.exists():
                    with open(summary_file, 'r', encoding='utf-8') as f:
                        summary = json.load(f)
                    summary['final_evaluation'] = eval_results
                    summary['evaluation_completed'] = True
                    with open(summary_file, 'w', encoding='utf-8') as f:
                        json.dump(summary, f, indent=2, ensure_ascii=False)
                    print(f"\n   ✅ 已更新summary.json")
            else:
                print(f"⚠️  无法从日志中提取评估结果")
        
        if result.returncode != 0 and not eval_results:
            print(f"⚠️  评估完成但返回码非0，请查看日志: {eval_log}")
    except subprocess.TimeoutExpired:
        print(f"⚠️  评估超时")
    except Exception as e:
        print(f"⚠️  评估出错: {e}")
    
    return result.returncode == 0 if 'result' in locals() else False

def main():
    """主函数"""
    print("="*80)
    print("保存COCO2017实验完整结果")
    print("="*80)
    
    # 保存实验结果
    result_dir, metrics = save_experiment_results(experiment)
    
    # 生成训练图表
    generate_training_plots(experiment, result_dir, metrics)
    
    # 运行评估
    run_evaluation(experiment, result_dir)
    
    print("\n" + "="*80)
    print("✅ 所有结果已保存完成！")
    print("="*80)
    print(f"\n结果保存在: {result_dir.absolute()}")
    print(f"\n目录结构:")
    print(f"  {result_dir}/")
    print(f"    ├── checkpoints/")
    print(f"    │   └── iter_160000.pth")
    print(f"    ├── logs/")
    print(f"    │   └── train.log")
    print(f"    ├── configs/")
    print(f"    │   └── {os.path.basename(experiment['config'])}")
    print(f"    ├── evaluation/")
    print(f"    │   ├── metrics.json")
    print(f"    │   ├── training_plots.png")
    print(f"    │   ├── validation_metrics.png")
    print(f"    │   └── eval.log")
    print(f"    └── summary.json")
    print("="*80)

if __name__ == '__main__':
    main()

