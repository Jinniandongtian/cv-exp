#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保存实验结果和运行验证集评估
"""
import os
import json
import shutil
import re
from pathlib import Path
import subprocess

# 实验配置
experiments = [
    {
        'name': 'ade20k_baseline_lr0.00006_ablationNone',
        'config': 'experiments/configs/baseline_ade20k_lr0.00006.py',
        'checkpoint': 'experiments/results/ade20k_baseline_lr0.00006_ablationNone/iter_160000.pth',
        'log': 'experiments/logs/ade20k_baseline_lr0.00006_ablationNone/train.log',
        'result_dir': 'experiments/results/ade20k_baseline_lr0.00006_ablationNone',
        'dataset': 'ADE20K'
    },
    {
        'name': 'baseline_coco2017_lr0.00006_ablationNone',
        'config': 'experiments/configs/baseline_coco2017_lr0.00006.py',
        'checkpoint': 'experiments/results/baseline_coco2017_lr0.00006_ablationNone/iter_160000.pth',
        'log': 'experiments/logs/baseline_coco2017_lr0.00006_ablationNone/train.log',
        'result_dir': 'experiments/results/baseline_coco2017_lr0.00006_ablationNone',
        'dataset': 'COCO2017'
    }
]

def extract_metrics_from_log(log_file):
    """从日志文件中提取评估指标"""
    metrics = {}
    if not os.path.exists(log_file):
        return metrics
    
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 提取最终验证结果
    # 查找最后的验证结果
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
    
    # 提取训练过程中的loss和准确率
    train_pattern = r'Iter\s+\[(\d+)/\d+\]\s+.*?loss:\s+([\d.]+)'
    train_matches = list(re.finditer(train_pattern, content))
    if train_matches:
        metrics['training'] = []
        for match in train_matches[-10:]:  # 最后10个迭代
            metrics['training'].append({
                'iter': int(match.group(1)),
                'loss': float(match.group(2))
            })
    
    return metrics

def save_experiment_results(exp):
    """保存单个实验的结果"""
    print(f"\n{'='*60}")
    print(f"处理实验: {exp['name']}")
    print(f"{'='*60}")
    
    # 创建结果目录
    result_base = Path('results')
    exp_result_dir = result_base / exp['name']
    exp_result_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建子目录
    subdirs = ['checkpoints', 'logs', 'configs', 'evaluation']
    for subdir in subdirs:
        (exp_result_dir / subdir).mkdir(exist_ok=True)
    
    # 1. 复制检查点文件
    if os.path.exists(exp['checkpoint']):
        checkpoint_dest = exp_result_dir / 'checkpoints' / 'iter_160000.pth'
        print(f"📦 复制检查点: {exp['checkpoint']} -> {checkpoint_dest}")
        shutil.copy2(exp['checkpoint'], checkpoint_dest)
    
    # 2. 复制日志文件
    if os.path.exists(exp['log']):
        log_dest = exp_result_dir / 'logs' / 'train.log'
        print(f"📝 复制日志: {exp['log']} -> {log_dest}")
        shutil.copy2(exp['log'], log_dest)
    
    # 3. 复制配置文件
    if os.path.exists(exp['config']):
        config_dest = exp_result_dir / 'configs' / os.path.basename(exp['config'])
        print(f"⚙️  复制配置: {exp['config']} -> {config_dest}")
        shutil.copy2(exp['config'], config_dest)
    
    # 4. 提取并保存指标
    metrics = extract_metrics_from_log(exp['log'])
    metrics_file = exp_result_dir / 'evaluation' / 'metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"📊 保存指标: {metrics_file}")
    
    # 5. 创建实验摘要
    summary = {
        'experiment_name': exp['name'],
        'dataset': exp['dataset'],
        'config_file': exp['config'],
        'checkpoint': exp['checkpoint'],
        'final_iteration': 160000,
        'metrics': metrics
    }
    
    summary_file = exp_result_dir / 'summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"📋 保存摘要: {summary_file}")
    
    return exp_result_dir

def run_evaluation(exp, result_dir):
    """运行验证集评估"""
    print(f"\n🔍 运行验证集评估: {exp['name']}")
    
    eval_dir = result_dir / 'evaluation'
    eval_log = eval_dir / 'eval.log'
    
    # 运行测试命令
    cmd = [
        'python', 'tools/test.py',
        exp['config'],
        exp['checkpoint'],
        '--eval', 'mIoU',
        '--out', str(eval_dir / 'results.pkl'),
        '--show-dir', str(eval_dir / 'visualizations')
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    
    with open(eval_log, 'w', encoding='utf-8') as f:
        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=os.getcwd()
        )
    
    if result.returncode == 0:
        print(f"✅ 评估完成，日志保存到: {eval_log}")
    else:
        print(f"❌ 评估失败，请查看日志: {eval_log}")
    
    return result.returncode == 0

def main():
    """主函数"""
    print("="*60)
    print("开始保存实验结果和运行评估")
    print("="*60)
    
    # 创建results根目录
    result_base = Path('results')
    result_base.mkdir(exist_ok=True)
    
    for exp in experiments:
        # 保存实验结果
        result_dir = save_experiment_results(exp)
        
        # 运行验证集评估
        run_evaluation(exp, result_dir)
    
    print("\n" + "="*60)
    print("✅ 所有实验结果已保存完成！")
    print("="*60)
    print(f"\n结果保存在: {result_base.absolute()}")
    for exp in experiments:
        exp_dir = result_base / exp['name']
        print(f"  - {exp['name']}: {exp_dir.absolute()}")

if __name__ == '__main__':
    main()




