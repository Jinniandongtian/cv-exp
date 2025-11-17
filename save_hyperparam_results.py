#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保存超参数调整实验结果和运行验证集评估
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
        'name': 'hyperparam_ade20k_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py',
        'checkpoint': 'experiments/results/hyperparam_ade20k_lr0.00012_exp1/iter_160000.pth',
        'log': 'experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log',
        'result_dir': 'experiments/results/hyperparam_ade20k_lr0.00012_exp1',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00012 (实验1)'
    },
    {
        'name': 'hyperparam_ade20k_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py',
        'checkpoint': 'experiments/results/hyperparam_ade20k_lr0.00003_exp2/iter_160000.pth',
        'log': 'experiments/results/hyperparam_ade20k_lr0.00003_exp2/training.log',
        'result_dir': 'experiments/results/hyperparam_ade20k_lr0.00003_exp2',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00003 (实验2)'
    },
    {
        'name': 'hyperparam_coco2017_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py',
        'checkpoint': 'experiments/results/hyperparam_coco2017_lr0.00012_exp1/iter_160000.pth',
        'log': 'experiments/results/hyperparam_coco2017_lr0.00012_exp1/training.log',
        'result_dir': 'experiments/results/hyperparam_coco2017_lr0.00012_exp1',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00012 (实验1)'
    },
    {
        'name': 'hyperparam_coco2017_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py',
        'checkpoint': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2/iter_160000.pth',
        'log': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2/training.log',
        'result_dir': 'experiments/results/hyperparam_coco2017_lr0.00003_exp2',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00003 (实验2)'
    }
]

def extract_metrics_from_log(log_file):
    """从日志文件中提取评估指标"""
    if not os.path.exists(log_file):
        return None
    
    metrics = []
    pattern = r'Iter \[(\d+)\].*?aAcc: ([\d.]+), mIoU: ([\d.]+), mAcc: ([\d.]+)'
    
    try:
        with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            matches = re.findall(pattern, content)
            for match in matches:
                metrics.append({
                    'iter': int(match[0]),
                    'aAcc': float(match[1]),
                    'mIoU': float(match[2]),
                    'mAcc': float(match[3])
                })
    except Exception as e:
        print(f"  警告: 无法解析日志文件 {log_file}: {e}")
    
    return metrics[-1] if metrics else None

def save_results_and_evaluate(exp):
    """保存实验结果并运行评估"""
    exp_name = exp['name']
    result_dir = Path(f"results/{exp_name}")
    
    print(f"\n处理实验: {exp['description']}")
    print(f"  结果目录: {result_dir}")
    
    # 创建结果目录结构
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / 'checkpoints').mkdir(exist_ok=True)
    (result_dir / 'logs').mkdir(exist_ok=True)
    (result_dir / 'configs').mkdir(exist_ok=True)
    (result_dir / 'evaluation').mkdir(exist_ok=True)
    
    # 复制checkpoint
    checkpoint_src = exp['checkpoint']
    if os.path.exists(checkpoint_src):
        checkpoint_dst = result_dir / 'checkpoints' / 'iter_160000.pth'
        print(f"  复制checkpoint: {checkpoint_src} -> {checkpoint_dst}")
        shutil.copy2(checkpoint_src, checkpoint_dst)
    else:
        print(f"  警告: checkpoint不存在: {checkpoint_src}")
    
    # 复制日志文件（优先train_stdout.log，然后是training.log）
    result_dir_src = Path(exp['result_dir'])
    log_copied = False
    
    if result_dir_src.exists():
        # 优先查找train_stdout.log（包含完整训练日志）
        stdout_log = result_dir_src / 'train_stdout.log'
        if stdout_log.exists() and stdout_log.stat().st_size > 0:
            log_dst = result_dir / 'logs' / 'train.log'
            print(f"  复制日志: {stdout_log} -> {log_dst}")
            shutil.copy2(stdout_log, log_dst)
            log_copied = True
        
        # 如果没有train_stdout.log，尝试training.log
        if not log_copied:
            training_log = result_dir_src / 'training.log'
            if training_log.exists() and training_log.stat().st_size > 0:
                log_dst = result_dir / 'logs' / 'train.log'
                print(f"  复制日志: {training_log} -> {log_dst}")
                shutil.copy2(training_log, log_dst)
                log_copied = True
        
        # 如果都没有，尝试其他.log文件
        if not log_copied:
            log_src = exp['log']
            if os.path.exists(log_src):
                log_dst = result_dir / 'logs' / 'train.log'
                print(f"  复制日志: {log_src} -> {log_dst}")
                shutil.copy2(log_src, log_dst)
                log_copied = True
            else:
                # 查找其他.log文件
                for log_file in sorted(result_dir_src.glob('*.log'), key=lambda x: x.stat().st_mtime, reverse=True):
                    if log_file.stat().st_size > 0:
                        log_dst = result_dir / 'logs' / log_file.name
                        print(f"  复制日志: {log_file} -> {log_dst}")
                        shutil.copy2(log_file, log_dst)
                        log_copied = True
                        break
    
    if not log_copied:
        print(f"  ⚠️  未找到有效的日志文件")
    
    # 复制配置文件
    config_src = exp['config']
    if os.path.exists(config_src):
        config_dst = result_dir / 'configs' / Path(config_src).name
        print(f"  复制配置: {config_src} -> {config_dst}")
        shutil.copy2(config_src, config_dst)
    
    # 提取评估指标（从已保存的日志文件）
    saved_log = result_dir / 'logs' / 'train.log'
    metrics = None
    if saved_log.exists():
        metrics = extract_metrics_from_log(str(saved_log))
    
    # 如果还没有找到，尝试从原始目录查找
    if not metrics:
        result_dir_src = Path(exp['result_dir'])
        if result_dir_src.exists():
            # 优先从train_stdout.log提取
            stdout_log = result_dir_src / 'train_stdout.log'
            if stdout_log.exists():
                metrics = extract_metrics_from_log(str(stdout_log))
            if not metrics:
                # 尝试其他日志文件
                for log_file in sorted(result_dir_src.glob('*.log'), key=lambda x: x.stat().st_mtime, reverse=True):
                    if log_file.stat().st_size > 0:
                        metrics = extract_metrics_from_log(str(log_file))
                        if metrics:
                            break
    
    # 运行验证集评估
    if os.path.exists(checkpoint_src):
        print(f"  运行验证集评估...")
        config_file = exp['config']
        eval_cmd = [
            'python', 'tools/test.py',
            config_file,
            checkpoint_src,
            '--eval', 'mIoU'
        ]
        
        try:
            result = subprocess.run(
                eval_cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1小时超时
            )
            
            # 保存评估输出
            eval_output_file = result_dir / 'evaluation' / 'eval_output.txt'
            with open(eval_output_file, 'w') as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\n\nSTDERR:\n")
                    f.write(result.stderr)
            
            # 从输出中提取指标
            if result.returncode == 0:
                eval_pattern = r'aAcc: ([\d.]+), mIoU: ([\d.]+), mAcc: ([\d.]+)'
                eval_matches = re.findall(eval_pattern, result.stdout)
                if eval_matches:
                    metrics = {
                        'iter': 160000,
                        'aAcc': float(eval_matches[-1][0]),
                        'mIoU': float(eval_matches[-1][1]),
                        'mAcc': float(eval_matches[-1][2])
                    }
                    print(f"  ✅ 评估完成: mIoU={metrics['mIoU']:.4f}, mAcc={metrics['mAcc']:.4f}")
                else:
                    print(f"  ⚠️  评估完成但无法提取指标")
            else:
                print(f"  ⚠️  评估失败，返回码: {result.returncode}")
        except subprocess.TimeoutExpired:
            print(f"  ⚠️  评估超时")
        except Exception as e:
            print(f"  ⚠️  评估出错: {e}")
    
    # 保存实验信息
    exp_info = {
        'name': exp_name,
        'dataset': exp['dataset'],
        'description': exp['description'],
        'config': exp['config'],
        'final_iteration': 160000,
        'metrics': metrics
    }
    
    info_file = result_dir / 'experiment_info.json'
    with open(info_file, 'w') as f:
        json.dump(exp_info, f, indent=2)
    
    print(f"  ✅ 实验信息已保存")
    
    return exp_info

def main():
    """主函数"""
    print("="*80)
    print("保存超参数调整实验结果")
    print("="*80)
    
    all_exp_info = []
    
    for exp in experiments:
        if os.path.exists(exp['checkpoint']):
            exp_info = save_results_and_evaluate(exp)
            all_exp_info.append(exp_info)
        else:
            print(f"\n⚠️  跳过未完成的实验: {exp['name']} (checkpoint不存在)")
    
    # 保存总结
    summary = {
        'experiments': all_exp_info,
        'overview': {
            'total_experiments': len(experiments),
            'completed': len(all_exp_info)
        }
    }
    
    summary_file = Path('results/hyperparam_experiments_summary.json')
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*80)
    print("结果保存完成")
    print("="*80)
    print(f"成功处理: {len(all_exp_info)}/{len(experiments)} 个实验")
    print(f"总结文件: {summary_file}")
    print("\n现在运行以下命令生成训练图表:")
    print("  python generate_hyperparam_plots.py")
    print("="*80)

if __name__ == '__main__':
    main()

