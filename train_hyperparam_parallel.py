#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超参数调整实验并行训练脚本 - 同时在两个GPU上运行两个实验
"""
import os
import sys
import subprocess
import time
import signal
from pathlib import Path

# 实验配置
experiments = [
    {
        'name': 'hyperparam_ade20k_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00012 (实验1)',
        'gpu': 0
    },
    {
        'name': 'hyperparam_ade20k_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py',
        'dataset': 'ADE20K',
        'description': 'ADE20K - 学习率0.00003 (实验2)',
        'gpu': 1
    },
    {
        'name': 'hyperparam_coco2017_lr0.00012_exp1',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00012 (实验1)',
        'gpu': 0
    },
    {
        'name': 'hyperparam_coco2017_lr0.00003_exp2',
        'config': 'experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py',
        'dataset': 'COCO2017',
        'description': 'COCO2017 - 学习率0.00003 (实验2)',
        'gpu': 1
    }
]

def check_experiment_completed(exp_name):
    """检查实验是否已完成"""
    checkpoint_path = f'experiments/results/{exp_name}/iter_160000.pth'
    return os.path.exists(checkpoint_path)

def check_gpu_available(gpu_id):
    """检查GPU是否可用"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            for line in lines:
                parts = line.split(', ')
                if len(parts) >= 3 and parts[0].strip() == str(gpu_id):
                    mem_used = int(parts[1].split()[0])
                    mem_total = int(parts[2].split()[0])
                    # 如果GPU内存使用小于100MB，认为可用
                    return mem_used < 100
        return False
    except:
        return True  # 如果无法检查，假设可用

def train_experiment(exp, background=False):
    """训练单个实验"""
    exp_name = exp['name']
    config_file = exp['config']
    gpu_id = exp.get('gpu', 0)
    
    print(f"\n{'='*80}")
    print(f"开始训练: {exp['description']}")
    print(f"配置文件: {config_file}")
    print(f"GPU: {gpu_id}")
    print(f"{'='*80}\n")
    
    # 检查是否已完成
    if check_experiment_completed(exp_name):
        print(f"⚠️  实验 {exp_name} 已完成，跳过训练")
        return None
    
    # 检查配置文件是否存在
    if not os.path.exists(config_file):
        print(f"❌ 配置文件不存在: {config_file}")
        return None
    
    # 检查GPU是否可用
    if not check_gpu_available(gpu_id):
        print(f"⚠️  GPU {gpu_id} 正在使用中，等待...")
        time.sleep(10)
        if not check_gpu_available(gpu_id):
            print(f"❌ GPU {gpu_id} 仍在使用中，跳过此实验")
            return None
    
    # 构建训练命令
    cmd = [
        sys.executable, 'tools/train.py',
        config_file,
        '--work-dir', f'experiments/results/{exp_name}'
    ]
    
    # 设置CUDA_VISIBLE_DEVICES环境变量
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    print(f"执行命令: CUDA_VISIBLE_DEVICES={gpu_id} {' '.join(cmd)}\n")
    
    try:
        if background:
            # 后台运行
            process = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid  # 创建新的进程组
            )
            print(f"✅ 实验 {exp_name} 已在后台启动 (PID: {process.pid})")
            print(f"   日志文件: experiments/results/{exp_name}/training.log")
            return process
        else:
            # 前台运行
            result = subprocess.run(cmd, env=env, check=False)
            if result.returncode == 0:
                print(f"\n✅ 实验 {exp_name} 训练完成")
                return True
            else:
                print(f"\n❌ 实验 {exp_name} 训练失败，返回码: {result.returncode}")
                return False
    except Exception as e:
        print(f"\n❌ 训练过程中出错: {e}")
        return None

def show_log_tail(exp_name, lines=20):
    """显示实验日志的最后几行"""
    import glob
    import json
    
    result_dir = f'experiments/results/{exp_name}'
    
    # 查找所有日志文件
    log_files = []
    
    # 优先查找training.log
    training_log = f'{result_dir}/training.log'
    if os.path.exists(training_log):
        log_files.append(training_log)
    
    # 查找所有.log文件
    log_files.extend(glob.glob(f'{result_dir}/*.log'))
    
    # 查找JSON格式日志
    json_logs = glob.glob(f'{result_dir}/*.log.json')
    if json_logs:
        log_files.extend(json_logs)
    
    if not log_files:
        print(f"⚠️  未找到实验 {exp_name} 的日志文件")
        return False
    
    # 显示最新的日志文件
    log_file = max(log_files, key=os.path.getmtime)
    
    print(f"\n{'='*80}")
    print(f"实验 {exp_name} 的最新日志 (最后{lines}行):")
    print(f"日志文件: {log_file}")
    print(f"{'='*80}")
    
    try:
        if log_file.endswith('.json'):
            # JSON格式日志
            with open(log_file, 'r') as f:
                all_lines = f.readlines()
                # 显示最后几行
                for line in all_lines[-lines:]:
                    try:
                        log_entry = json.loads(line.strip())
                        if 'message' in log_entry:
                            print(log_entry['message'])
                        else:
                            print(json.dumps(log_entry, indent=2, ensure_ascii=False))
                    except:
                        print(line.strip())
        else:
            # 普通文本日志
            result = subprocess.run(
                ['tail', '-n', str(lines), log_file],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                print(result.stdout)
            else:
                print("无法读取日志文件")
    except Exception as e:
        print(f"读取日志出错: {e}")
    
    return True

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='超参数调整实验并行训练')
    parser.add_argument('--mode', choices=['train', 'status', 'logs'], default='train',
                       help='运行模式: train=训练, status=查看状态, logs=查看日志')
    parser.add_argument('--exp', type=str, help='指定实验名称（用于logs模式）')
    parser.add_argument('--lines', type=int, default=20, help='日志显示行数（用于logs模式）')
    parser.add_argument('--batch', type=int, default=2, help='同时运行的实验数量（默认2个）')
    
    args = parser.parse_args()
    
    if args.mode == 'status':
        # 查看状态
        print("="*80)
        print("实验状态")
        print("="*80)
        
        # 检查GPU状态
        print("\nGPU状态:")
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total', '--format=csv'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                print(result.stdout)
        except:
            print("无法获取GPU状态")
        
        # 检查实验状态
        print("\n实验状态:")
        for exp in experiments:
            status = "✅ 已完成" if check_experiment_completed(exp['name']) else "⏳ 进行中/待训练"
            log_file = f'experiments/results/{exp["name"]}/training.log'
            if os.path.exists(log_file):
                # 检查进程
                result = subprocess.run(
                    ['pgrep', '-f', f"train.py.*{exp['name']}"],
                    capture_output=True
                )
                if result.returncode == 0:
                    status = "🔄 运行中"
            
            print(f"  {exp['description']} (GPU {exp['gpu']}) - {status}")
        
        return
    
    if args.mode == 'logs':
        # 查看日志
        if args.exp:
            show_log_tail(args.exp, args.lines)
        else:
            print("请使用 --exp 指定实验名称")
            print("可用实验:")
            for exp in experiments:
                print(f"  - {exp['name']}: {exp['description']}")
        return
    
    # 训练模式
    print("="*80)
    print("超参数调整实验并行训练")
    print("="*80)
    print(f"总共 {len(experiments)} 个实验需要训练")
    print(f"同时运行 {args.batch} 个实验\n")
    
    # 显示实验列表
    for i, exp in enumerate(experiments, 1):
        status = "✅ 已完成" if check_experiment_completed(exp['name']) else "⏳ 待训练"
        print(f"{i}. {exp['description']} (GPU {exp['gpu']}) - {status}")
    
    print("\n开始并行训练...\n")
    
    # 分批训练
    processes = []
    completed = []
    
    # 第一轮：启动第一批实验
    batch_experiments = [e for e in experiments if not check_experiment_completed(e['name'])]
    
    if len(batch_experiments) == 0:
        print("所有实验都已完成！")
        return
    
    # 启动第一批（最多args.batch个）
    for i, exp in enumerate(batch_experiments[:args.batch]):
        process = train_experiment(exp, background=True)
        if process:
            processes.append((exp['name'], process, exp))
            time.sleep(5)  # 启动间隔
    
    print(f"\n✅ 已启动 {len(processes)} 个实验")
    print("\n提示:")
    print("  - 查看状态: python train_hyperparam_parallel.py --mode status")
    print("  - 查看日志: python train_hyperparam_parallel.py --mode logs --exp <实验名>")
    print("  - 实时日志: tail -f experiments/results/<实验名>/training.log")
    print("\n等待实验完成...")
    
    # 等待所有进程完成
    while processes:
        for exp_name, process, exp in processes[:]:
            if process.poll() is not None:
                # 进程已结束
                processes.remove((exp_name, process, exp))
                if check_experiment_completed(exp_name):
                    completed.append(exp_name)
                    print(f"\n✅ 实验 {exp_name} 已完成")
                else:
                    print(f"\n⚠️  实验 {exp_name} 进程已结束，但未找到最终checkpoint")
                
                # 启动下一个实验
                remaining = [e for e in batch_experiments if e['name'] not in completed and 
                             not any(p[0] == e['name'] for p in processes)]
                if remaining:
                    next_exp = remaining[0]
                    new_process = train_experiment(next_exp, background=True)
                    if new_process:
                        processes.append((next_exp['name'], new_process, next_exp))
                        print(f"✅ 已启动下一个实验: {next_exp['name']}")
        
        time.sleep(30)  # 每30秒检查一次
    
    # 总结
    print("\n" + "="*80)
    print("训练总结")
    print("="*80)
    print(f"✅ 成功完成: {len(completed)}/{len(batch_experiments)}")
    if completed:
        print("完成的实验:")
        for name in completed:
            print(f"  - {name}")
    
    # 如果所有实验都完成，提示保存结果
    if len(completed) == len(batch_experiments):
        print("\n" + "="*80)
        print("所有实验训练完成！")
        print("="*80)
        print("请运行以下命令保存实验结果和生成图表:")
        print("  python save_hyperparam_results.py")
        print("  python generate_hyperparam_plots.py")
        print("="*80)

if __name__ == '__main__':
    main()

