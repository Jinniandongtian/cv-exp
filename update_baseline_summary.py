#!/usr/bin/env python
# -*- coding: utf-8 -*-
import re
import json
from pathlib import Path

def extract_eval_results(eval_log_file):
    """从eval.log中提取评估结果"""
    results = {}
    
    if not Path(eval_log_file).exists():
        return results
    
    with open(eval_log_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # 提取最终评估结果 - 尝试多种格式
    patterns = [
        r'Summary:\s*\n\s*\+\-+\+\n\s*\|\s*aAcc\s*\|\s*mIoU\s*\|\s*mAcc\s*\|\s*\n\s*\+\-+\+\n\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|',
        r'Summary:\s*\n\s*\+\-+\+\n\s*\|\s*aAcc\s*\|\s*mIoU\s*\|\s*mAcc\s*\|\s*\n\s*\+\-+\+\n\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*\n',
        r'\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*\n\s*\+\-+\+\s*\n\s*Summary:',
        r'Summary:\s*\n.*?\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|',
    ]
    
    match = None
    for pattern in patterns:
        match = re.search(pattern, content, re.DOTALL)
        if match:
            break
    
    if match:
        results['aAcc'] = float(match.group(1))
        results['mIoU'] = float(match.group(2))
        results['mAcc'] = float(match.group(3))
    
    return results

# 提取两个实验的结果
ade20k_log = 'results/ade20k_baseline_lr0.00006_ablationNone/evaluation/eval.log'
coco2017_log = 'results/baseline_coco2017_lr0.00006_ablationNone/evaluation/eval.log'

ade20k_results = extract_eval_results(ade20k_log)
coco2017_results = extract_eval_results(coco2017_log)

print("="*60)
print("评估结果提取")
print("="*60)

if ade20k_results:
    print(f"\nADE20K Baseline:")
    print(f"  aAcc: {ade20k_results['aAcc']:.2f}%")
    print(f"  mIoU: {ade20k_results['mIoU']:.2f}%")
    print(f"  mAcc: {ade20k_results['mAcc']:.2f}%")
else:
    print("\n⚠️  无法提取ADE20K结果")

if coco2017_results:
    print(f"\nCOCO2017 Baseline:")
    print(f"  aAcc: {coco2017_results['aAcc']:.2f}%")
    print(f"  mIoU: {coco2017_results['mIoU']:.2f}%")
    print(f"  mAcc: {coco2017_results['mAcc']:.2f}%")
else:
    print("\n⚠️  无法提取COCO2017结果")

# 更新summary.json文件
for exp_name, results in [('ade20k_baseline_lr0.00006_ablationNone', ade20k_results),
                          ('baseline_coco2017_lr0.00006_ablationNone', coco2017_results)]:
    summary_file = Path(f'results/{exp_name}/summary.json')
    if summary_file.exists() and results:
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        
        # 添加最终评估结果
        if 'metrics' not in summary:
            summary['metrics'] = {}
        
        summary['metrics']['final_evaluation'] = {
            'aAcc': results['aAcc'],
            'mIoU': results['mIoU'],
            'mAcc': results['mAcc']
        }
        summary['evaluation_completed'] = True
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 已更新 {exp_name}/summary.json")
    elif not results:
        print(f"\n⚠️  跳过 {exp_name} (无评估结果)")

print("\n" + "="*60)

