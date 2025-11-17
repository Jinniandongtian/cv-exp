# 实验结果汇总

本目录包含所有训练实验的结果、检查点、日志和评估指标。

## 实验概览

- **总实验数**: 2
- **所有实验已完成**: ✅

### 实验结果

| 实验名称 | 数据集 | 最终迭代 | aAcc | mIoU | mAcc |
|---------|--------|---------|------|------|------|
| ade20k_baseline_lr0.00006_ablationNone | ADE20K | 160000 | 0.7185 | 0.2344 | 0.3145 |
| baseline_coco2017_lr0.00006_ablationNone | COCO2017 | 160000 | 0.5536 | 0.1989 | 0.2933 |

## 目录结构

每个实验都有以下目录结构：

```
results/
├── experiments_summary.json          # 所有实验的总体摘要
├── {experiment_name}/               # 实验目录
│   ├── checkpoints/                 # 检查点文件
│   │   └── iter_160000.pth         # 最终检查点
│   ├── configs/                     # 配置文件
│   │   └── {config_file}.py        # 实验配置
│   ├── logs/                        # 训练日志
│   │   └── train.log               # 完整训练日志
│   ├── evaluation/                  # 评估结果
│   │   ├── metrics.json            # 提取的评估指标
│   │   ├── training_plots.png      # 训练图表（损失、准确率、学习率等）
│   │   └── eval.log                # 评估日志（如果有）
│   └── summary.json                # 实验摘要
```

## 文件说明

### 1. experiments_summary.json
包含所有实验的总体摘要，包括：
- 实验名称和数据集
- 最终迭代次数
- 最终验证指标（aAcc, mIoU, mAcc）

### 2. {experiment_name}/summary.json
单个实验的详细摘要，包括：
- 实验配置信息
- 检查点路径
- 训练和验证指标

### 3. {experiment_name}/evaluation/metrics.json
从训练日志中提取的评估指标，包括：
- 最终验证结果
- 训练过程中的loss值

### 4. {experiment_name}/checkpoints/iter_160000.pth
最终训练检查点，包含：
- 模型权重
- 优化器状态
- 训练迭代数

### 5. {experiment_name}/logs/train.log
完整的训练日志，包含：
- 训练过程的所有输出
- 验证结果
- 每个类别的IoU和Acc值

## 实验结果详情

### ADE20K 实验
- **配置**: `experiments/configs/baseline_ade20k_lr0.00006.py`
- **学习率**: 0.00006
- **最终结果**:
  - aAcc: 71.85%
  - mIoU: 23.44%
  - mAcc: 31.45%

### COCO2017 实验
- **配置**: `experiments/configs/baseline_coco2017_lr0.00006.py`
- **学习率**: 0.00006
- **最终结果**:
  - aAcc: 55.36%
  - mIoU: 19.89%
  - mAcc: 29.33%

## 查看结果

### 查看总体摘要
```bash
cat results/experiments_summary.json | python -m json.tool
```

### 查看单个实验摘要
```bash
cat results/ade20k_baseline_lr0.00006_ablationNone/summary.json | python -m json.tool
```

### 查看评估指标
```bash
cat results/ade20k_baseline_lr0.00006_ablationNone/evaluation/metrics.json | python -m json.tool
```

### 查看训练日志
```bash
tail -100 results/ade20k_baseline_lr0.00006_ablationNone/logs/train.log
```

### 查看训练图表
训练图表已自动生成，包含4个子图：
1. **训练损失** - 显示训练过程中损失的变化
2. **训练准确率** - 显示训练过程中准确率的变化
3. **学习率调度** - 显示学习率随迭代次数的变化
4. **损失 vs 准确率** - 散点图显示损失和准确率的关系

图表位置：
- `results/ade20k_baseline_lr0.00006_ablationNone/evaluation/training_plots.png`
- `results/baseline_coco2017_lr0.00006_ablationNone/evaluation/training_plots.png`

## 使用检查点

### 继续训练
```bash
python tools/train.py experiments/configs/baseline_ade20k_lr0.00006.py \
    --resume-from results/ade20k_baseline_lr0.00006_ablationNone/checkpoints/iter_160000.pth
```

### 评估模型
```bash
python tools/test.py experiments/configs/baseline_ade20k_lr0.00006.py \
    results/ade20k_baseline_lr0.00006_ablationNone/checkpoints/iter_160000.pth \
    --eval mIoU
```

## 注意事项

1. 所有检查点文件较大（约318MB），请确保有足够的磁盘空间
2. 训练日志文件可能很大，建议使用 `tail` 或 `less` 查看
3. 评估结果已从训练日志中提取，无需重新运行评估（除非需要可视化结果）

## 生成时间

- 实验完成时间: 2025-11-06
- 结果保存时间: 2025-11-06


