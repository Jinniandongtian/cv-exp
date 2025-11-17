# COCO2017 超参数调整实验 - 学习率0.00012 (实验1)

## 实验概述

- **实验名称**: `hyperparam_coco2017_lr0.00012_exp1`
- **数据集**: COCO2017
- **学习率**: 0.00012
- **总迭代数**: 160,000
- **完成时间**: 2025-11-08

## 最终评估结果

- **aAcc (平均准确率)**: 57.03%
- **mIoU (平均IoU)**: 21.78%
- **mAcc (平均类别准确率)**: 31.57%

## 目录结构

```
hyperparam_coco2017_lr0.00012_exp1/
├── checkpoints/
│   └── iter_160000.pth          # 最终训练检查点 (318MB)
├── logs/
│   └── train.log                 # 完整训练日志 (8.6MB)
├── configs/
│   └── hyperparam_coco2017_lr0.00012_exp1.py  # 训练配置文件
├── evaluation/
│   ├── metrics.json              # 详细的评估指标 (包含训练数据和验证历史)
│   ├── training_plots.png        # 训练曲线图表 (损失、准确率、学习率)
│   └── validation_metrics.png    # 验证指标变化图表
├── summary.json                  # 实验摘要
└── README.md                     # 本文件
```

## 训练配置

- **优化器**: AdamW
- **学习率**: 0.00012
- **Batch Size**: 4 samples/gpu
- **评估间隔**: 每8000次迭代
- **Checkpoint保存间隔**: 每6000次迭代
- **学习率调度**: Poly策略，warmup 1500次迭代

## 训练进度

训练已完成，共进行了160,000次迭代。训练过程中进行了20次验证评估，验证指标持续提升：

- **初始指标** (第1次评估): aAcc=32.47%, mIoU=3.37%, mAcc=6.64%
- **最终指标** (第20次评估): aAcc=57.03%, mIoU=21.78%, mAcc=31.57%

## 查看结果

### 查看实验摘要
```bash
cat summary.json | python -m json.tool
```

### 查看详细评估指标
```bash
cat evaluation/metrics.json | python -m json.tool
```

### 查看训练日志
```bash
tail -100 logs/train.log
```

### 查看训练图表
```bash
# 训练曲线图表
evaluation/training_plots.png

# 验证指标变化图表
evaluation/validation_metrics.png
```

## 使用检查点

### 继续训练
```bash
python tools/train.py experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py \
    --resume-from results/hyperparam_coco2017_lr0.00012_exp1/checkpoints/iter_160000.pth
```

### 评估模型
```bash
python tools/test.py experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py \
    results/hyperparam_coco2017_lr0.00012_exp1/checkpoints/iter_160000.pth \
    --eval mIoU
```

### 推理
```bash
python tools/test.py experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py \
    results/hyperparam_coco2017_lr0.00012_exp1/checkpoints/iter_160000.pth \
    --show-dir outputs/
```

## 训练图表说明

### training_plots.png
包含4个子图：
1. **训练损失** - 显示训练过程中损失的变化趋势
2. **训练准确率** - 显示训练过程中准确率的变化趋势
3. **学习率调度** - 显示学习率随迭代次数的变化（对数刻度）
4. **损失 vs 准确率** - 散点图显示损失和准确率的关系（颜色表示迭代次数）

### validation_metrics.png
显示验证指标在训练过程中的变化：
- **mIoU (%)** - 平均IoU随训练迭代的变化
- **mAcc (%)** - 平均类别准确率随训练迭代的变化
- **aAcc (%)** - 平均准确率随训练迭代的变化

## 文件大小

- Checkpoint: 318 MB
- 训练日志: 8.6 MB
- 评估数据: 376 KB
- 配置文件: 4 KB
- 总计: 约 327 MB

## 注意事项

1. 验证历史中的 `iter` 字段表示验证样本数（5000），而不是训练迭代数
2. 验证评估每8000次训练迭代进行一次，共进行了20次评估
3. 训练数据已采样（每1000次迭代采样一次），以减少文件大小
4. 所有图表均为PNG格式，分辨率150 DPI

