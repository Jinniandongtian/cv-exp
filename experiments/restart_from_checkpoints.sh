#!/bin/bash
# 从最新检查点重启两个训练任务

echo "=========================================="
echo "从检查点重启训练"
echo "=========================================="
echo ""

# 检查并停止现有训练进程
echo "步骤1: 检查并停止现有训练进程..."
pkill -f "train.py.*baseline_ade20k" 2>/dev/null
pkill -f "train.py.*baseline_coco2017" 2>/dev/null
sleep 3

# 确认已停止
if ps aux | grep "train.py" | grep -v grep > /dev/null; then
    echo "⚠️  警告: 仍有训练进程在运行，强制停止..."
    pkill -9 -f "train.py.*baseline" 2>/dev/null
    sleep 2
fi

echo "✅ 已清理训练进程"
echo ""

# 切换到项目目录
cd /root/autodl-tmp/SegNeXt

# 定义检查点路径
ADE20K_CHECKPOINT="experiments/results/ade20k_baseline_lr0.00006_ablationNone/iter_136000.pth"
COCO2017_CHECKPOINT="experiments/results/baseline_coco2017_lr0.00006_ablationNone/iter_132000.pth"

echo "步骤2: 验证检查点文件..."
if [ ! -f "$ADE20K_CHECKPOINT" ]; then
    echo "❌ ADE20K检查点不存在: $ADE20K_CHECKPOINT"
    exit 1
fi

if [ ! -f "$COCO2017_CHECKPOINT" ]; then
    echo "❌ COCO2017检查点不存在: $COCO2017_CHECKPOINT"
    exit 1
fi

echo "✅ 检查点文件存在"
echo "  - ADE20K: $ADE20K_CHECKPOINT"
echo "  - COCO2017: $COCO2017_CHECKPOINT"
echo ""

# 创建日志目录
mkdir -p experiments/logs/ade20k_baseline_lr0.00006_ablationNone
mkdir -p experiments/logs/baseline_coco2017_lr0.00006_ablationNone

echo "步骤3: 重启ADE20K训练（从 iter_136000）..."
cd /root/autodl-tmp/SegNeXt
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/segnext/bin/python -u tools/train.py \
    experiments/configs/baseline_ade20k_lr0.00006.py \
    --work-dir experiments/results/ade20k_baseline_lr0.00006_ablationNone \
    --resume-from "$ADE20K_CHECKPOINT" \
    --launcher none --gpus 1 \
    2>&1 | stdbuf -oL -eL tee experiments/logs/ade20k_baseline_lr0.00006_ablationNone/train.log 2>&1 &

ADE20K_PID=$!
echo "✅ ADE20K训练已启动 (PID: $ADE20K_PID)"
echo ""

echo "步骤4: 重启COCO2017训练（从 iter_132000）..."
cd /root/autodl-tmp/SegNeXt
CUDA_VISIBLE_DEVICES=1 /root/miniconda3/envs/segnext/bin/python -u tools/train.py \
    experiments/configs/baseline_coco2017_lr0.00006.py \
    --work-dir experiments/results/baseline_coco2017_lr0.00006_ablationNone \
    --resume-from "$COCO2017_CHECKPOINT" \
    --launcher none --gpus 1 \
    2>&1 | stdbuf -oL -eL tee experiments/logs/baseline_coco2017_lr0.00006_ablationNone/train.log 2>&1 &

COCO2017_PID=$!
echo "✅ COCO2017训练已启动 (PID: $COCO2017_PID)"
echo ""

echo "步骤5: 等待几秒后验证训练状态..."
sleep 5

# 验证训练进程
echo ""
echo "训练状态检查:"
echo "=========================================="

if ps -p $ADE20K_PID > /dev/null 2>&1; then
    echo "✅ ADE20K训练正在运行 (PID: $ADE20K_PID)"
    echo "   - 检查点: iter_136000"
    echo "   - 日志: experiments/logs/ade20k_baseline_lr0.00006_ablationNone/train.log"
else
    echo "❌ ADE20K训练进程未运行"
    echo "   请检查日志: tail -50 experiments/logs/ade20k_baseline_lr0.00006_ablationNone/train.log"
fi

if ps -p $COCO2017_PID > /dev/null 2>&1; then
    echo "✅ COCO2017训练正在运行 (PID: $COCO2017_PID)"
    echo "   - 检查点: iter_132000"
    echo "   - 日志: experiments/logs/baseline_coco2017_lr0.00006_ablationNone/train.log"
else
    echo "❌ COCO2017训练进程未运行"
    echo "   请检查日志: tail -50 experiments/logs/baseline_coco2017_lr0.00006_ablationNone/train.log"
fi

echo ""
echo "=========================================="
echo "重启完成！"
echo ""
echo "查看训练日志:"
echo "  tail -f experiments/logs/ade20k_baseline_lr0.00006_ablationNone/train.log"
echo "  tail -f experiments/logs/baseline_coco2017_lr0.00006_ablationNone/train.log"
echo ""
echo "检查训练进程:"
echo "  ps aux | grep train.py"
echo ""

