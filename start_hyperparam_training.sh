#!/bin/bash
# 同时在两个GPU上启动两个超参数调整实验

cd /root/autodl-tmp/SegNeXt
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# 实验配置
EXP1_NAME="hyperparam_ade20k_lr0.00012_exp1"
EXP1_CONFIG="experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py"
EXP1_GPU=0

EXP2_NAME="hyperparam_ade20k_lr0.00003_exp2"
EXP2_CONFIG="experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py"
EXP2_GPU=1

# 检查实验是否已完成
check_completed() {
    local exp_name=$1
    if [ -f "experiments/results/${exp_name}/iter_160000.pth" ]; then
        return 0  # 已完成
    else
        return 1  # 未完成
    fi
}

# 启动实验1（如果未完成）
if ! check_completed "$EXP1_NAME"; then
    echo "============================================================"
    echo "启动实验1: $EXP1_NAME (GPU $EXP1_GPU)"
    echo "============================================================"
    CUDA_VISIBLE_DEVICES=$EXP1_GPU python tools/train.py \
        $EXP1_CONFIG \
        --work-dir experiments/results/$EXP1_NAME \
        > experiments/results/$EXP1_NAME/train_stdout.log 2>&1 &
    EXP1_PID=$!
    echo "实验1 PID: $EXP1_PID"
    echo "日志文件: experiments/results/$EXP1_NAME/training.log"
    echo "标准输出: experiments/results/$EXP1_NAME/train_stdout.log"
else
    echo "实验1已完成，跳过"
fi

# 等待几秒
sleep 5

# 启动实验2（如果未完成）
if ! check_completed "$EXP2_NAME"; then
    echo "============================================================"
    echo "启动实验2: $EXP2_NAME (GPU $EXP2_GPU)"
    echo "============================================================"
    CUDA_VISIBLE_DEVICES=$EXP2_GPU python tools/train.py \
        $EXP2_CONFIG \
        --work-dir experiments/results/$EXP2_NAME \
        > experiments/results/$EXP2_NAME/train_stdout.log 2>&1 &
    EXP2_PID=$!
    echo "实验2 PID: $EXP2_PID"
    echo "日志文件: experiments/results/$EXP2_NAME/training.log"
    echo "标准输出: experiments/results/$EXP2_NAME/train_stdout.log"
else
    echo "实验2已完成，跳过"
fi

echo ""
echo "============================================================"
echo "训练已启动"
echo "============================================================"
echo ""
echo "查看实验状态:"
echo "  python train_hyperparam_parallel.py --mode status"
echo ""
echo "查看实验1日志:"
echo "  tail -f experiments/results/$EXP1_NAME/training.log"
echo "  或: python train_hyperparam_parallel.py --mode logs --exp $EXP1_NAME"
echo ""
echo "查看实验2日志:"
echo "  tail -f experiments/results/$EXP2_NAME/training.log"
echo "  或: python train_hyperparam_parallel.py --mode logs --exp $EXP2_NAME"
echo ""
echo "查看GPU使用情况:"
echo "  watch -n 1 nvidia-smi"
echo ""

