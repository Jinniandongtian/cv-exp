#!/bin/bash
# 从最新checkpoint重启两个超参数调整实验

cd /root/autodl-tmp/SegNeXt
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# 实验1: hyperparam_ade20k_lr0.00012_exp1
EXP1_NAME="hyperparam_ade20k_lr0.00012_exp1"
EXP1_CONFIG="experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py"
EXP1_GPU=0

# 实验2: hyperparam_ade20k_lr0.00003_exp2
EXP2_NAME="hyperparam_ade20k_lr0.00003_exp2"
EXP2_CONFIG="experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py"
EXP2_GPU=1

# 查找最新checkpoint
find_latest_checkpoint() {
    local exp_name=$1
    local checkpoint=$(find experiments/results/$exp_name -name "iter_*.pth" -type f 2>/dev/null | sort -V | tail -1)
    echo "$checkpoint"
}

# 启动实验
start_experiment() {
    local exp_name=$1
    local config_file=$2
    local gpu_id=$3
    
    echo "============================================================"
    echo "启动实验: $exp_name (GPU $gpu_id)"
    echo "配置文件: $config_file"
    echo "============================================================"
    
    # 查找最新checkpoint
    latest_ckpt=$(find_latest_checkpoint $exp_name)
    
    if [ -n "$latest_ckpt" ] && [ -f "$latest_ckpt" ]; then
        echo "找到checkpoint: $latest_ckpt"
        echo "从checkpoint恢复训练..."
        CUDA_VISIBLE_DEVICES=$gpu_id python tools/train.py \
            $config_file \
            --work-dir experiments/results/$exp_name \
            --resume-from "$latest_ckpt" \
            > experiments/results/$exp_name/train_stdout.log 2>&1 &
    else
        echo "未找到checkpoint，从头开始训练..."
        CUDA_VISIBLE_DEVICES=$gpu_id python tools/train.py \
            $config_file \
            --work-dir experiments/results/$exp_name \
            > experiments/results/$exp_name/train_stdout.log 2>&1 &
    fi
    
    TRAIN_PID=$!
    echo "训练进程 PID: $TRAIN_PID"
    echo "日志文件: experiments/results/$exp_name/training.log"
    echo ""
}

# 启动实验1
start_experiment "$EXP1_NAME" "$EXP1_CONFIG" "$EXP1_GPU"

# 等待几秒
sleep 5

# 启动实验2
start_experiment "$EXP2_NAME" "$EXP2_CONFIG" "$EXP2_GPU"

echo "============================================================"
echo "两个实验已启动"
echo "============================================================"
echo ""
echo "查看实验1日志:"
echo "  tail -f experiments/results/$EXP1_NAME/training.log"
echo ""
echo "查看实验2日志:"
echo "  tail -f experiments/results/$EXP2_NAME/training.log"
echo ""
echo "查看GPU使用情况:"
echo "  watch -n 1 nvidia-smi"
echo ""

