#!/bin/bash
# 在单个GPU上顺序训练COCO2017超参数实验

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# GPU设置（使用GPU 0）
export CUDA_VISIBLE_DEVICES=0

# 实验配置
EXP1_CONFIG="experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py"
EXP1_WORK_DIR="experiments/results/hyperparam_coco2017_lr0.00012_exp1"

EXP2_CONFIG="experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py"
EXP2_WORK_DIR="experiments/results/hyperparam_coco2017_lr0.00003_exp2"

# 检查checkpoint是否存在
check_checkpoint() {
    local checkpoint="$1/iter_80000.pth"
    if [ -f "$checkpoint" ]; then
        echo "找到checkpoint: $checkpoint"
        return 0
    else
        echo "未找到checkpoint: $checkpoint"
        return 1
    fi
}

# 训练单个实验
train_experiment() {
    local config=$1
    local work_dir=$2
    local exp_name=$3
    
    echo "============================================================"
    echo "开始训练: $exp_name"
    echo "配置文件: $config"
    echo "工作目录: $work_dir"
    echo "============================================================"
    
    # 创建工作目录
    mkdir -p "$work_dir"
    
    # 检查checkpoint
    if check_checkpoint "$work_dir"; then
        echo "从checkpoint恢复训练..."
        RESUME_ARG="--resume-from $work_dir/iter_80000.pth"
    else
        echo "从头开始训练..."
        RESUME_ARG=""
    fi
    
    # 启动训练（前台运行）
    python tools/train.py "$config" \
        --work-dir "$work_dir" \
        $RESUME_ARG \
        2>&1 | tee "$work_dir/train_stdout.log"
    
    echo ""
    echo "============================================================"
    echo "✅ $exp_name 训练完成"
    echo "============================================================"
}

# 主流程
echo "============================================================"
echo "COCO2017 超参数调整实验训练"
echo "GPU: 0 (单个GPU顺序训练)"
echo "============================================================"
echo ""

# 检查GPU状态
echo "检查GPU状态..."
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
echo ""

# 训练实验1
train_experiment "$EXP1_CONFIG" "$EXP1_WORK_DIR" "hyperparam_coco2017_lr0.00012_exp1"

echo ""
echo "等待5秒后开始第二个实验..."
sleep 5

# 训练实验2
train_experiment "$EXP2_CONFIG" "$EXP2_WORK_DIR" "hyperparam_coco2017_lr0.00003_exp2"

echo ""
echo "============================================================"
echo "✅ 所有COCO2017超参数实验训练完成"
echo "============================================================"
echo ""
echo "结果保存在:"
echo "  - $EXP1_WORK_DIR"
echo "  - $EXP2_WORK_DIR"
echo ""
echo "训练完成后，运行以下命令保存结果和生成图表:"
echo "  python save_all_hyperparam_results.py"
echo "============================================================"

