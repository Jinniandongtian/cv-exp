#!/bin/bash
# 重新运行baseline实验的评估

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# GPU设置
export CUDA_VISIBLE_DEVICES=0

echo "============================================================"
echo "重新运行Baseline实验评估"
echo "============================================================"
echo ""

# 评估函数
run_evaluation() {
    local exp_name=$1
    local config_file=$2
    local checkpoint=$3
    
    echo "============================================================"
    echo "评估实验: $exp_name"
    echo "配置文件: $config_file"
    echo "Checkpoint: $checkpoint"
    echo "============================================================"
    
    # 创建评估目录
    eval_dir="results/${exp_name}/evaluation"
    mkdir -p "$eval_dir"
    
    # 评估日志文件
    eval_log="${eval_dir}/eval.log"
    
    # 运行评估
    echo "开始评估..."
    echo "日志将保存到: $eval_log"
    echo ""
    
    python tools/test.py \
        "$config_file" \
        "$checkpoint" \
        --eval mIoU \
        --eval-options "imgfile_prefix=${eval_dir}/results" \
        > "$eval_log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "✅ 评估完成: $exp_name"
        echo "   日志文件: $eval_log"
    else
        echo "❌ 评估失败: $exp_name"
        echo "   请查看日志: $eval_log"
        return 1
    fi
    echo ""
}

# 1. ADE20K Baseline
run_evaluation \
    "ade20k_baseline_lr0.00006_ablationNone" \
    "experiments/configs/baseline_ade20k_lr0.00006.py" \
    "results/ade20k_baseline_lr0.00006_ablationNone/checkpoints/iter_160000.pth"

# 2. COCO2017 Baseline
run_evaluation \
    "baseline_coco2017_lr0.00006_ablationNone" \
    "experiments/configs/baseline_coco2017_lr0.00006.py" \
    "results/baseline_coco2017_lr0.00006_ablationNone/checkpoints/iter_160000.pth"

echo "============================================================"
echo "✅ 所有Baseline实验评估完成"
echo "============================================================"

