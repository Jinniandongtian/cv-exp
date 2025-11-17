#!/bin/bash
# 运行COCO2017第二个实验的评估

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 激活conda环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext

# GPU设置
export CUDA_VISIBLE_DEVICES=0

EXP_NAME="hyperparam_coco2017_lr0.00003_exp2"
CONFIG_FILE="experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py"
CHECKPOINT="results/${EXP_NAME}/checkpoints/iter_160000.pth"
EVAL_DIR="results/${EXP_NAME}/evaluation"
EVAL_LOG="${EVAL_DIR}/eval.log"

echo "============================================================"
echo "运行评估: ${EXP_NAME}"
echo "============================================================"
echo "配置文件: ${CONFIG_FILE}"
echo "Checkpoint: ${CHECKPOINT}"
echo "日志文件: ${EVAL_LOG}"
echo "============================================================"
echo ""

# 确保评估目录存在
mkdir -p "${EVAL_DIR}"

# 运行评估
echo "开始评估..."
python tools/test.py \
    "${CONFIG_FILE}" \
    "${CHECKPOINT}" \
    --eval mIoU \
    > "${EVAL_LOG}" 2>&1

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 评估完成"
    echo "   日志文件: ${EVAL_LOG}"
    echo ""
    echo "评估结果:"
    grep -A 5 "Summary" "${EVAL_LOG}" | tail -6
else
    echo ""
    echo "❌ 评估失败，请查看日志: ${EVAL_LOG}"
    exit 1
fi

echo ""
echo "============================================================"



