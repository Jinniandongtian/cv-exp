#!/bin/bash
# 打包SegNeXt项目并准备下载

set -e

PROJECT_DIR="/root/autodl-tmp/SegNeXt"
PACKAGE_NAME="SegNeXt_$(date +%Y%m%d_%H%M%S)"
PACKAGE_DIR="/root/autodl-tmp/${PACKAGE_NAME}"
TAR_FILE="/root/autodl-tmp/${PACKAGE_NAME}.tar.gz"

echo "============================================================"
echo "打包SegNeXt项目"
echo "============================================================"
echo ""

# 创建临时目录
mkdir -p "$PACKAGE_DIR"

echo "1. 复制项目文件（排除大文件）..."
echo "   - 排除: *.pth (checkpoint文件)"
echo "   - 排除: __pycache__"
echo "   - 排除: .git (如果存在)"
echo "   - 排除: *.pyc"
echo ""

# 使用rsync复制，排除大文件和数据目录
rsync -av --progress \
    --exclude='*.pth' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    --exclude='.gitignore' \
    --exclude='*.log.json' \
    --exclude='nohup.out' \
    --exclude='data/' \
    --exclude='data/coco2017/' \
    --exclude='data/ade/' \
    --exclude='work_dirs/' \
    --exclude='.pytest_cache/' \
    --exclude='*.egg-info/' \
    "$PROJECT_DIR/" "$PACKAGE_DIR/"

echo ""
echo "2. 创建排除checkpoint的文件列表..."
find "$PROJECT_DIR" -name "*.pth" -type f > "${PACKAGE_DIR}/excluded_checkpoints.txt" 2>/dev/null || true
echo "   已记录 $(wc -l < ${PACKAGE_DIR}/excluded_checkpoints.txt) 个checkpoint文件"

echo ""
echo "3. 创建打包说明..."
cat > "${PACKAGE_DIR}/PACKAGE_INFO.txt" << EOF
SegNeXt项目打包信息
==================

打包时间: $(date)
打包目录: $PROJECT_DIR

包含内容:
- 源代码
- 配置文件
- 训练日志
- 评估结果
- 训练图表

排除内容:
- Checkpoint文件 (*.pth) - 文件太大，已单独列出在 excluded_checkpoints.txt
- 数据目录 (data/) - 包含COCO2017和ADE20K数据集，文件很大
- Python缓存文件
- Git历史记录
- work_dirs目录

如果需要下载checkpoint文件，请单独下载:
- results/*/checkpoints/*.pth
- experiments/results/*/*.pth

文件大小信息:
EOF

du -sh "$PACKAGE_DIR" >> "${PACKAGE_DIR}/PACKAGE_INFO.txt" 2>/dev/null || echo "无法计算大小" >> "${PACKAGE_DIR}/PACKAGE_INFO.txt"

echo ""
echo "4. 创建压缩包..."
cd /root/autodl-tmp
tar -czf "$TAR_FILE" "$PACKAGE_NAME"

PACKAGE_SIZE=$(du -sh "$TAR_FILE" | cut -f1)
echo ""
echo "============================================================"
echo "✅ 打包完成！"
echo "============================================================"
echo ""
echo "压缩包位置: $TAR_FILE"
echo "压缩包大小: $PACKAGE_SIZE"
echo ""
echo "下载方法:"
echo "1. 使用SCP下载（在本地终端运行）:"
echo "   scp root@<服务器IP>:${TAR_FILE} ."
echo ""
echo "2. 使用SFTP下载:"
echo "   sftp root@<服务器IP>"
echo "   get ${TAR_FILE}"
echo ""
echo "3. 如果使用AutoDL，可以在Web界面直接下载"
echo ""
echo "============================================================"

