#!/bin/bash
# 打包SegNeXt项目（包含checkpoint文件）

set -e

PROJECT_DIR="/root/autodl-tmp/SegNeXt"
PACKAGE_NAME="SegNeXt_with_checkpoints_$(date +%Y%m%d_%H%M%S)"
PACKAGE_DIR="/root/autodl-tmp/${PACKAGE_NAME}"
TAR_FILE="/root/autodl-tmp/${PACKAGE_NAME}.tar.gz"

echo "============================================================"
echo "打包SegNeXt项目（包含checkpoint）"
echo "============================================================"
echo ""
echo "⚠️  警告: 包含所有checkpoint文件，压缩包会非常大！"
echo ""

# 检查磁盘空间
AVAILABLE_SPACE=$(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')
echo "可用磁盘空间: $AVAILABLE_SPACE"
echo ""

read -p "确认继续？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 1
fi

# 创建临时目录
mkdir -p "$PACKAGE_DIR"

echo ""
echo "1. 复制所有项目文件..."
rsync -av --progress \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    --exclude='.gitignore' \
    "$PROJECT_DIR/" "$PACKAGE_DIR/"

echo ""
echo "2. 创建打包信息..."
cat > "${PACKAGE_DIR}/PACKAGE_INFO.txt" << EOF
SegNeXt项目打包信息（包含checkpoint）
====================================

打包时间: $(date)
打包目录: $PROJECT_DIR

包含内容:
- 源代码
- 配置文件
- 训练日志
- 评估结果
- 训练图表
- Checkpoint文件 (*.pth)

文件大小信息:
EOF

du -sh "$PACKAGE_DIR" >> "${PACKAGE_DIR}/PACKAGE_INFO.txt" 2>/dev/null || echo "无法计算大小" >> "${PACKAGE_DIR}/PACKAGE_INFO.txt"

echo ""
echo "3. 创建压缩包（这可能需要较长时间）..."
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

