#!/bin/bash
# 清理磁盘空间脚本

echo "============================================================"
echo "清理磁盘空间"
echo "============================================================"
echo ""

# 显示当前磁盘使用情况
echo "1. 当前磁盘使用情况:"
df -h /root/autodl-tmp
echo ""

# 清理选项
echo "2. 可清理的内容:"
echo "   - 打包临时文件 (SegNeXt_*)"
echo "   - Python缓存 (__pycache__)"
echo "   - 临时日志文件"
echo ""

read -p "是否清理打包临时文件？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理打包临时文件..."
    rm -rf /root/autodl-tmp/SegNeXt_*
    echo "✅ 已清理"
fi

read -p "是否清理Python缓存文件？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理Python缓存..."
    find /root/autodl-tmp/SegNeXt -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
    find /root/autodl-tmp/SegNeXt -type f -name "*.pyc" -delete 2>/dev/null
    echo "✅ 已清理"
fi

read -p "是否清理临时日志文件？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理临时日志..."
    find /root/autodl-tmp/SegNeXt -name "*.log.json" -type f -delete 2>/dev/null
    find /root/autodl-tmp/SegNeXt -name "nohup.out" -type f -delete 2>/dev/null
    echo "✅ 已清理"
fi

echo ""
echo "============================================================"
echo "清理完成后的磁盘使用情况:"
df -h /root/autodl-tmp
echo "============================================================"

