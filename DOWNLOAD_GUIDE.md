# SegNeXt项目打包和下载指南

## 项目大小信息

- **总大小**: 约28GB
- **Checkpoint文件**: 约4.4GB（14个.pth文件）
- **代码和日志**: 约23.6GB

## 打包方案

### 方案1: 不包含checkpoint（推荐）

**优点**: 压缩包较小，下载快速  
**缺点**: 不包含训练好的模型权重

```bash
# 运行打包脚本
cd /root/autodl-tmp/SegNeXt
./package_and_download.sh
```

**包含内容**:
- ✅ 源代码
- ✅ 配置文件
- ✅ 训练日志
- ✅ 评估结果
- ✅ 训练图表
- ❌ Checkpoint文件（*.pth）

### 方案2: 包含checkpoint（完整版）

**优点**: 包含所有文件，可以直接使用训练好的模型  
**缺点**: 压缩包很大（约20-25GB），下载时间长

```bash
# 运行完整打包脚本
cd /root/autodl-tmp/SegNeXt
./package_with_checkpoints.sh
```

## 下载方法

### 方法1: 使用SCP（推荐）

在**本地终端**运行：

```bash
# 下载不包含checkpoint的版本
scp root@<服务器IP>:/root/autodl-tmp/SegNeXt_*.tar.gz ./

# 下载包含checkpoint的版本
scp root@<服务器IP>:/root/autodl-tmp/SegNeXt_with_checkpoints_*.tar.gz ./
```

**如果使用AutoDL**:
1. 在AutoDL控制台找到服务器的IP地址和端口
2. 使用以下命令（替换IP和端口）:
```bash
scp -P <端口> root@<服务器IP>:/root/autodl-tmp/SegNeXt_*.tar.gz ./
```

### 方法2: 使用SFTP

```bash
# 连接到服务器
sftp -P <端口> root@<服务器IP>

# 进入目录
cd /root/autodl-tmp

# 列出文件
ls -lh SegNeXt_*.tar.gz

# 下载文件
get SegNeXt_*.tar.gz

# 退出
exit
```

### 方法3: AutoDL Web界面下载

1. 登录AutoDL控制台
2. 进入"文件"或"Jupyter"界面
3. 导航到 `/root/autodl-tmp/` 目录
4. 找到 `SegNeXt_*.tar.gz` 文件
5. 点击下载

### 方法4: 使用rsync（支持断点续传）

```bash
# 在本地终端运行
rsync -avz --progress -e "ssh -p <端口>" \
    root@<服务器IP>:/root/autodl-tmp/SegNeXt_*.tar.gz ./
```

## 单独下载Checkpoint文件

如果只需要下载特定的checkpoint文件：

```bash
# 下载单个checkpoint
scp root@<服务器IP>:/root/autodl-tmp/SegNeXt/results/*/checkpoints/iter_160000.pth ./

# 下载所有checkpoint（在服务器上打包）
cd /root/autodl-tmp/SegNeXt
tar -czf checkpoints_only.tar.gz results/*/checkpoints/*.pth experiments/results/*/*.pth

# 然后下载
scp root@<服务器IP>:/root/autodl-tmp/SegNeXt/checkpoints_only.tar.gz ./
```

## 解压

下载完成后，在本地解压：

```bash
# 解压
tar -xzf SegNeXt_*.tar.gz

# 查看内容
cd SegNeXt_*
ls -lh
```

## 注意事项

1. **网络速度**: 如果网络较慢，建议使用不包含checkpoint的版本
2. **磁盘空间**: 确保本地有足够的磁盘空间（至少50GB）
3. **下载时间**: 完整版可能需要数小时，建议使用支持断点续传的方法
4. **Checkpoint用途**: 
   - 如果需要继续训练或评估，需要下载checkpoint
   - 如果只需要代码和结果，可以不下载checkpoint

## 快速开始

### 1. 打包（不包含checkpoint）

```bash
cd /root/autodl-tmp/SegNeXt
./package_and_download.sh
```

### 2. 查看打包文件

```bash
ls -lh /root/autodl-tmp/SegNeXt_*.tar.gz
```

### 3. 下载到本地

```bash
# 在本地终端运行（替换IP和端口）
scp -P <端口> root@<服务器IP>:/root/autodl-tmp/SegNeXt_*.tar.gz ./
```

### 4. 解压

```bash
tar -xzf SegNeXt_*.tar.gz
```

## 文件结构说明

打包后的文件结构：
```
SegNeXt_YYYYMMDD_HHMMSS/
├── mmseg/              # 源代码
├── tools/              # 工具脚本
├── configs/            # 配置文件
├── experiments/        # 实验配置和结果
├── results/            # 最终结果（不包含checkpoint）
├── data/               # 数据目录（如果包含）
├── pretrained/         # 预训练模型
├── requirements.txt    # 依赖
├── README.md          # 说明文档
├── PACKAGE_INFO.txt   # 打包信息
└── excluded_checkpoints.txt  # 排除的checkpoint列表
```

## 问题排查

### 问题1: 下载速度慢
- 使用rsync支持断点续传
- 使用不包含checkpoint的版本
- 检查网络连接

### 问题2: 磁盘空间不足
- 清理临时文件
- 使用不包含checkpoint的版本
- 分批下载

### 问题3: 权限问题
```bash
# 确保文件权限正确
chmod 644 /root/autodl-tmp/SegNeXt_*.tar.gz
```

## 联系支持

如果遇到问题，请检查：
1. 服务器磁盘空间是否充足
2. 网络连接是否正常
3. 文件权限是否正确

