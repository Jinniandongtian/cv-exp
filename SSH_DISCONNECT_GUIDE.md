# SSH断开连接后训练继续运行指南

## 当前状态

✅ **训练已使用 `nohup` 启动，理论上可以在SSH断开后继续运行**

从进程信息来看：
- 进程 PID: 4991
- 父进程 (PPID): 1 (init进程) - ✅ 这是好迹象，说明进程已脱离shell
- TTY: ? (无终端) - ✅ 说明是后台进程
- 进程状态: Sl (睡眠，可中断) - ✅ 正常

## 确认训练会继续运行

### 方法1: 使用 nohup（当前使用的方法）

我们使用的启动脚本已经包含了 `nohup`，这应该能让训练在SSH断开后继续运行。

**验证方法：**
```bash
# 检查进程是否还在运行
ps aux | grep hyperparam_coco2017_lr0.00003_exp2 | grep -v grep

# 检查日志是否还在更新
tail -f experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log
```

### 方法2: 使用 screen（推荐，更可靠）

如果担心 `nohup` 不够可靠，可以使用 `screen`：

```bash
# 安装screen（如果未安装）
# apt-get install screen  # Ubuntu/Debian
# yum install screen      # CentOS/RHEL

# 创建一个screen会话
screen -S coco2017_exp2

# 在screen中启动训练
cd /root/autodl-tmp/SegNeXt
source /root/miniconda3/etc/profile.d/conda.sh
conda activate segnext
export CUDA_VISIBLE_DEVICES=0
python tools/train.py experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py \
    --work-dir experiments/results/hyperparam_coco2017_lr0.00003_exp2 \
    > experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log 2>&1

# 断开screen: 按 Ctrl+A，然后按 D
# 重新连接: screen -r coco2017_exp2
# 查看所有screen: screen -ls
```

### 方法3: 使用 tmux（另一个选择）

```bash
# 安装tmux（如果未安装）
# apt-get install tmux  # Ubuntu/Debian
# yum install tmux      # CentOS/RHEL

# 创建一个tmux会话
tmux new -s coco2017_exp2

# 在tmux中启动训练（同上）

# 断开tmux: 按 Ctrl+B，然后按 D
# 重新连接: tmux attach -t coco2017_exp2
# 查看所有tmux: tmux ls
```

## 当前训练状态检查

### 快速检查命令

```bash
# 检查训练进程
./check_training_status.sh hyperparam_coco2017_lr0.00003_exp2

# 查看实时日志
tail -f experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log

# 或使用格式化查看
python view_training_log.py hyperparam_coco2017_lr0.00003_exp2 -f
```

## 断开SSH连接后的验证步骤

1. **断开SSH连接**

2. **重新连接SSH后，立即检查：**
```bash
# 检查进程是否还在运行
ps aux | grep hyperparam_coco2017_lr0.00003_exp2 | grep -v grep

# 检查日志文件的最后修改时间
ls -lht experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log | head -1

# 查看最新日志
tail -20 experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log
```

3. **如果进程还在运行，说明成功！**
   - 日志文件应该持续更新
   - checkpoint文件应该定期创建
   - GPU使用率应该持续较高

4. **如果进程停止了，可能的原因：**
   - 服务器重启
   - GPU内存不足
   - 训练出错
   - 需要检查错误日志

## 确保训练持续运行的额外建议

### 1. 使用 systemd 服务（最可靠）

创建systemd服务文件可以确保训练在系统重启后也能自动恢复。

### 2. 定期检查checkpoint

训练脚本已经配置为每6000次迭代保存一次checkpoint，所以即使进程意外终止，也可以从最近的checkpoint恢复。

### 3. 监控训练进度

可以设置一个cron job定期检查训练状态并发送通知。

## 查看实时训练日志

### 方法1: 使用Python脚本（推荐）

```bash
python view_training_log.py hyperparam_coco2017_lr0.00003_exp2 -f
```

### 方法2: 使用Shell脚本

```bash
./view_training_log_realtime.sh hyperparam_coco2017_lr0.00003_exp2
```

### 方法3: 直接使用tail

```bash
tail -f experiments/results/hyperparam_coco2017_lr0.00003_exp2/train_stdout.log
```

### 方法4: 查看最后N行

```bash
# 查看最后20行
python view_training_log.py hyperparam_coco2017_lr0.00003_exp2

# 查看最后50行
python view_training_log.py hyperparam_coco2017_lr0.00003_exp2 -n 50
```

## 注意事项

1. **nohup 的限制：**
   - 如果系统重启，nohup启动的进程不会自动恢复
   - 如果进程收到SIGKILL信号，会被终止
   - 如果遇到严重错误，进程可能会退出

2. **推荐的实践：**
   - 使用 `screen` 或 `tmux` 更可靠
   - 定期检查训练状态
   - 确保checkpoint定期保存
   - 监控GPU使用情况

3. **如果训练意外停止：**
   - 检查日志文件中的错误信息
   - 从最近的checkpoint恢复训练
   - 使用 `--resume-from` 参数继续训练

## 从checkpoint恢复训练

如果训练意外停止，可以从checkpoint恢复：

```bash
# 找到最新的checkpoint
LATEST_CKPT=$(find experiments/results/hyperparam_coco2017_lr0.00003_exp2 -name "iter_*.pth" -type f | sort -V | tail -1)

# 恢复训练
python tools/train.py experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py \
    --work-dir experiments/results/hyperparam_coco2017_lr0.00003_exp2 \
    --resume-from "$LATEST_CKPT"
```


