# 训练日志查看指南

## 当前状态

✅ **第一个实验的日志已设置**
- 实验名称: `hyperparam_ade20k_lr0.00012_exp1`
- 日志文件: `experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log`
- 当前迭代: ~2850/160000
- 准确率: ~37%

## 实时查看日志的方法

### 方法1: 使用Python脚本（推荐，自动格式化JSON）

```bash
# 实时查看日志（自动格式化JSON）
python view_training_log.py hyperparam_ade20k_lr0.00012_exp1 -f

# 查看最后20行
python view_training_log.py hyperparam_ade20k_lr0.00012_exp1

# 查看最后50行
python view_training_log.py hyperparam_ade20k_lr0.00012_exp1 -n 50
```

### 方法2: 使用Shell脚本

```bash
# 实时查看日志（自动格式化JSON）
./view_training_log_realtime.sh hyperparam_ade20k_lr0.00012_exp1
```

### 方法3: 直接使用tail命令

```bash
# 实时查看原始日志（JSON格式）
tail -f experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log

# 实时查看并格式化JSON
tail -f experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log | \
    python3 -c "
import sys, json
for line in sys.stdin:
    try:
        data = json.loads(line.strip())
        if 'iter' in data:
            print(f\"Iter [{data['iter']:6d}]  lr: {data.get('lr', 0):.6f}  loss: {data.get('loss', 0):.4f}  acc_seg: {data.get('decode.acc_seg', 0):.2f}%\")
        else:
            print(json.dumps(data, indent=2, ensure_ascii=False))
    except:
        print(line.strip())
"

# 查看最后20行
tail -n 20 experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log

# 查看最后50行并格式化
tail -n 50 experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log | \
    python3 -m json.tool
```

### 方法4: 使用并行训练脚本

```bash
# 查看日志（最后20行）
python train_hyperparam_parallel.py --mode logs --exp hyperparam_ade20k_lr0.00012_exp1

# 查看日志（最后50行）
python train_hyperparam_parallel.py --mode logs --exp hyperparam_ade20k_lr0.00012_exp1 --lines 50
```

## 提取关键信息

### 提取最新迭代和准确率

```bash
tail -1 experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log | \
    python3 -c "
import sys, json
data = json.load(sys.stdin)
print(f\"Iter: {data['iter']}, Acc: {data.get('decode.acc_seg', 0):.2f}%, Loss: {data['loss']:.4f}, LR: {data.get('lr', 0):.6f}\")
"
```

### 提取所有迭代的准确率趋势

```bash
cat experiments/results/hyperparam_ade20k_lr0.00012_exp1/training.log | \
    python3 -c "
import sys, json
for line in sys.stdin:
    try:
        data = json.loads(line.strip())
        if 'iter' in data and 'decode.acc_seg' in data:
            print(f\"{data['iter']},{data['decode.acc_seg']}\")
    except:
        pass
" > accuracy_trend.csv
```

## 日志文件位置

- **training.log**: `experiments/results/<实验名>/training.log`
  - 这是一个符号链接，指向实际的日志文件（通常是时间戳命名的.log.json文件）

## 为新实验设置日志

如果启动新实验，运行以下命令设置training.log：

```bash
python setup_training_log.py <实验名称>
```

例如：
```bash
python setup_training_log.py hyperparam_ade20k_lr0.00003_exp2
```

## 注意事项

1. **日志格式**: 当前日志是JSON格式，每行一个JSON对象
2. **实时查看**: 使用 `-f` 或 `tail -f` 可以实时跟踪日志更新
3. **格式化**: JSON格式的日志需要解析才能看到可读格式
4. **退出实时查看**: 按 `Ctrl+C` 退出实时跟踪

## 快速参考

```bash
# 最简单的方式 - 实时查看（推荐）
python view_training_log.py hyperparam_ade20k_lr0.00012_exp1 -f

# 或者使用shell脚本
./view_training_log_realtime.sh hyperparam_ade20k_lr0.00012_exp1
```

