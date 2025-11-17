# 超参数调整实验训练指南

## 当前状态

### 正在运行的实验
- **实验1**: `hyperparam_ade20k_lr0.00012_exp1` (GPU 0) - 正在运行
  - 当前迭代: ~1650/160000
  - 准确率: ~31%
  - 日志文件: `experiments/results/hyperparam_ade20k_lr0.00012_exp1/20251106_193906.log.json`

### GPU状态
- GPU 0: 使用中 (实验1)
- GPU 1: 空闲

## 快速命令

### 1. 查看实验状态
```bash
python train_hyperparam_parallel.py --mode status
```

### 2. 查看实验日志
```bash
# 查看实验1的日志（最后20行）
python train_hyperparam_parallel.py --mode logs --exp hyperparam_ade20k_lr0.00012_exp1

# 查看实验1的日志（最后50行）
python train_hyperparam_parallel.py --mode logs --exp hyperparam_ade20k_lr0.00012_exp1 --lines 50

# 实时查看实验1的日志
tail -f experiments/results/hyperparam_ade20k_lr0.00012_exp1/20251106_193906.log.json | python -m json.tool
```

### 3. 启动第二个实验（在GPU 1上）
```bash
# 方法1: 使用启动脚本
./start_hyperparam_training.sh

# 方法2: 手动启动
CUDA_VISIBLE_DEVICES=1 python tools/train.py \
    experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py \
    --work-dir experiments/results/hyperparam_ade20k_lr0.00003_exp2
```

### 4. 查看GPU使用情况
```bash
# 实时监控GPU
watch -n 1 nvidia-smi

# 或使用
nvidia-smi
```

## 实验列表

### ADE20K数据集
1. **实验1**: `hyperparam_ade20k_lr0.00012_exp1` (GPU 0)
   - 学习率: 0.00012
   - 配置文件: `experiments/configs/hyperparam_ade20k_lr0.00012_exp1.py`

2. **实验2**: `hyperparam_ade20k_lr0.00003_exp2` (GPU 1)
   - 学习率: 0.00003
   - 配置文件: `experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py`

### COCO2017数据集
3. **实验1**: `hyperparam_coco2017_lr0.00012_exp1` (GPU 0)
   - 学习率: 0.00012
   - 配置文件: `experiments/configs/hyperparam_coco2017_lr0.00012_exp1.py`

4. **实验2**: `hyperparam_coco2017_lr0.00003_exp2` (GPU 1)
   - 学习率: 0.00003
   - 配置文件: `experiments/configs/hyperparam_coco2017_lr0.00003_exp2.py`

## 训练流程

### 阶段1: 同时训练两个ADE20K实验
1. 实验1已在GPU 0上运行
2. 启动实验2在GPU 1上：
   ```bash
   CUDA_VISIBLE_DEVICES=1 python tools/train.py \
       experiments/configs/hyperparam_ade20k_lr0.00003_exp2.py \
       --work-dir experiments/results/hyperparam_ade20k_lr0.00003_exp2
   ```

### 阶段2: 训练完成后，启动COCO2017实验
当ADE20K的两个实验完成后，再启动COCO2017的两个实验。

## 查看实时训练进度

### JSON格式日志解析
```bash
# 实时查看并格式化JSON日志
tail -f experiments/results/hyperparam_ade20k_lr0.00012_exp1/20251106_193906.log.json | \
    python -c "import sys, json; [print(json.dumps(json.loads(line), indent=2, ensure_ascii=False)) for line in sys.stdin]"
```

### 提取关键指标
```bash
# 提取最新迭代和准确率
tail -1 experiments/results/hyperparam_ade20k_lr0.00012_exp1/20251106_193906.log.json | \
    python -c "import sys, json; d=json.load(sys.stdin); print(f\"Iter: {d['iter']}, Acc: {d.get('decode.acc_seg', 0):.2f}%, Loss: {d['loss']:.4f}\")"
```

## 训练完成后

当所有实验训练完成后，运行以下命令保存结果和生成图表：

```bash
# 保存实验结果
python save_hyperparam_results.py

# 生成训练图表
python generate_hyperparam_plots.py
```

## 注意事项

1. **不要同时运行超过2个实验**（每个GPU一个）
2. **检查GPU内存使用情况**，确保有足够空间
3. **定期查看日志**，确保训练正常进行
4. **实验完成后会自动保存checkpoint**在 `experiments/results/<实验名>/iter_160000.pth`

## 故障排查

### 如果训练中断
```bash
# 检查进程
ps aux | grep train.py

# 检查GPU状态
nvidia-smi

# 查看最新日志
python train_hyperparam_parallel.py --mode logs --exp <实验名>
```

### 如果GPU内存不足
- 减少batch size（在配置文件中修改 `samples_per_gpu`）
- 等待其他实验完成后再启动

