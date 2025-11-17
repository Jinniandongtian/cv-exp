# Copyright (c) OpenMMLab. All rights reserved.
import os
import random
import warnings

import mmcv
import numpy as np
import torch
import torch.distributed as dist
try:
    from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner,
                             build_runner, get_dist_info)
except ImportError:
    from mmcv_compat import get_dist_info
    try:
        # Try mmengine (mmcv 2.x+)
        from mmengine.runner import Runner
        from mmengine.runner import IterBasedTrainLoop
        from mmengine.runner import EpochBasedTrainLoop
        try:
            from mmengine.registry import HOOKS
        except ImportError:
            HOOKS = None
        EpochBasedRunner = None  # Not available in mmengine, use Runner instead
        DistSamplerSeedHook = None  # Not available in mmengine
        
        def build_runner(cfg, default_args=None):
            if default_args is None:
                default_args = {}
            # Convert Config to dict if needed
            if hasattr(cfg, '_cfg_dict'):
                cfg = cfg._cfg_dict
            elif not isinstance(cfg, dict):
                try:
                    cfg = dict(cfg.items()) if hasattr(cfg, 'items') else cfg
                except:
                    pass
            runner_type = cfg.get('type', 'IterBasedRunner')
            max_iters = cfg.get('max_iters', None)
            
            # Create runner with train_loop
            if runner_type == 'IterBasedRunner':
                if max_iters is not None:
                    default_args['max_iters'] = max_iters
                # Use Runner with IterBasedTrainLoop
                runner = Runner(**default_args)
                # Set train_loop
                runner.train_loop = IterBasedTrainLoop(max_iters=max_iters) if max_iters else IterBasedTrainLoop()
                return runner
            elif runner_type == 'EpochBasedRunner':
                # Use Runner with EpochBasedTrainLoop
                runner = Runner(**default_args)
                max_epochs = cfg.get('max_epochs', None)
                if max_epochs:
                    runner.train_loop = EpochBasedTrainLoop(max_epochs=max_epochs)
                else:
                    runner.train_loop = EpochBasedTrainLoop()
                return runner
            else:
                raise ValueError(f"Unsupported runner type: {runner_type}")
    except ImportError:
        HOOKS = None
        EpochBasedRunner = None
        # Final fallback: create a minimal runner wrapper
        print("Warning: Creating minimal runner wrapper", flush=True)
        class MinimalIterBasedRunner:
            def __init__(self, model=None, optimizer=None, work_dir=None, logger=None, meta=None, max_iters=None, **kwargs):
                self.model = model
                self.optimizer = optimizer
                self.work_dir = work_dir
                self.logger = logger
                self.meta = meta
                self.max_iters = max_iters
                self.hooks = []
            
            def register_training_hooks(self, lr_config, optimizer_config, checkpoint_config, log_config, momentum_config=None):
                # Minimal implementation - hooks would need to be implemented properly
                pass
            
            def register_hook(self, hook, priority='NORMAL'):
                self.hooks.append(hook)
            
            def resume(self, checkpoint):
                """Resume training from checkpoint."""
                import torch
                if self.logger:
                    self.logger.info(f'Resuming from checkpoint: {checkpoint}')
                checkpoint_data = torch.load(checkpoint, map_location='cpu')
                if 'state_dict' in checkpoint_data:
                    state_dict = checkpoint_data['state_dict']
                    # Try to load with strict=False first to handle key mismatches
                    try:
                        self.model.load_state_dict(state_dict, strict=False)
                        if self.logger:
                            self.logger.info('Successfully loaded checkpoint with strict=False')
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f'Failed to load with strict=False: {e}, trying strict=True')
                        self.model.load_state_dict(state_dict, strict=True)
                if 'optimizer' in checkpoint_data and self.optimizer:
                    try:
                        self.optimizer.load_state_dict(checkpoint_data['optimizer'])
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f'Failed to load optimizer state: {e}')
                if 'iter' in checkpoint_data:
                    self.iter = checkpoint_data['iter']
                if 'epoch' in checkpoint_data:
                    self.epoch = checkpoint_data['epoch']
            
            def run(self, data_loaders, workflow):
                raise NotImplementedError("MinimalIterBasedRunner.run not implemented. Please install mmcv or mmengine.")
        
        def build_runner(cfg, default_args=None):
            if default_args is None:
                default_args = {}
            if hasattr(cfg, '_cfg_dict'):
                cfg = cfg._cfg_dict
            elif not isinstance(cfg, dict):
                try:
                    cfg = dict(cfg.items()) if hasattr(cfg, 'items') else cfg
                except:
                    pass
            runner_type = cfg.get('type', 'IterBasedRunner')
            if runner_type == 'IterBasedRunner':
                max_iters = cfg.get('max_iters', None)
                if max_iters is not None:
                    default_args['max_iters'] = max_iters
                return MinimalIterBasedRunner(**default_args)
            else:
                raise ValueError(f"Unsupported runner type: {runner_type}")
        DistSamplerSeedHook = None
from mmengine.registry import build_from_cfg

from mmseg import digit_version
from mmseg.core import DistEvalHook, EvalHook, build_optimizer
from mmseg.datasets import build_dataloader, build_dataset
from mmseg.utils import (build_ddp, build_dp, find_latest_checkpoint,
                         get_root_logger, get_device)


def init_random_seed(seed=None, device='cuda'):
    """Initialize random seed.

    If the seed is not set, the seed will be automatically randomized,
    and then broadcast to all processes to prevent some potential bugs.
    Args:
        seed (int, Optional): The seed. Default to None.
        device (str): The device where the seed will be put on.
            Default to 'cuda'.
    Returns:
        int: Seed to be used.
    """
    if seed is not None:
        return seed

    # Make sure all ranks share the same random seed to prevent
    # some potential bugs. Please refer to
    # https://github.com/open-mmlab/mmdetection/issues/6339
    rank, world_size = get_dist_info()
    seed = np.random.randint(2**31)
    if world_size == 1:
        return seed

    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)
    dist.broadcast(random_num, src=0)
    return random_num.item()


def set_random_seed(seed, deterministic=False):
    """Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_segmentor(model,
                    dataset,
                    cfg,
                    distributed=False,
                    validate=False,
                    timestamp=None,
                    meta=None):
    """Launch segmentor training."""
    import sys
    print("DEBUG: train_segmentor function called", flush=True)
    sys.stdout.flush()
    logger = get_root_logger(cfg.log_level)
    print("DEBUG: After get_root_logger", flush=True)
    sys.stdout.flush()
    try:
        logger.info("="*80)
        logger.info("train_segmentor function called")
        logger.info(f"Model type: {type(model)}")
        logger.info(f"Dataset type: {type(dataset)}")
        logger.info(f"Distributed: {distributed}")
        logger.info(f"Validate: {validate}")
        logger.info("="*80)
        print("DEBUG: After logger.info in train_segmentor", flush=True)
        sys.stdout.flush()
    except Exception as e:
        print(f"DEBUG: Exception in logger.info: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        raise

    # prepare data loaders
    print("DEBUG: Preparing data loaders", flush=True)
    sys.stdout.flush()
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    print(f"DEBUG: Dataset list length: {len(dataset)}", flush=True)
    sys.stdout.flush()
    # The default loader config
    loader_cfg = dict(
        # cfg.gpus will be ignored if distributed
        num_gpus=len(cfg.gpu_ids),
        dist=distributed,
        seed=cfg.get('seed', None),
        drop_last=True)
    # The overall dataloader settings
    loader_cfg.update({
        k: v
        for k, v in cfg.data.items() if k not in [
            'train', 'val', 'test', 'train_dataloader', 'val_dataloader',
            'test_dataloader'
        ]
    })

    # The specific dataloader settings
    train_loader_cfg = {**loader_cfg, **cfg.data.get('train_dataloader', {})}
    print("DEBUG: About to build_dataloader", flush=True)
    sys.stdout.flush()
    data_loaders = [build_dataloader(ds, **train_loader_cfg) for ds in dataset]
    print(f"DEBUG: After build_dataloader, data_loaders length: {len(data_loaders)}", flush=True)
    sys.stdout.flush()

    # put model on devices
    print("DEBUG: About to put model on devices", flush=True)
    sys.stdout.flush()
    cfg.device = get_device()
    if cfg.device is None or cfg.device == '':
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif cfg.device == 'cpu' and torch.cuda.is_available():
        cfg.device = 'cuda'  # Prefer CUDA if available
    print("DEBUG: Device:", cfg.device, flush=True)
    sys.stdout.flush()
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # DDP wrapper
        model = build_ddp(
            model,
            cfg.device,
            device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
    else:
        if not torch.cuda.is_available():
            assert digit_version(mmcv.__version__) >= digit_version('1.4.4'), \
                'Please use MMCV >= 1.4.4 for CPU training!'
        print("DEBUG: Building DP model", flush=True)
        sys.stdout.flush()
        # Convert SyncBN to BN for non-distributed training
        if not distributed:
            def sync_bn_to_bn(module):
                """Convert SyncBN to BN recursively."""
                from torch.nn import BatchNorm2d
                for child_name, child in module.named_children():
                    if isinstance(child, torch.nn.SyncBatchNorm):
                        bn = BatchNorm2d(child.num_features, child.eps, child.momentum, 
                                        child.affine, child.track_running_stats)
                        bn.weight.data.copy_(child.weight.data)
                        bn.bias.data.copy_(child.bias.data)
                        bn.running_mean.data.copy_(child.running_mean.data)
                        bn.running_var.data.copy_(child.running_var.data)
                        setattr(module, child_name, bn)
                    else:
                        sync_bn_to_bn(child)
                return module
            try:
                model = sync_bn_to_bn(model)
            except Exception as e:
                print(f"Warning: Failed to convert SyncBN to BN: {e}", flush=True)
        model = build_dp(model, cfg.device, device_ids=cfg.gpu_ids)
        print("DEBUG: After build_dp", flush=True)
        sys.stdout.flush()

    # build runner
    print("DEBUG: About to build_optimizer", flush=True)
    sys.stdout.flush()
    optimizer = build_optimizer(model, cfg.optimizer)
    print("DEBUG: After build_optimizer", flush=True)
    sys.stdout.flush()

    print("DEBUG: About to check runner config", flush=True)
    sys.stdout.flush()
    if cfg.get('runner') is None:
        cfg.runner = {'type': 'IterBasedRunner', 'max_iters': cfg.total_iters}
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)

    print("DEBUG: About to build_runner", flush=True)
    sys.stdout.flush()
    runner = build_runner(
        cfg.runner,
        default_args=dict(
            model=model,
            optimizer=optimizer,
            work_dir=cfg.work_dir,
            logger=logger,
            meta=meta))
    print(f"DEBUG: After build_runner, runner type: {type(runner)}", flush=True)
    sys.stdout.flush()

    # register hooks
    print("DEBUG: About to register_training_hooks", flush=True)
    sys.stdout.flush()
    runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config,
                                   cfg.checkpoint_config, cfg.log_config,
                                   cfg.get('momentum_config', None))
    print("DEBUG: After register_training_hooks", flush=True)
    sys.stdout.flush()
    if distributed:
        # when distributed training by epoch, using`DistSamplerSeedHook` to set
        # the different seed to distributed sampler for each epoch, it will
        # shuffle dataset at each epoch and avoid overfitting.
        if isinstance(runner, EpochBasedRunner) and DistSamplerSeedHook is not None:
            runner.register_hook(DistSamplerSeedHook())

    # an ugly walkaround to make the .log and .log.json filenames the same
    runner.timestamp = timestamp
    
    # 注册自定义文本日志hook，直接输出到training.log
    from datetime import datetime
    import os.path as osp
    training_log_file = osp.join(cfg.work_dir, 'training.log')
    
    class CustomTextLogHook:
        """自定义文本日志Hook，输出格式化的训练日志到training.log"""
        def __init__(self, log_file, max_iters=160000, interval=50):
            self.log_file = log_file
            self.max_iters = max_iters
            self.interval = interval
            self.priority = 'NORMAL'
            self.last_iter = -1
        
        def after_iter(self, runner):
            """在每个迭代后调用"""
            # 只在指定间隔时记录
            if runner.iter % self.interval != 0:
                return
            
            # 避免重复记录
            if runner.iter == self.last_iter:
                return
            self.last_iter = runner.iter
            
            # 获取日志缓冲区 - 尝试多种方式
            log_dict = {}
            if hasattr(runner, 'log_buffer'):
                if hasattr(runner.log_buffer, 'output'):
                    log_dict = runner.log_buffer.output
                elif hasattr(runner.log_buffer, 'history'):
                    # 尝试从history获取
                    if runner.log_buffer.history:
                        log_dict = runner.log_buffer.history[-1] if isinstance(runner.log_buffer.history, list) else {}
            
            # 如果log_dict为空，尝试从runner的属性获取
            if not log_dict:
                # 尝试直接从runner获取
                for key in ['lr', 'loss', 'decode.loss_ce', 'decode.acc_seg', 'time', 'data_time', 'memory']:
                    if hasattr(runner, key):
                        log_dict[key] = getattr(runner, key)
            
            # 获取当前迭代次数
            iter_num = runner.iter
            max_num = getattr(runner, 'max_iters', self.max_iters)
            
            # 格式化日志
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
            
            # 提取关键信息
            lr = log_dict.get('lr', 0)
            loss = log_dict.get('loss', log_dict.get('decode.loss_ce', 0))
            acc = log_dict.get('decode.acc_seg', 0)
            time_val = log_dict.get('time', 0)
            data_time = log_dict.get('data_time', 0)
            memory = log_dict.get('memory', 0)
            
            # 计算eta（剩余时间估算）
            eta = log_dict.get('eta', 'N/A')
            if (eta == 'N/A' or eta == '') and time_val > 0:
                remaining_iters = max_num - iter_num
                eta_seconds = remaining_iters * time_val
                hours = int(eta_seconds // 3600)
                minutes = int((eta_seconds % 3600) // 60)
                seconds = int(eta_seconds % 60)
                eta = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            
            # 格式化日志行
            log_line = (
                f"{timestamp} - mmseg - INFO - "
                f"Iter [{iter_num}/{max_num}]      "
                f"lr: {lr:.6e}, "
                f"eta: {eta}, "
                f"time: {time_val:.3f}, "
                f"data_time: {data_time:.3f}, "
                f"memory: {memory}, "
                f"decode.loss_ce: {loss:.4f}, "
                f"decode.acc_seg: {acc:.4f}, "
                f"loss: {loss:.4f}\n"
            )
            
            # 写入文件
            try:
                with open(self.log_file, 'a') as f:
                    f.write(log_line)
                    f.flush()
            except Exception as e:
                pass
    
    # 注册自定义hook
    try:
        max_iters_val = cfg.runner.get('max_iters', 160000) if isinstance(cfg.runner, dict) else getattr(cfg.runner, 'max_iters', 160000)
        # 获取log_config的interval
        log_interval = cfg.log_config.get('interval', 50) if isinstance(cfg.log_config, dict) else getattr(cfg.log_config, 'interval', 50)
        
        hook_instance = CustomTextLogHook(training_log_file, max_iters=max_iters_val, interval=log_interval)
        runner.register_hook(hook_instance)
        print(f"✅ 已注册自定义文本日志hook，输出到: {training_log_file}", flush=True)
    except Exception as e:
        print(f"⚠️  注册自定义文本日志hook失败: {e}", flush=True)
        import traceback
        traceback.print_exc()

    # register eval hooks
    print("DEBUG: About to check validate", flush=True)
    sys.stdout.flush()
    if validate:
        val_dataset_cfg = cfg.data.val
        # Convert Config to dict if needed
        if hasattr(val_dataset_cfg, '_cfg_dict'):
            val_dataset_cfg = val_dataset_cfg._cfg_dict
        elif not isinstance(val_dataset_cfg, dict):
            try:
                val_dataset_cfg = dict(val_dataset_cfg.items()) if hasattr(val_dataset_cfg, 'items') else val_dataset_cfg
            except:
                pass
        val_dataset = build_dataset(val_dataset_cfg, dict(test_mode=True))
        # The specific dataloader settings
        val_loader_cfg = {
            **loader_cfg,
            'samples_per_gpu': 1,
            'shuffle': False,  # Not shuffle by default
            **cfg.data.get('val_dataloader', {}),
        }
        val_dataloader = build_dataloader(val_dataset, **val_loader_cfg)
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_hook = DistEvalHook if distributed else EvalHook
        # In this PR (https://github.com/open-mmlab/mmcv/pull/1193), the
        # priority of IterTimerHook has been modified from 'NORMAL' to 'LOW'.
        eval_hook_instance = eval_hook(val_dataloader, **eval_cfg)
        # Try to register with priority, fallback if not supported
        try:
            runner.register_hook(eval_hook_instance, priority='LOW')
        except TypeError:
            # If priority is not supported, register without it
            runner.register_hook(eval_hook_instance)

    # user-defined hooks
    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), \
            f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in cfg.custom_hooks:
            assert isinstance(hook_cfg, dict), \
                'Each item in custom_hooks expects dict type, but got ' \
                f'{type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            if HOOKS is not None:
                hook = build_from_cfg(hook_cfg, HOOKS)
            else:
                continue  # Skip hook registration if HOOKS is not available
            # Try to register with priority, fallback if not supported
            try:
                runner.register_hook(hook, priority=priority)
            except TypeError:
                # If priority is not supported, register without it
                runner.register_hook(hook)

    print("DEBUG: About to check resume/load_from", flush=True)
    sys.stdout.flush()
    if cfg.resume_from is None and cfg.get('auto_resume'):
        resume_from = find_latest_checkpoint(cfg.work_dir)
        if resume_from is not None:
            cfg.resume_from = resume_from
    if cfg.resume_from:
        print(f"DEBUG: Resuming from {cfg.resume_from}", flush=True)
        sys.stdout.flush()
        # Handle checkpoint with missing meta keys and optimizer mismatch
        checkpoint = torch.load(cfg.resume_from, map_location='cpu')
        if 'meta' not in checkpoint:
            checkpoint['meta'] = {}
        if 'iter' in checkpoint:
            checkpoint['meta']['iter'] = checkpoint['iter']
        if 'epoch' not in checkpoint.get('meta', {}):
            checkpoint['meta']['epoch'] = checkpoint.get('iter', 0) // len(data_loaders[0]) if len(data_loaders) > 0 else 0
        
        # Check if optimizer state_dict is compatible
        if 'optimizer' in checkpoint:
            try:
                # Try to load optimizer state to check compatibility
                temp_optimizer = type(optimizer)(model.parameters(), **dict(optimizer.defaults))
                temp_optimizer.load_state_dict(checkpoint['optimizer'])
                del temp_optimizer
            except (ValueError, KeyError, RuntimeError) as e:
                # Optimizer state incompatible, remove it
                print(f"WARNING: Optimizer state incompatible ({e}), skipping optimizer restore", flush=True)
                checkpoint.pop('optimizer', None)
        
        # Save temporarily and resume
        import tempfile
        temp_checkpoint = tempfile.NamedTemporaryFile(delete=False, suffix='.pth')
        temp_checkpoint.close()
        torch.save(checkpoint, temp_checkpoint.name)
        try:
            runner.resume(temp_checkpoint.name)
        finally:
            import os
            os.unlink(temp_checkpoint.name)
    elif cfg.load_from:
        print(f"DEBUG: Loading from {cfg.load_from}", flush=True)
        sys.stdout.flush()
        runner.load_checkpoint(cfg.load_from)
    
    print("DEBUG: About to call runner.run", flush=True)
    sys.stdout.flush()
    logger.info(f"About to call runner.run with {len(data_loaders)} data loader(s)")
    logger.info(f"Workflow: {cfg.workflow}")
    logger.info(f"Runner type: {type(runner)}")
    logger.info(f"Runner has run method: {hasattr(runner, 'run')}")
    print("DEBUG: Calling runner.run now", flush=True)
    sys.stdout.flush()
    
    try:
        runner.run(data_loaders, cfg.workflow)
        print("DEBUG: runner.run returned successfully", flush=True)
        sys.stdout.flush()
        logger.info("runner.run completed successfully")
    except Exception as e:
        logger.error(f"Error in runner.run: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise
