"""
MMCV runner兼容层 - 为mmcv-lite 2.x提供mmcv.runner的兼容接口
"""
import torch
import torch.nn as nn

# BaseModule - 从mmengine或使用torch.nn.Module
try:
    from mmengine.model import BaseModel as BaseModule
except ImportError:
    BaseModule = nn.Module

# ModuleList - 使用torch.nn.ModuleList
ModuleList = nn.ModuleList

# auto_fp16 装饰器 - 简单实现（不做任何事）
def auto_fp16(func):
    """Auto FP16 decorator."""
    return func

# force_fp32 装饰器 - 简单实现（不做任何事）
def force_fp32(func):
    """Force FP32 decorator."""
    return func

# get_dist_info - 从mmcv_compat导入
try:
    from mmcv_compat import get_dist_info
except ImportError:
    import torch.distributed as dist
    def get_dist_info():
        if dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

# init_dist - 从mmcv_compat导入
try:
    from mmcv_compat import init_dist
except ImportError:
    import torch.distributed as dist
    def init_dist(launcher, backend='nccl', **kwargs):
        if dist.is_initialized():
            return
        dist.init_process_group(backend=backend)

# load_checkpoint - 从mmcv_compat或使用torch.load
try:
    from mmcv.runner import load_checkpoint
except ImportError:
    try:
        from mmengine.runner import CheckpointLoader
        def load_checkpoint(model, filename, map_location='cpu', strict=False):
            checkpoint = CheckpointLoader.load_checkpoint(filename, map_location=map_location)
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=strict)
            else:
                model.load_state_dict(checkpoint, strict=strict)
            return checkpoint
    except ImportError:
        def load_checkpoint(model, filename, map_location='cpu', strict=False):
            checkpoint = torch.load(filename, map_location=map_location)
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=strict)
            else:
                model.load_state_dict(checkpoint, strict=strict)
            return checkpoint

# OPTIMIZER_BUILDERS - 从mmengine或创建空registry
try:
    from mmengine.optim import OPTIMIZER_BUILDERS
except ImportError:
    class OPTIMIZER_BUILDERS:
        def __init__(self):
            self._builders = {}
        def register(self, name=None):
            def _register(func):
                self._builders[name or func.__name__] = func
                return func
            return _register
        def get(self, name):
            return self._builders.get(name)

__all__ = ['BaseModule', 'ModuleList', 'auto_fp16', 'force_fp32', 
           'get_dist_info', 'init_dist', 'load_checkpoint', 'OPTIMIZER_BUILDERS']

