"""
MMCV兼容层 - 为mmcv-lite 2.x提供mmcv.runner和mmcv.utils的兼容接口
"""
import os
import subprocess
import torch
import torch.distributed as dist

# 尝试从mmengine导入
try:
    from mmengine.runner import get_dist_info as _get_dist_info_engine
    from mmengine.utils import get_git_hash as _get_git_hash_engine
    from mmengine.config import Config as _Config_engine
    MMENGINE_AVAILABLE = True
except ImportError:
    MMENGINE_AVAILABLE = False
    _get_dist_info_engine = None
    _get_git_hash_engine = None
    _Config_engine = None

# 尝试从mmcv导入（旧版本）
try:
    from mmcv.runner import get_dist_info, init_dist
    from mmcv.utils import DictAction, get_git_hash
    # Try to import Config from mmcv
    try:
        from mmcv.utils import Config as _Config_mmcv
        _HAS_MMCV_CONFIG = True
    except ImportError:
        _HAS_MMCV_CONFIG = False
    MMCV_FULL_AVAILABLE = True
except ImportError:
    MMCV_FULL_AVAILABLE = False
    _HAS_MMCV_CONFIG = False
    
    # 提供兼容函数
    def get_dist_info():
        """Get distributed info."""
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1
        return rank, world_size
    
    def init_dist(launcher, backend='nccl', **kwargs):
        """Initialize distributed training."""
        if dist.is_initialized():
            return
        if launcher == 'pytorch':
            # Already handled by torch.distributed.launch
            pass
        elif launcher == 'mpi':
            dist.init_process_group(backend=backend)
        elif launcher == 'slurm':
            dist.init_process_group(backend=backend)
        else:
            dist.init_process_group(backend=backend)
    
    def get_git_hash(fallback='unknown'):
        """Get git hash."""
        try:
            return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('utf-8').strip()[:7]
        except:
            return fallback
    
    import argparse
    class DictAction(argparse.Action):
        """Action for argparse to handle dict arguments."""
        def __init__(self, option_strings, dest, nargs='+', **kwargs):
            # nargs='+' is expected for DictAction
            super(DictAction, self).__init__(option_strings, dest, nargs=nargs, **kwargs)
        
        def __call__(self, parser, namespace, values, option_string=None):
            # Parse key=value pairs
            import ast
            options = {}
            if values:
                for kv in values:
                    if '=' in kv:
                        k, v = kv.split('=', maxsplit=1)
                        try:
                            v = ast.literal_eval(v)
                        except ValueError:
                            v = v
                        options[k] = v
            setattr(namespace, self.dest, options)

# 处理Config类
if MMENGINE_AVAILABLE:
    # 优先使用mmengine.Config（更好的_base_支持）
    Config = _Config_engine
elif MMCV_FULL_AVAILABLE and _HAS_MMCV_CONFIG:
    Config = _Config_mmcv
else:
    # Fallback: 简单的Config类
    class Config:
        """Config class compatible with mmcv.Config."""
        def __init__(self, cfg_dict=None, filename=None, **kwargs):
            self._cfg_dict = cfg_dict or {}
            self.filename = filename
            if filename:
                self._load_from_file()
            elif cfg_dict:
                # If cfg_dict is provided, ensure nested dicts are also handled
                pass
        
        def _load_from_file(self):
            """Load config from file if filename is set."""
            import sys
            
            # Get the directory of the config file
            config_dir = os.path.dirname(os.path.abspath(self.filename))
            sys.path.insert(0, config_dir)
            
            try:
                # Read and execute the config file
                with open(self.filename, 'r') as f:
                    content = f.read()
                
                # Execute in a new namespace
                cfg_dict = {}
                exec(compile(content, self.filename, 'exec'), cfg_dict)
                
                # Handle _base_ imports
                if '_base_' in cfg_dict:
                    base_cfgs = []
                    for base_file in cfg_dict['_base_']:
                        if not os.path.isabs(base_file):
                            # Relative path - resolve from config directory
                            base_path = os.path.join(config_dir, base_file)
                        else:
                            base_path = base_file
                        
                        # Recursively load base config
                        base_cfg = Config.fromfile(base_path)
                        base_cfgs.append(base_cfg._cfg_dict)
                    
                    # Merge base configs with deep merge for nested dicts
                    def deep_merge(base, override):
                        """Deep merge two dicts, override takes precedence."""
                        result = base.copy()
                        for key, value in override.items():
                            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                                result[key] = deep_merge(result[key], value)
                            else:
                                result[key] = value
                        return result
                    
                    merged = {}
                    for base_cfg in base_cfgs:
                        merged = deep_merge(merged, base_cfg)
                    
                    # Update with current config (current overrides base)
                    merged = deep_merge(merged, cfg_dict)
                    cfg_dict = merged
                
                # Remove non-config items
                for key in list(cfg_dict.keys()):
                    if key.startswith('_') and key != '_base_':
                        cfg_dict.pop(key, None)
                
                self._cfg_dict = cfg_dict
            finally:
                if config_dir in sys.path:
                    sys.path.remove(config_dir)
        
        @classmethod
        def fromfile(cls, filename):
            """Load config from file."""
            return cls(filename=filename)
        
        def __getattr__(self, name):
            if name.startswith('_'):
                return super().__getattribute__(name)
            value = self._cfg_dict.get(name)
            # If value is a dict, wrap it in Config for nested attribute access
            if isinstance(value, dict):
                nested_cfg = Config(cfg_dict=value)
                nested_cfg.filename = self.filename
                return nested_cfg
            return value
        
        def __getitem__(self, key):
            """Support dict-like access."""
            return self._cfg_dict[key]
        
        def __setitem__(self, key, value):
            """Support dict-like assignment."""
            self._cfg_dict[key] = value
        
        def __contains__(self, key):
            """Support 'in' operator."""
            return key in self._cfg_dict
        
        def keys(self):
            """Support dict.keys()."""
            return self._cfg_dict.keys()
        
        def values(self):
            """Support dict.values()."""
            return self._cfg_dict.values()
        
        def items(self):
            """Support dict.items()."""
            return self._cfg_dict.items()
        
        def __iter__(self):
            """Support iteration."""
            return iter(self._cfg_dict)
        
        def __setattr__(self, name, value):
            if name in ['_cfg_dict', 'filename']:
                super().__setattr__(name, value)
            else:
                if not hasattr(self, '_cfg_dict'):
                    self._cfg_dict = {}
                self._cfg_dict[name] = value
        
        def get(self, key, default=None):
            return self._cfg_dict.get(key, default)
        
        def dump(self, filepath):
            """Dump config to file."""
            import json
            import yaml
            with open(filepath, 'w') as f:
                if filepath.endswith('.json'):
                    json.dump(self._cfg_dict, f, indent=2)
                else:
                    yaml.dump(self._cfg_dict, f, default_flow_style=False)
        
        @property
        def pretty_text(self):
            """Get pretty text representation."""
            import pprint
            return pprint.pformat(self._cfg_dict, indent=2)
        
        def merge_from_dict(self, options):
            """Merge options into config."""
            self._cfg_dict.update(options)

# 兼容函数
def to_2tuple(x):
    """Convert to 2-tuple."""
    if isinstance(x, (tuple, list)):
        if len(x) == 1:
            return (x[0], x[0])
        return tuple(x[:2])
    return (x, x)

def print_log(msg, logger=None, level='info'):
    """Print log message."""
    import logging
    if logger is None:
        logger = logging.getLogger()
    getattr(logger, level)(msg)

def deprecated_api_warning(deprecated_dict, cls_name=None):
    """Deprecated API warning decorator."""
    import warnings
    def decorator(func):
        def wrapper(*args, **kwargs):
            warnings.warn(f"Deprecated API in {cls_name or func.__name__}", DeprecationWarning)
            return func(*args, **kwargs)
        return wrapper
    return decorator

def is_tuple_of(input, input_type):
    """Check if input is tuple of input_type."""
    return isinstance(input, tuple) and all(isinstance(x, input_type) for x in input)

def is_list_of(input_obj, item_type):
    """Check if input is a list of objects of a certain type."""
    return isinstance(input_obj, list) and all(isinstance(item, item_type) for item in input_obj)

# 导出兼容接口
__all__ = ['get_dist_info', 'init_dist', 'Config', 'DictAction', 'get_git_hash',
           'to_2tuple', 'print_log', 'deprecated_api_warning', 'is_tuple_of', 'is_list_of']
