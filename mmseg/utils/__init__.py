# Copyright (c) OpenMMLab. All rights reserved.
from .collect_env import collect_env
from .logger import get_root_logger
from .misc import find_latest_checkpoint
from .set_env import setup_multi_processes
from .util_distribution import build_ddp, build_dp, get_device

def register_all_modules(init_default_scope=True):
    """Register all modules in mmseg.
    
    This function is called by mmengine's registry to auto-discover modules.
    For mmseg, modules are already registered via imports, so this is a no-op.
    """
    pass

__all__ = [
    'get_root_logger', 'collect_env', 'find_latest_checkpoint',
    'setup_multi_processes', 'build_ddp', 'build_dp', 'get_device',
    'register_all_modules'
]
