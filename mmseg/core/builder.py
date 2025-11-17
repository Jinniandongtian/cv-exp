# Copyright (c) OpenMMLab. All rights reserved.
import copy

# Try to import from mmcv, fallback to compatibility layer
try:
    from mmcv.runner.optimizer import OPTIMIZER_BUILDERS as MMCV_OPTIMIZER_BUILDERS
except ImportError:
    # Fallback: empty optimizer builders registry
    MMCV_OPTIMIZER_BUILDERS = None
from mmengine.registry import Registry, build_from_cfg

# Only set parent if it's a valid Registry instance
if MMCV_OPTIMIZER_BUILDERS is not None and isinstance(MMCV_OPTIMIZER_BUILDERS, Registry):
    OPTIMIZER_BUILDERS = Registry(
        'optimizer builder', parent=MMCV_OPTIMIZER_BUILDERS)
else:
    OPTIMIZER_BUILDERS = Registry('optimizer builder')


class DefaultOptimizerConstructor:
    """Default optimizer constructor."""
    def __init__(self, optimizer_cfg, paramwise_cfg=None):
        self.optimizer_cfg = optimizer_cfg
        self.paramwise_cfg = paramwise_cfg
    
    def __call__(self, model):
        """Build optimizer from config."""
        import torch
        optimizer_cfg = self.optimizer_cfg.copy()
        optimizer_type = optimizer_cfg.pop('type')
        
        # Get parameters
        if self.paramwise_cfg is None:
            parameters = model.parameters()
        else:
            # Handle paramwise_cfg (e.g., custom_keys for different learning rates)
            parameters = []
            param_groups = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                # Check if this parameter matches any custom_keys
                matched = False
                for key, cfg in self.paramwise_cfg.get('custom_keys', {}).items():
                    if key in name:
                        if 'lr_mult' in cfg:
                            lr_mult = cfg['lr_mult']
                            base_lr = optimizer_cfg.get('lr', 0.01)
                            param_groups.append({
                                'params': [param],
                                'lr': base_lr * lr_mult,
                                **{k: v for k, v in optimizer_cfg.items() if k != 'lr'}
                            })
                        elif 'decay_mult' in cfg:
                            decay_mult = cfg.get('decay_mult', 1.0)
                            weight_decay = optimizer_cfg.get('weight_decay', 0.0)
                            param_groups.append({
                                'params': [param],
                                'weight_decay': weight_decay * decay_mult,
                                **{k: v for k, v in optimizer_cfg.items() if k != 'weight_decay'}
                            })
                        matched = True
                        break
                if not matched:
                    parameters.append(param)
            
            if param_groups:
                # Add default parameters to a group
                if parameters:
                    param_groups.insert(0, {'params': parameters, **optimizer_cfg})
                # Create optimizer with param_groups
                optimizer_cls = getattr(torch.optim, optimizer_type, None)
                if optimizer_cls is None:
                    raise ValueError(f'Unknown optimizer type: {optimizer_type}')
                return optimizer_cls(param_groups)
            else:
                parameters = model.parameters()
        
        # Create optimizer
        optimizer_cls = getattr(torch.optim, optimizer_type, None)
        if optimizer_cls is None:
            raise ValueError(f'Unknown optimizer type: {optimizer_type}')
        return optimizer_cls(parameters, **optimizer_cfg)


# Register DefaultOptimizerConstructor
OPTIMIZER_BUILDERS.register_module(name='DefaultOptimizerConstructor', module=DefaultOptimizerConstructor)


def build_optimizer_constructor(cfg):
    constructor_type = cfg.get('type')
    if constructor_type in OPTIMIZER_BUILDERS:
        return build_from_cfg(cfg, OPTIMIZER_BUILDERS)
    elif MMCV_OPTIMIZER_BUILDERS is not None and constructor_type in MMCV_OPTIMIZER_BUILDERS:
        return build_from_cfg(cfg, MMCV_OPTIMIZER_BUILDERS)
    else:
        raise KeyError(f'{constructor_type} is not registered '
                       'in the optimizer builder registry.')


def build_optimizer(model, cfg):
    optimizer_cfg = copy.deepcopy(cfg)
    # Convert Config to dict if needed
    if hasattr(optimizer_cfg, '_cfg_dict'):
        optimizer_cfg = optimizer_cfg._cfg_dict
    elif not isinstance(optimizer_cfg, dict):
        try:
            optimizer_cfg = dict(optimizer_cfg.items()) if hasattr(optimizer_cfg, 'items') else optimizer_cfg
        except:
            pass
    constructor_type = optimizer_cfg.pop('constructor',
                                         'DefaultOptimizerConstructor')
    paramwise_cfg = optimizer_cfg.pop('paramwise_cfg', None)
    optim_constructor = build_optimizer_constructor(
        dict(
            type=constructor_type,
            optimizer_cfg=optimizer_cfg,
            paramwise_cfg=paramwise_cfg))
    optimizer = optim_constructor(model)
    return optimizer
