# Copyright (c) OpenMMLab. All rights reserved.
import warnings

try:
    from mmcv.cnn import MODELS as MMCV_MODELS
except ImportError:
    try:
        from mmengine.registry import MODELS as MMCV_MODELS
    except ImportError:
        MMCV_MODELS = None

try:
    from mmcv.cnn.bricks.registry import ATTENTION as MMCV_ATTENTION
except ImportError:
    try:
        from mmengine.registry import ATTENTION as MMCV_ATTENTION
    except ImportError:
        MMCV_ATTENTION = None

from mmengine.registry import Registry

# Only set parent if it's a valid Registry instance
if MMCV_MODELS is not None and isinstance(MMCV_MODELS, Registry):
    MODELS = Registry('models', parent=MMCV_MODELS)
else:
    MODELS = Registry('models')

if MMCV_ATTENTION is not None and isinstance(MMCV_ATTENTION, Registry):
    ATTENTION = Registry('attention', parent=MMCV_ATTENTION)
else:
    ATTENTION = Registry('attention')

BACKBONES = MODELS
NECKS = MODELS
HEADS = MODELS
LOSSES = MODELS
SEGMENTORS = MODELS


def build_backbone(cfg):
    """Build backbone."""
    # Convert Config to dict if needed
    if hasattr(cfg, '_cfg_dict'):
        cfg = cfg._cfg_dict
    elif not isinstance(cfg, dict):
        # If it's a Config object, convert to dict
        try:
            cfg = dict(cfg.items()) if hasattr(cfg, 'items') else cfg
        except:
            pass
    return BACKBONES.build(cfg)


def build_neck(cfg):
    """Build neck."""
    # Convert Config to dict if needed
    if hasattr(cfg, '_cfg_dict'):
        cfg = cfg._cfg_dict
    return NECKS.build(cfg)


def build_head(cfg):
    """Build head."""
    # Convert Config to dict if needed
    if hasattr(cfg, '_cfg_dict'):
        cfg = cfg._cfg_dict
    return HEADS.build(cfg)


def build_loss(cfg):
    """Build loss."""
    # Convert Config to dict if needed
    if hasattr(cfg, '_cfg_dict'):
        cfg = cfg._cfg_dict
    return LOSSES.build(cfg)


def build_segmentor(cfg, train_cfg=None, test_cfg=None):
    """Build segmentor."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn(
            'train_cfg and test_cfg is deprecated, '
            'please specify them in model', UserWarning)
    # Convert Config to dict if needed
    if hasattr(cfg, '_cfg_dict'):
        cfg = cfg._cfg_dict
    assert cfg.get('train_cfg') is None or train_cfg is None, \
        'train_cfg specified in both outer field and model field '
    assert cfg.get('test_cfg') is None or test_cfg is None, \
        'test_cfg specified in both outer field and model field '
    return SEGMENTORS.build(
        cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))
