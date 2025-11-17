"""
MMCV parallel兼容层 - 为mmcv-lite 2.x提供mmcv.parallel的兼容接口
"""
import torch
import torch.nn as nn
from torch.utils.data.dataloader import default_collate

# 尝试从mmcv导入
try:
    from mmcv.parallel import collate, scatter, MMDataParallel, MMDistributedDataParallel
    MMCV_PARALLEL_AVAILABLE = True
except ImportError:
    MMCV_PARALLEL_AVAILABLE = False
    
    def collate(batch, samples_per_gpu=1):
        """Collate a batch of data, handling DataContainer."""
        # Try to import DataContainer
        try:
            from mmcv.parallel import DataContainer
        except ImportError:
            try:
                from mmseg.datasets.pipelines.formatting import DataContainer
            except ImportError:
                # Fallback: simple class check
                class DataContainer:
                    pass
        
        if not batch:
            return batch
        
        if isinstance(batch[0], dict):
            keys = batch[0].keys()
            result = {}
            for key in keys:
                values = [d[key] for d in batch]
                # Check if values contain DataContainer
                if values and isinstance(values[0], DataContainer):
                    # Handle DataContainer
                    dc = values[0]
                    # Check stack attribute
                    stack = getattr(dc, 'stack', False)
                    cpu_only = getattr(dc, 'cpu_only', False)
                    
                    # Extract data from DataContainer
                    data_list = [v.data if isinstance(v, DataContainer) else v for v in values]
                    
                    if stack:
                        # Stack tensors
                        if isinstance(data_list[0], torch.Tensor):
                            result[key] = torch.stack(data_list, dim=0)
                        elif isinstance(data_list[0], (list, tuple)):
                            # Stack list/tuple elements
                            result[key] = [default_collate([x[i] for x in data_list]) for i in range(len(data_list[0]))]
                        else:
                            result[key] = default_collate(data_list)
                    else:
                        # Don't stack, just collate
                        result[key] = default_collate(data_list)
                    
                    # Preserve cpu_only flag
                    if cpu_only:
                        result[key] = result[key].cpu() if isinstance(result[key], torch.Tensor) else result[key]
                else:
                    # Normal collate
                    result[key] = default_collate(values)
            return result
        else:
            return default_collate(batch)
    
    def scatter(inputs, target_gpus, dim=0):
        """Scatter inputs to target gpus."""
        def scatter_map(obj):
            if isinstance(obj, torch.Tensor):
                return [obj.cuda(i) for i in target_gpus]
            if isinstance(obj, (list, tuple)):
                return [scatter_map(x) for x in obj]
            if isinstance(obj, dict):
                return {k: scatter_map(v) for k, v in obj.items()}
            return [obj for _ in target_gpus]
        
        return scatter_map(inputs)
    
    class MMDataParallel(nn.DataParallel):
        """MMDataParallel compatible with mmcv."""
        def __init__(self, module, dim=0, **kwargs):
            super().__init__(module, dim=dim, **kwargs)
    
    class MMDistributedDataParallel(nn.parallel.DistributedDataParallel):
        """MMDistributedDataParallel compatible with mmcv."""
        def __init__(self, module, device_ids=None, **kwargs):
            if device_ids is None:
                device_ids = [torch.cuda.current_device()]
            super().__init__(module, device_ids=device_ids, **kwargs)

__all__ = ['collate', 'scatter', 'MMDataParallel', 'MMDistributedDataParallel']

