# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..builder import HEADS
from .fcn_head import FCNHead

try:
    from mmcv.ops import CrissCrossAttention
except (ImportError, ModuleNotFoundError):
    # Fallback implementation
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    
    class CrissCrossAttention(nn.Module):
        """Criss-Cross Attention module."""
        def __init__(self, in_dim):
            super().__init__()
            self.query_conv = nn.Conv2d(in_dim, in_dim // 8, 1)
            self.key_conv = nn.Conv2d(in_dim, in_dim // 8, 1)
            self.value_conv = nn.Conv2d(in_dim, in_dim, 1)
            self.gamma = nn.Parameter(torch.zeros(1))
            self.softmax = nn.Softmax(dim=-1)
        
        def forward(self, x):
            B, C, H, W = x.size()
            proj_query = self.query_conv(x).view(B, -1, W * H).permute(0, 2, 1)
            proj_key = self.key_conv(x).view(B, -1, W * H)
            proj_value = self.value_conv(x).view(B, -1, W * H)
            
            energy = torch.bmm(proj_query, proj_key)
            attention = self.softmax(energy)
            out = torch.bmm(proj_value, attention.permute(0, 2, 1))
            out = out.view(B, C, H, W)
            
            out = self.gamma * out + x
            return out


@HEADS.register_module()
class CCHead(FCNHead):
    """CCNet: Criss-Cross Attention for Semantic Segmentation.

    This head is the implementation of `CCNet
    <https://arxiv.org/abs/1811.11721>`_.

    Args:
        recurrence (int): Number of recurrence of Criss Cross Attention
            module. Default: 2.
    """

    def __init__(self, recurrence=2, **kwargs):
        super(CCHead, self).__init__(num_convs=2, **kwargs)
        self.recurrence = recurrence
        self.cca = CrissCrossAttention(self.channels)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)
        output = self.convs[0](x)
        for _ in range(self.recurrence):
            output = self.cca(output)
        output = self.convs[1](output)
        if self.concat_input:
            output = self.conv_cat(torch.cat([x, output], dim=1))
        output = self.cls_seg(output)
        return output
