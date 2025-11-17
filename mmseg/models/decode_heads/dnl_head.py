# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import nn

try:
    from mmcv.cnn import NonLocal2d
except ImportError:
    # Fallback implementation
    class NonLocal2d(nn.Module):
        """Non-local 2D module."""
        def __init__(self, in_channels, reduction=2, use_scale=True, mode='embedded_gaussian', sub_sample=False, **kwargs):
            super().__init__()
            self.in_channels = in_channels
            self.reduction = reduction
            self.inter_channels = in_channels // reduction
            self.use_scale = use_scale
            self.mode = mode
            self.sub_sample = sub_sample
            
            self.g = nn.Conv2d(in_channels, self.inter_channels, 1)
            self.theta = nn.Conv2d(in_channels, self.inter_channels, 1)
            self.phi = nn.Conv2d(in_channels, self.inter_channels, 1)
            self.conv_out = nn.Conv2d(self.inter_channels, in_channels, 1)
            if sub_sample:
                self.max_pool = nn.MaxPool2d(2)
            self.softmax = nn.Softmax(dim=-1)
        
        def embedded_gaussian(self, theta_x, phi_x):
            """Embedded gaussian."""
            pairwise_weight = torch.matmul(theta_x, phi_x)
            if self.use_scale:
                pairwise_weight /= torch.tensor(
                    theta_x.shape[-1],
                    dtype=torch.float,
                    device=pairwise_weight.device)**torch.tensor(
                        0.5, device=pairwise_weight.device)
            pairwise_weight = pairwise_weight.softmax(dim=-1)
            return pairwise_weight
        
        def forward(self, x):
            B, C, H, W = x.size()
            g_x = self.g(x).view(B, self.inter_channels, -1)
            g_x = g_x.permute(0, 2, 1)
            
            if self.mode == 'gaussian':
                theta_x = x.view(B, self.in_channels, -1)
                theta_x = theta_x.permute(0, 2, 1)
                if self.sub_sample:
                    phi_x = self.phi(x)
                    if self.use_scale:
                        phi_x = self.max_pool(phi_x)
                    phi_x = phi_x.view(B, self.inter_channels, -1)
                else:
                    phi_x = x.view(B, self.in_channels, -1)
            else:
                theta_x = self.theta(x).view(B, self.inter_channels, -1)
                theta_x = theta_x.permute(0, 2, 1)
                phi_x = self.phi(x)
                if self.sub_sample and self.use_scale:
                    phi_x = self.max_pool(phi_x)
                phi_x = phi_x.view(B, self.inter_channels, -1)
            
            pairwise_func = getattr(self, self.mode, self.embedded_gaussian)
            f = pairwise_func(theta_x, phi_x)
            
            y = torch.matmul(f, g_x)
            y = y.permute(0, 2, 1).contiguous()
            y = y.view(B, self.inter_channels, H, W)
            y = self.conv_out(y)
            
            return y + x

from ..builder import HEADS
from .fcn_head import FCNHead


class DisentangledNonLocal2d(NonLocal2d):
    """Disentangled Non-Local Blocks.

    Args:
        temperature (float): Temperature to adjust attention. Default: 0.05
    """

    def __init__(self, *arg, temperature, **kwargs):
        super().__init__(*arg, **kwargs)
        self.temperature = temperature
        self.conv_mask = nn.Conv2d(self.in_channels, 1, kernel_size=1)

    def embedded_gaussian(self, theta_x, phi_x):
        """Embedded gaussian with temperature."""

        # NonLocal2d pairwise_weight: [N, HxW, HxW]
        pairwise_weight = torch.matmul(theta_x, phi_x)
        if self.use_scale:
            # theta_x.shape[-1] is `self.inter_channels`
            pairwise_weight /= torch.tensor(
                theta_x.shape[-1],
                dtype=torch.float,
                device=pairwise_weight.device)**torch.tensor(
                    0.5, device=pairwise_weight.device)
        pairwise_weight /= torch.tensor(
            self.temperature, device=pairwise_weight.device)
        pairwise_weight = pairwise_weight.softmax(dim=-1)
        return pairwise_weight

    def forward(self, x):
        # x: [N, C, H, W]
        n = x.size(0)

        # g_x: [N, HxW, C]
        g_x = self.g(x).view(n, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)

        # theta_x: [N, HxW, C], phi_x: [N, C, HxW]
        if self.mode == 'gaussian':
            theta_x = x.view(n, self.in_channels, -1)
            theta_x = theta_x.permute(0, 2, 1)
            if self.sub_sample:
                phi_x = self.phi(x).view(n, self.in_channels, -1)
            else:
                phi_x = x.view(n, self.in_channels, -1)
        elif self.mode == 'concatenation':
            theta_x = self.theta(x).view(n, self.inter_channels, -1, 1)
            phi_x = self.phi(x).view(n, self.inter_channels, 1, -1)
        else:
            theta_x = self.theta(x).view(n, self.inter_channels, -1)
            theta_x = theta_x.permute(0, 2, 1)
            phi_x = self.phi(x).view(n, self.inter_channels, -1)

        # subtract mean
        theta_x -= theta_x.mean(dim=-2, keepdim=True)
        phi_x -= phi_x.mean(dim=-1, keepdim=True)

        pairwise_func = getattr(self, self.mode)
        # pairwise_weight: [N, HxW, HxW]
        pairwise_weight = pairwise_func(theta_x, phi_x)

        # y: [N, HxW, C]
        y = torch.matmul(pairwise_weight, g_x)
        # y: [N, C, H, W]
        y = y.permute(0, 2, 1).contiguous().reshape(n, self.inter_channels,
                                                    *x.size()[2:])

        # unary_mask: [N, 1, HxW]
        unary_mask = self.conv_mask(x)
        unary_mask = unary_mask.view(n, 1, -1)
        unary_mask = unary_mask.softmax(dim=-1)
        # unary_x: [N, 1, C]
        unary_x = torch.matmul(unary_mask, g_x)
        # unary_x: [N, C, 1, 1]
        unary_x = unary_x.permute(0, 2, 1).contiguous().reshape(
            n, self.inter_channels, 1, 1)

        output = x + self.conv_out(y + unary_x)

        return output


@HEADS.register_module()
class DNLHead(FCNHead):
    """Disentangled Non-Local Neural Networks.

    This head is the implementation of `DNLNet
    <https://arxiv.org/abs/2006.06668>`_.

    Args:
        reduction (int): Reduction factor of projection transform. Default: 2.
        use_scale (bool): Whether to scale pairwise_weight by
            sqrt(1/inter_channels). Default: False.
        mode (str): The nonlocal mode. Options are 'embedded_gaussian',
            'dot_product'. Default: 'embedded_gaussian.'.
        temperature (float): Temperature to adjust attention. Default: 0.05
    """

    def __init__(self,
                 reduction=2,
                 use_scale=True,
                 mode='embedded_gaussian',
                 temperature=0.05,
                 **kwargs):
        super(DNLHead, self).__init__(num_convs=2, **kwargs)
        self.reduction = reduction
        self.use_scale = use_scale
        self.mode = mode
        self.temperature = temperature
        self.dnl_block = DisentangledNonLocal2d(
            in_channels=self.channels,
            reduction=self.reduction,
            use_scale=self.use_scale,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            mode=self.mode,
            temperature=self.temperature)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)
        output = self.convs[0](x)
        output = self.dnl_block(output)
        output = self.convs[1](output)
        if self.concat_input:
            output = self.conv_cat(torch.cat([x, output], dim=1))
        output = self.cls_seg(output)
        return output
