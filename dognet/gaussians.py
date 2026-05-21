from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.parameter import Parameter


class Gaussian2DBase(nn.Module):
    def __init__(self, w, n_gaussian):
        super(Gaussian2DBase, self).__init__()
        assert 1 == w % 2, "'w' must be even 3,5,7,9,11 etc."
        self.w = w
        self.n_gaussian = n_gaussian
        self.padding = int(w / 2)
        
        # Create coordinate grids
        x = torch.linspace(-self.padding, self.padding, w)
        y = torch.linspace(-self.padding, self.padding, w)
        x_grid, y_grid = torch.meshgrid(x, y, indexing='ij')
        
        # Store as parameters that don't require gradients
        self.register_buffer('x_grid', x_grid.unsqueeze(-1).expand(-1, -1, n_gaussian))
        self.register_buffer('y_grid', y_grid.unsqueeze(-1).expand(-1, -1, n_gaussian))
        self.register_buffer('xypod', (x_grid * y_grid).unsqueeze(-1).expand(-1, -1, n_gaussian))


class Gaussian3DBase(nn.Module):
    def __init__(self, w, n_gaussian, depth):
        super(Gaussian3DBase, self).__init__()
        assert 1 == w % 2, "'w' must be even 3,5,7,9,11 etc."
        assert 1 == depth % 2, "'depth' must be even 3,5,7,9,11 etc."
        
        self.w = w
        self.depth = depth
        self.n_gaussian = n_gaussian
        self.padding = int(w / 2)
        self.z_padding = int(depth / 2)
        
        # Create 3D coordinate grids
        x = torch.linspace(-self.padding, self.padding, w)
        y = torch.linspace(-self.padding, self.padding, w)
        z = torch.linspace(-self.z_padding, self.z_padding, depth)
        z_grid, x_grid, y_grid = torch.meshgrid(z, x, y, indexing='ij')
        
        # Store as buffers that don't require gradients
        self.register_buffer('x_grid', x_grid.unsqueeze(-1).expand(-1, -1, -1, n_gaussian))
        self.register_buffer('y_grid', y_grid.unsqueeze(-1).expand(-1, -1, -1, n_gaussian))
        self.register_buffer('z_grid', z_grid.unsqueeze(-1).expand(-1, -1, -1, n_gaussian))


class Gaussian2DIsotropic(Gaussian2DBase):
    """Isotropic (circle shape) Gaussian filter"""
    def __init__(self, w, in_channels, n_gaussian=1, th=None, learn_amplitude=False):
        if th is None:
            self.theta = nn.Parameter(torch.randn(n_gaussian * in_channels))
        else:
             self.theta = th
        super(Gaussian2DIsotropic, self).__init__(w, in_channels * n_gaussian)
        self.in_channels = in_channels
        self.n_gaussian = n_gaussian
        
        # Initialize parameters with proper dimensions
        self.s = Parameter(torch.ones(in_channels * n_gaussian).float())
        
        if learn_amplitude:
            self.amplitude = Parameter(torch.ones(in_channels * n_gaussian).float())
        else:
            self.register_buffer('amplitude', torch.ones(in_channels * n_gaussian))
    
    def weights_init(self, s):
        if self.n_gaussian > 1:
            self.s.data = torch.linspace(0.5, 1.5, self.n_gaussian).repeat(self.in_channels).to(self.s.device) + s
        else: 
            self.s.data.fill_(1.)
            
        if hasattr(self, 'amplitude') and self.amplitude is not None:
            self.amplitude.data.fill_(1.)

    def get_filter(self, s=None, amplitude=None):
        if s is None:
            s = self.s
        if amplitude is None:
            amplitude = self.amplitude if hasattr(self, 'amplitude') else None

        s = s.abs() + 1e-8
        s = s.view(1, 1, -1)  # Shape: (1, 1, in_channels*n_gaussian)
        
        r2 = (self.x_grid**2 + self.y_grid**2)
        exp_term = torch.exp(-r2 / (2 * s**2))
        
        if amplitude is not None:
            amplitude = amplitude.view(1, 1, -1)
            filters = amplitude * exp_term
        else:
            filters = exp_term / (2 * s**2)
            
        return filters.permute(2, 0, 1).unsqueeze(1).contiguous()

    def forward(self, x):
        filters = self.get_filter()
        return F.conv2d(x, filters, padding=self.padding, groups=x.size(1))

class Gaussian2DAnisotropic(Gaussian2DBase):
    """Anisotropic (elliptical) Gaussian filter with rotation"""
    def __init__(self, w, in_channels, n_gaussian=1, th=None, learn_amplitude=True):
        super(Gaussian2DAnisotropic, self).__init__(w, in_channels * n_gaussian)
        self.in_channels = in_channels
        self.n_gaussian = n_gaussian
        
        self.sx = Parameter(torch.ones(in_channels * n_gaussian).float())
        self.sy = Parameter(torch.ones(in_channels * n_gaussian).float())
        self.th = Parameter(torch.zeros(in_channels * n_gaussian).float())
        
        if learn_amplitude:
            self.amplitude = Parameter(torch.ones(in_channels * n_gaussian).float())
        else:
            self.register_buffer('amplitude', torch.ones(in_channels * n_gaussian))
            
    def weights_init(self, x, y):
        if self.n_gaussian > 1:
            self.sx.data = torch.linspace(0.5, 1.5, self.n_gaussian).repeat(self.in_channels).to(self.sx.device) + x
            self.sy.data = torch.linspace(0.5, 1.5, self.n_gaussian).repeat(self.in_channels).to(self.sy.device) + y
        else: 
            self.sx.data.fill_(1.)
            self.sy.data.fill_(1.)
            
        if hasattr(self, 'amplitude') and self.amplitude is not None:
            self.amplitude.data.fill_(1.)

    def get_filter(self, sx=None, sy=None, theta=None, amplitude=None):
        if sx is None:
            sx = self.sx
        if sy is None:
            sy = self.sy
        if theta is None:
            theta = self.th
        if amplitude is None:
            amplitude = self.amplitude if hasattr(self, 'amplitude') else None

        sx = sx.abs() + 1e-8
        sy = sy.abs() + 1e-8
        
        # Reshape parameters for proper broadcasting
        sx = sx.view(1, 1, -1)
        sy = sy.view(1, 1, -1)
        theta = theta.view(1, 1, -1)
        
        # Calculate coefficients for rotated Gaussian
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        
        a = cos_theta**2 / (2 * sx**2) + sin_theta**2 / (2 * sy**2)
        b = -torch.sin(2 * theta) / (4 * sx**2) + torch.sin(2 * theta) / (4 * sy**2)
        c = sin_theta**2 / (2 * sx**2) + cos_theta**2 / (2 * sy**2)
        
        # Calculate exponential term
        exp_term = torch.exp(-(a * self.x_grid**2 + 2 * b * self.xypod + c * self.y_grid**2))
        
        if amplitude is not None:
            amplitude = amplitude.view(1, 1, -1)
            filters = amplitude * exp_term
        else:
            filters = exp_term / (2 * (sx + sy))
            
        return filters.permute(2, 0, 1).unsqueeze(1).contiguous()

    def forward(self, x):
        filters = self.get_filter()
        return F.conv2d(x, filters, padding=self.padding, groups=x.size(1))

class Gaussian3DIsotropic(Gaussian3DBase):
    """Three dimensional isotropic Gaussian for volumes processing"""
    def __init__(self, w, in_channels, depth, n_gaussian=1, learn_amplitude=False):
        super(Gaussian3DIsotropic, self).__init__(w, in_channels * n_gaussian, depth)
        self.in_channels = in_channels
        self.n_gaussian = n_gaussian
        
        # Initialize parameters with proper dimensions
        self.s = Parameter(torch.ones(in_channels * n_gaussian).float())  # sigma for x,y
        self.sz = Parameter(torch.ones(in_channels * n_gaussian).float())  # sigma for z
        
        if learn_amplitude:
            self.amplitude = Parameter(torch.ones(in_channels * n_gaussian).float())
        else:
            self.register_buffer('amplitude', torch.ones(in_channels * n_gaussian))
            
    def weights_init(self, s, sz):
        if self.n_gaussian > 1:
            self.s.data = torch.linspace(0.5, 1.5, self.n_gaussian).repeat(self.in_channels).to(self.s.device) + s
            self.sz.data = torch.linspace(0.5, 1.5, self.n_gaussian).repeat(self.in_channels).to(self.sz.device) + sz
        else: 
            self.s.data.fill_(1.)
            self.sz.data.fill_(1.)
            
        if hasattr(self, 'amplitude') and self.amplitude is not None:
            self.amplitude.data.fill_(1.)

    def get_filter(self, s=None, sz=None, amplitude=None):
        if s is None:
            s = self.s
        if sz is None:
            sz = self.sz
        if amplitude is None:
            amplitude = self.amplitude if hasattr(self, 'amplitude') else None

        s = s.abs() + 1e-8
        sz = sz.abs() + 1e-8
        
        # Reshape parameters for proper broadcasting
        s = s.view(1, 1, 1, -1)  # Shape: (1, 1, 1, in_channels*n_gaussian)
        sz = sz.view(1, 1, 1, -1)
        
        # Calculate exponential term
        exp_term = torch.exp(-(self.x_grid**2 + self.y_grid**2)/(2 * s**2) - self.z_grid**2/(2 * sz**2))
        
        if amplitude is not None:
            amplitude = amplitude.view(1, 1, 1, -1)
            filters = amplitude * exp_term
        else:
            filters = exp_term / (2 * (s + sz))
            
        # Reshape to (out_channels, 1, depth, kernel_size, kernel_size)
        return filters.permute(3, 0, 1, 2).unsqueeze(1).contiguous()

    def forward(self, x):
        filters = self.get_filter()
        return F.conv3d(x, filters, padding=(self.z_padding, self.padding, self.padding), groups=x.size(1))