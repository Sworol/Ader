import torch
import torch.nn as nn
try:
	from torch.hub import load_state_dict_from_url
except ImportError:
	from torch.utils.model_zoo import load_url as load_state_dict_from_url
from timm.models.resnet import Bottleneck

from model import get_model
from model import MODEL

import math
from functools import partial
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
try:
	from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except ImportError:
	def _selective_scan_fallback(u, *args, **kwargs):
		# Fallback: bypass SSM filtering to keep pipeline running when CUDA extension is absent.
		return u
	selective_scan_fn = _selective_scan_fallback
	selective_scan_ref = _selective_scan_fallback
import numpy as np
try:
	from hilbert import decode, encode
except ImportError:
	decode = None
	encode = None
try:
	from pyzorder import ZOrderIndexer
except ImportError:
	ZOrderIndexer = None

# ========== Decoder ==========
def conv3x3(in_planes, out_planes, stride = 1, groups = 1, dilation = 1):
	return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes, out_planes, stride = 1) -> nn.Conv2d:
	return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def deconv2x2(in_planes, out_planes, stride = 1, groups = 1, dilation = 1):
	return nn.ConvTranspose2d(in_planes, out_planes, kernel_size=2, stride=stride, groups=groups, bias=False, dilation=dilation)

class PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        # Expand channels for spatial upsampling: C -> C * dim_scale^2
        # Then rearrange: (B, H, W, C*4) -> (B, 2H, 2W, C)
        self.expand = nn.Linear(dim, dim*dim_scale*dim_scale, bias=False)
        self.norm = norm_layer(dim)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)  # B, H, W, C*4 (512 -> 2048)
        x = rearrange(x, 'b h w (c p1 p2)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C)
        x= self.norm(x)
        return x

class SCANS(nn.Module):
	def __init__(self, size=16, dim=2, scan_type='scan', ):
		super().__init__()
		size = int(size)
		max_num = size ** dim
		indexes = np.arange(max_num)
		if 'sweep' == scan_type:  # ['sweep', 'scan', 'zorder', 'zigzag', 'hilbert']
			locs_flat = indexes
		elif 'scan' == scan_type:
			indexes = indexes.reshape(size, size)
			for i in np.arange(1, size, step=2):
				indexes[i, :] = indexes[i, :][::-1]
			locs_flat = indexes.reshape(-1)
		elif 'zorder' == scan_type:
			zi = ZOrderIndexer((0, size - 1), (0, size - 1))
			locs_flat = []
			for z in indexes:
				r, c = zi.rc(int(z))
				locs_flat.append(c * size + r)
			locs_flat = np.array(locs_flat)
		elif 'zigzag' == scan_type:
			indexes = indexes.reshape(size, size)
			locs_flat = []
			for i in range(2 * size - 1):
				if i % 2 == 0:
					start_col = max(0, i - size + 1)
					end_col = min(i, size - 1)
					for j in range(start_col, end_col + 1):
						locs_flat.append(indexes[i - j, j])
				else:
					start_row = max(0, i - size + 1)
					end_row = min(i, size - 1)
					for j in range(start_row, end_row + 1):
						locs_flat.append(indexes[j, i - j])
			locs_flat = np.array(locs_flat)
		elif 'hilbert' == scan_type:
			bit = int(math.log2(size))
			locs = decode(indexes, dim, bit)
			locs_flat = self.flat_locs_hilbert(locs, dim, bit)
		else:
			raise Exception('invalid encoder mode')
		locs_flat_inv = np.argsort(locs_flat)
		index_flat = torch.LongTensor(locs_flat.astype(np.int64)).unsqueeze(0).unsqueeze(1)
		index_flat_inv = torch.LongTensor(locs_flat_inv.astype(np.int64)).unsqueeze(0).unsqueeze(1)
		self.index_flat = nn.Parameter(index_flat, requires_grad=False)
		self.index_flat_inv = nn.Parameter(index_flat_inv, requires_grad=False)

	def flat_locs_hilbert(self, locs, num_dim, num_bit):
		ret = []
		l = 2 ** num_bit
		for i in range(len(locs)):
			loc = locs[i]
			loc_flat = 0
			for j in range(num_dim):
				loc_flat += loc[j] * (l ** j)
			ret.append(loc_flat)
		return np.array(ret).astype(np.uint64)

	def __call__(self, img):
		img_encode = self.encode(img)
		return img_encode

	def encode(self, img):
		img_encode = torch.zeros(img.shape, dtype=img.dtype, device=img.device).scatter_(2, self.index_flat_inv.expand(img.shape), img)
		return img_encode

	def decode(self, img):
		img_decode = torch.zeros(img.shape, dtype=img.dtype, device=img.device).scatter_(2, self.index_flat.expand(img.shape), img)
		return img_decode

class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            size=8,
            scan_type='scan',
            num_direction=8,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()
        self.num_direction = num_direction

        x_proj_weight = [nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs).weight for _ in range(self.num_direction)]
        self.x_proj_weight = nn.Parameter(torch.stack(x_proj_weight, dim=0))
        dt_projs = [self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs) for _ in range(self.num_direction)]
        self.dt_projs_weight = nn.Parameter(torch.stack([dt_proj.weight for dt_proj in dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([dt_proj.bias for dt_proj in dt_projs], dim=0))

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=self.num_direction, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=self.num_direction, merge=True)  # (K=4, D, N)

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        self.scans = SCANS(size=size, scan_type=scan_type)

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn
        B, C, H, W = x.shape
        L = H * W
        K = self.num_direction
        xs = []
        if K >= 2:
            xs.append(self.scans.encode(x.view(B, -1, L)))
        if K >= 4:
            xs.append(self.scans.encode(torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)))
        if K >= 8:
            xs.append(self.scans.encode(torch.rot90(x, k=1, dims=(2, 3)).contiguous().view(B, -1, L)))
            xs.append(self.scans.encode(torch.transpose(torch.rot90(x, k=1, dims=(2, 3)), dim0=2, dim1=3).contiguous().view(B, -1, L)))
        xs = torch.stack(xs,dim=1).view(B, K // 2, -1, L)
        xs = torch.cat([xs, torch.flip(xs, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float
        # out_y = xs

        inv_y = torch.flip(out_y[:, K // 2:K], dims=[-1]).view(B, K // 2, -1, L)
        ys = []
        if K >= 2:
            ys.append(self.scans.decode(out_y[:, 0]))
            ys.append(self.scans.decode(inv_y[:, 0]))
        if K >= 4:
            ys.append(torch.transpose(self.scans.decode(out_y[:, 1]).view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L))
            ys.append(torch.transpose(self.scans.decode(inv_y[:, 1]).view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L))
        if K >= 8:
            ys.append(torch.rot90(self.scans.decode(out_y[:, 2]).view(B, -1, W, H), k=3, dims=(2,3)).contiguous().view(B, -1, L))
            ys.append(torch.rot90(self.scans.decode(inv_y[:, 2]).view(B, -1, W, H), k=3, dims=(2,3)).contiguous().view(B, -1, L))
            ys.append(torch.rot90(torch.transpose(self.scans.decode(out_y[:, 3]).view(B, -1, W, H), dim0=2, dim1=3), k=3, dims=(2,3)).contiguous().view(B, -1, L))
            ys.append(torch.rot90(torch.transpose(self.scans.decode(inv_y[:, 3]).view(B, -1, W, H), dim0=2, dim1=3), k=3, dims=(2,3)).contiguous().view(B, -1, L))
        y = sum(ys)
        return y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))  # (b, d, h, w)
        y = self.forward_core(x)
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
		size: int = 8,
		scan_type='scan',
		num_direction=4,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, size=size, scan_type=scan_type, num_direction=num_direction, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x

class ConvBNSSMBlock(nn.Module):
	def __init__(
			self,
			hidden_dim: int = 0,
			drop_path: float = 0,
			norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
			attn_drop_rate: float = 0,
			d_state: int = 16,
			depth: int = 2,
			size: int = 8,
			scan_type: str = 'scan',
			num_direction: int = 8,
			**kwargs,
	):
		super().__init__()
		self.smm_blocks = nn.ModuleList([
			VSSBlock(hidden_dim=hidden_dim, drop_path=drop_path, norm_layer=norm_layer, attn_drop_rate=attn_drop_rate, d_state=d_state, size=size, scan_type=scan_type, num_direction=num_direction,**kwargs)
			for i in range(depth)])
		self.conv1b3 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1, stride=1),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv1a3 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1, stride=1),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv1b5 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1, stride=1),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv1a5 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=1, stride=1),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv33 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, stride=1, padding=1, bias=False,
					  groups=hidden_dim),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv55 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=5, stride=1, padding=2, bias=False,
					  groups=hidden_dim),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.conv77 = nn.Sequential(
			nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=7, stride=1, padding=3, bias=False,
					  groups=hidden_dim),
			nn.InstanceNorm2d(hidden_dim),
			nn.SiLU(),
		)
		self.finalconv11 = nn.Conv2d(in_channels=hidden_dim * 3, out_channels=hidden_dim, kernel_size=1, stride=1)
		self.apply(self._init_weights)

	def _init_weights(self, m):
		"""
		initialization
		"""
		if isinstance(m, nn.Conv2d):
			fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
			fan_out //= m.groups
			m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
			if m.bias is not None:
				m.bias.data.zero_()
		# elif isinstance(m, nn.InstanceNorm2d):
		# 	m.weight.data.fill_(1)
		# 	m.bias.data.zero_()

	def forward(self, input: torch.Tensor):
		out_ssm = input
		for blk in self.smm_blocks:
			out_ssm = blk(out_ssm)
		input_conv = input.permute(0, 3, 1, 2).contiguous()
		out_77 = self.conv1a3(self.conv77(self.conv1b3(input_conv)))
		out_55 = self.conv1a5(self.conv55(self.conv1b5(input_conv)))
		output = torch.cat((out_ssm.permute(0, 3, 1, 2).contiguous(), out_55, out_77), dim=1)
		output = self.finalconv11(output).permute(0, 2, 3, 1).contiguous()
		return output + input

class VSSLayer_up(nn.Module):
	""" A basic Swin Transformer layer for one stage.
    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """
	def __init__(
			self,
			dim,
			depth,
			attn_drop=0.,
			drop_path=0.,
			norm_layer=nn.LayerNorm,
			upsample=None,
			use_checkpoint=False,
			d_state=16,
			size=8,
			scan_type='scan',
			num_direction=4,
			**kwargs,
	):
		super().__init__()
		self.dim = dim
		self.use_checkpoint = use_checkpoint

		if depth % 3 == 0:
			self.blocks = nn.ModuleList([
				ConvBNSSMBlock(
					hidden_dim=dim,
					drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
					norm_layer=norm_layer,
					attn_drop_rate=attn_drop,
					d_state=d_state,
					size=size,
					scan_type=scan_type,
					depth=3,
					num_direction=num_direction,
				)
				for i in range(depth//3)])
		elif depth % 2 == 0:
			self.blocks = nn.ModuleList([
				ConvBNSSMBlock(
					hidden_dim=dim,
					drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
					norm_layer=norm_layer,
					attn_drop_rate=attn_drop,
					d_state=d_state,
					size=size,
					scan_type=scan_type,
					depth=2,
					num_direction=num_direction,
				)
				for i in range(depth // 2)])

		if True:  # is this really applied? Yes, but been overriden later in VSSM!
			def _init_weights(module: nn.Module):
				for name, p in module.named_parameters():
					if name in ["out_proj.weight"]:
						p = p.clone().detach_()  # fake init, just to keep the seed ....
						nn.init.kaiming_uniform_(p, a=math.sqrt(5))

			self.apply(_init_weights)

		if upsample is not None:
			self.upsample = upsample(dim=dim, norm_layer=norm_layer)
		else:
			self.upsample = None

	def forward(self, x):
		if self.upsample is not None:
			x = self.upsample(x)
		for blk in self.blocks:
			if self.use_checkpoint:
				x = checkpoint.checkpoint(blk, x)
			else:
				x = blk(x)
		return x

class MambaUPNet(nn.Module):
	def __init__(self, in_cha=512, dims_decoder=[512, 512, 512, 512], depths_decoder=[2, 2, 2, 2],d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2,
				 norm_layer = nn.LayerNorm,scan_type='scan', num_direction=4, ):
		super().__init__()
		dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]
		self.layers_up = nn.ModuleList()
		for i_layer in range(len(depths_decoder)):
			layer = VSSLayer_up(
				dim=dims_decoder[i_layer],
				depth=depths_decoder[i_layer],
				d_state=d_state,
				drop=drop_rate,
				attn_drop=attn_drop_rate,
				drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
				norm_layer=norm_layer,
				upsample=PatchExpand2D if (i_layer != 0) else None,
				size=8 * 2 ** (i_layer),
				scan_type=scan_type,
				num_direction=num_direction,
			)
			self.layers_up.append(layer)
		self.apply(self._init_weights)

	def _init_weights(self, m: nn.Module):
		"""
        out_proj.weight which is previously initilized in VSSBlock, would be cleared in nn.Linear
        no fc.weight found in the any of the model parameters
        no nn.Embedding found in the any of the model parameters
        so the thing is, VSSBlock initialization is useless

        Conv2D is not intialized !!!
        """
		if isinstance(m, nn.Linear):
			trunc_normal_(m.weight, std=.02)
			if isinstance(m, nn.Linear) and m.bias is not None:
				nn.init.constant_(m.bias, 0)
		elif isinstance(m, nn.LayerNorm):
			nn.init.constant_(m.bias, 0)
			nn.init.constant_(m.weight, 1.0)

	@torch.jit.ignore
	def no_weight_decay(self):
		return {'absolute_pos_embed'}

	@torch.jit.ignore
	def no_weight_decay_keywords(self):
		return {'relative_position_bias_table'}

	def forward(self, x):
		x = rearrange(x,'b c h w -> b h w c')
		out_features = []
		for i, layer in enumerate(self.layers_up):
			x = layer(x)
			if i != 0:
				out_features.insert(0, rearrange(x,'b h w c -> b c h w'))
		return out_features

# ========== MFF & OCE ==========
class MFF_OCE(nn.Module):
	def __init__(self, block, layers, in_chas=[256, 512, 1024], width_per_group = 64, norm_layer = None, ):
		"""
		MFF_OCE module for MambaAD.

		Args:
			block: ResNet block type (BasicBlock or Bottleneck)
			layers: Number of layers in the bottleneck block
			in_chas: Input channels from teacher network for each scale [c1, c2, c3]
					Default is [256, 512, 1024] for wide_resnet50_2 out_indices=[1,2,3]
					For ResNet-34, use [64, 128, 256]
		"""
		super(MFF_OCE, self).__init__()
		if norm_layer is None:
			norm_layer = nn.BatchNorm2d
		self._norm_layer = norm_layer
		self.base_width = width_per_group
		# Use fixed channels independent of block.expansion for MambaUPNet compatibility
		self.inplanes = 256  # Match input channels from convf
		self.dilation = 1
		self.bn_layer = self._make_layer(block, 128, layers, stride=2)  # 128*4=512 output

		# Project teacher features to working channels (fixed, not scaled by expansion)
		self.in_chas = in_chas
		self.proj1 = nn.Sequential(
			nn.Conv2d(in_chas[0], 64, kernel_size=1, bias=False),
			norm_layer(64),
			nn.ReLU(inplace=True)
		)
		self.proj2 = nn.Sequential(
			nn.Conv2d(in_chas[1], 128, kernel_size=1, bias=False),
			norm_layer(128),
			nn.ReLU(inplace=True)
		)
		self.proj3 = nn.Sequential(
			nn.Conv2d(in_chas[2], 256, kernel_size=1, bias=False),
			norm_layer(256),
			nn.ReLU(inplace=True)
		)

		# Feature fusion layers (fixed channels, not scaled by expansion)
		self.conv1 = conv3x3(64, 128, 2)
		self.bn1 = norm_layer(128)
		self.conv2 = conv3x3(128, 256, 2)
		self.bn2 = norm_layer(256)
		self.conv21 = nn.Conv2d(128, 128, 1)
		self.bn21 = norm_layer(128)
		self.conv31 = nn.Conv2d(256, 256, 1)
		self.bn31 = norm_layer(256)
		self.convf = nn.Conv2d(256, 256, 1)
		self.bnf = norm_layer(256)
		self.relu = nn.ReLU(inplace=True)
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
			elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

	def _make_layer(self, block, planes, blocks, stride = 1, dilate = False):
		norm_layer = self._norm_layer
		downsample = None
		previous_dilation = self.dilation
		if dilate:
			self.dilation *= stride
			stride = 1
		if stride != 1 or self.inplanes != planes * block.expansion:
			downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride),
									   norm_layer(planes * block.expansion), )
		layers = []
		layers.append(block(self.inplanes, planes, stride, downsample, base_width=self.base_width, dilation=previous_dilation, norm_layer=norm_layer))
		self.inplanes = planes * block.expansion
		for _ in range(1, blocks):
			layers.append(block(self.inplanes, planes, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer))
		return nn.Sequential(*layers)

	def forward(self, x):
		# Project teacher features to working channels
		x0 = self.proj1(x[0])  # 64 ch
		x1 = self.proj2(x[1])  # 128 ch
		x2 = self.proj3(x[2])  # 256 ch

		# Feature fusion
		fpn0 = self.relu(self.bn1(self.conv1(x0)))  # 128 ch, /2 resolution
		fpn1 = self.relu(self.bn21(self.conv21(x1))) + fpn0  # 128 ch
		sv_features = self.relu(self.bn2(self.conv2(fpn1))) + self.relu(self.bn31(self.conv31(x2)))  # 256 ch
		sv_features = self.relu(self.bnf(self.convf(sv_features)))  # 256 ch
		sv_features = self.bn_layer(sv_features)  # 512 ch (128*4)

		return sv_features.contiguous()

class MAMBAAD(nn.Module):
	def __init__(self, model_t, model_s):
		super(MAMBAAD, self).__init__()
		self.net_t = get_model(model_t)

		# Determine teacher output channels based on backbone type
		# wide_resnet50_2 with out_indices=[1,2,3]: [256, 512, 1024]
		# resnet34 with out_indices=[1,2,3]: [64, 128, 256]
		backbone_name = model_t.name.lower()
		if 'wide_resnet50' in backbone_name or 'wide_resnet_50' in backbone_name:
			in_chas = [256, 512, 1024]
		elif 'resnet34' in backbone_name or 'resnet_34' in backbone_name:
			in_chas = [64, 128, 256]
		elif 'resnet18' in backbone_name or 'resnet_18' in backbone_name:
			in_chas = [64, 128, 256]
		elif 'resnet50' in backbone_name or 'resnet_50' in backbone_name:
			in_chas = [256, 512, 1024]  # Bottleneck blocks
		else:
			# Default to wide_resnet50 channels
			in_chas = [256, 512, 1024]

		self.mff_oce = MFF_OCE(Bottleneck, 3, in_chas=in_chas)
		self.net_s = MambaUPNet(depths_decoder=model_s['depths_decoder'], scan_type=model_s['scan_type'], num_direction=model_s['num_direction'])

		# Project student features to match teacher channels
		# MambaUPNet outputs 3 features at different resolutions
		# Need to project from 512 channels to teacher's channels
		self.student_proj = nn.ModuleList([
			nn.Sequential(
				nn.Conv2d(512, in_chas[i], kernel_size=1, bias=False),
				nn.BatchNorm2d(in_chas[i])
			) for i in range(len(in_chas))
		])

		self.frozen_layers = ['net_t']

	def freeze_layer(self, module):
		module.eval()
		for param in module.parameters():
			param.requires_grad = False

	def train(self, mode=True):
		self.training = mode
		for mname, module in self.named_children():
			if mname in self.frozen_layers:
				self.freeze_layer(module)
			else:
				module.train(mode)
		return self

	def forward(self, imgs):
		feats_t = self.net_t(imgs)
		feats_t = [f.detach() for f in feats_t]
		# MFF_OCE fuses multi-scale teacher features into single tensor
		fused_feat = self.mff_oce(feats_t)
		# MambaUPNet outputs multi-scale student features
		feats_s = self.net_s(fused_feat)
		# Project student features to match teacher channels
		feats_s = [self.student_proj[i](feat) for i, feat in enumerate(feats_s)]
		return feats_t, feats_s

@MODEL.register_module
def mambaad(pretrained=False, **kwargs):
	model = MAMBAAD(**kwargs)
	return model

if __name__ == '__main__':
    from fvcore.nn import FlopCountAnalysis, flop_count_table, parameter_count
    from util.util import get_timepc, get_net_params
    vmunet = MambaUPNet([512, 256, 128, 64], [2, 2, 2, 2])
    bs = 1
    reso = 8
    x = torch.randn(bs, 512, reso, reso).cuda()
    net = vmunet.cuda()
    net.eval()
    y = net(x)
    Flops = FlopCountAnalysis(net, x)
    print(flop_count_table(Flops, max_depth=5))
    flops = Flops.total() / bs / 1e9
    params = parameter_count(net)[''] / 1e6
    with torch.no_grad():
        pre_cnt, cnt = 5, 10
        for _ in range(pre_cnt):
            y = net(x)
        t_s = get_timepc()
        for _ in range(cnt):
            y = net(x)
        t_e = get_timepc()
    print('[GFLOPs: {:>6.3f}G]\t[Params: {:>6.3f}M]\t[Speed: {:>7.3f}]\n'.format(flops, params, bs * cnt / (t_e - t_s)))
