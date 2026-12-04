import torch
import torch.nn as nn
import torch.nn.functional as F
import math

try:
    from sam2.modeling.backbones.utils import window_unpartition, window_partition
except:
    from .sam2.modeling.backbones.utils import window_unpartition, window_partition

class HiC_LoRA(nn.Module):
    def __init__(self, dim, num_slice=20, rank=16, inner_rank=4):
        super().__init__()
        self.rank = rank
        self.inner_rank = inner_rank
        self.num_slice = num_slice
        
        # static weight 
        self.linear_a = nn.Linear(dim, rank, bias=False)
        self.linear_b = nn.Linear(rank, dim, bias=False)

        self.middim = dim // 6
        self.context_compress = nn.Linear(dim, self.middim)
        
        # Context: Center(rank) + Region(rank) + Global(rank)
        context_dim = self.middim * 3
        self.context_norm = nn.LayerNorm(context_dim)
        
        # Dynamic Parameter Generation
        hidden_dim = int(context_dim * 2)
        self.to_uv = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank * inner_rank * 2)
        )
        
        self.gate = nn.Linear(context_dim, rank)
        
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.linear_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b.weight)
        # Dynamic Parameter Generation
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.normal_(self.to_uv[-1].weight, std=1e-3)
        nn.init.zeros_(self.to_uv[-1].bias)

    def forward(self, x):
        BD, H, W, C = x.shape
        B = BD // self.num_slice
        N_all = BD * H * W
        
        x_comp = self.context_compress(x)  # (BD, H, W, rank)
        
        # (BD, H, W, rank) -> (B, D, H, W, rank) -> (B, rank, D, H, W)
        feat_5d = x_comp.view(B, self.num_slice, H, W, self.middim).permute(0, 4, 1, 2, 3).contiguous()
        
        # Region Context
        region_anchor = F.avg_pool3d(feat_5d, kernel_size=3, stride=1, padding=1)
        region_anchor = region_anchor.permute(0, 2, 3, 4, 1).reshape(N_all, self.middim)
        
        # Global Context
        global_anchor = feat_5d.mean(dim=(2, 3, 4), keepdim=True) # (B, rank, 1, 1, 1)
        global_anchor = global_anchor.expand(-1, -1, self.num_slice, H, W)
        global_anchor = global_anchor.permute(0, 2, 3, 4, 1).reshape(N_all, self.middim)
        
        context = torch.cat([
            x_comp.reshape(N_all, self.middim), 
            region_anchor, 
            global_anchor
        ], dim=-1)
        context = self.context_norm(context) 

        # Dynamic Parameter Generation
        uv_raw = self.to_uv(context)
        # print(uv_raw.shape)
        u_raw, v_raw = torch.chunk(uv_raw, 2, dim=-1)
        u = torch.tanh(u_raw.reshape(N_all, self.rank, self.inner_rank))
        v = torch.tanh(v_raw.reshape(N_all, self.rank, self.inner_rank))

        # Low-Rank Adaptation 
        x_low = self.linear_a(x).reshape(N_all, self.rank) # (N_all, rank)
        
        # Dynamic Transformation: delta = u * (v^T * x_low)
        # v.transpose: (N_all, inner, rank) | x_low: (N_all, rank, 1)
        x_proj = torch.bmm(v.transpose(-1, -2), x_low.unsqueeze(-1)) # (N_all, inner, 1)
        delta = torch.bmm(u, x_proj).squeeze(-1) # (N_all, rank)

        g = torch.sigmoid(self.gate(context))
        
        res = x_low + g * delta
        
        out = self.linear_b(res).view(BD, H, W, -1)
        
        return out
    

class HiCLoRA_qkv(nn.Module):
    def __init__(
            self, 
            qkv,
            num_slice,                 
            rank,
            inner_rank,
            window_size,
            pad_hw,
            hw,
            is_partition=True,
        ):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.num_slice = num_slice
        self.rank = rank

        self.is_partition = is_partition
        self.window_size = window_size
        self.pad_hw = pad_hw
        self.hw = hw       

        self.lora_q = HiC_LoRA(self.dim, num_slice, rank, inner_rank)
        self.lora_v = HiC_LoRA(self.dim, num_slice, rank, inner_rank)

        self.alpha_q = nn.Parameter(torch.zeros(1))
        self.alpha_v = nn.Parameter(torch.zeros(1))

    def forward(self, x, domain=None):
        # shape of x: (B * num_windows, h, w, dim)
        qkv_out = self.qkv(x)

        if domain == "patient":  # image encoder need to be finetuned
            if self.is_partition:
                x = window_unpartition(x, self.window_size, self.pad_hw, self.hw)
            else:
                x = x

            delta_q = self.lora_q(x)
            delta_v = self.lora_v(x)

            if self.is_partition:
                delta_q, _ = window_partition(delta_q, self.window_size)
                delta_v, _ = window_partition(delta_v, self.window_size)
            
            qkv_out[..., :self.dim] += self.alpha_q * delta_q
            qkv_out[..., -self.dim:] += self.alpha_v * delta_v
        
        return qkv_out