import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class SGIB(nn.Module):
    def __init__(self, channels, D=20, window_size=5, heads=2):
        super().__init__()
        self.D = D
        self.w = window_size
        self.channels = channels
        
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.compress_node = nn.Linear(channels * 2, channels)
        
        self.gnn = GATConv(channels, channels // heads, heads=heads, edge_dim=1)
        
        self.norm = nn.GroupNorm(8, channels)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1)

        edge_index, edge_dist = self._precompute_graph(D, window_size)
        self.register_buffer('static_edge_index', edge_index)
        self.register_buffer('static_edge_dist', edge_dist)

    def _precompute_graph(self, D, W):
        edges, dists = [], []
        for i in range(D):
            start = max(0, i - W // 2)
            end = min(D, i + W // 2 + 1)
            for j in range(start, end):
                if i != j:
                    edges.append([i, j])
                    dists.append([1.0 / abs(i - j)])
                    # dists.append([1.0])
        return torch.tensor(edges).t().contiguous(), torch.tensor(dists).float()

    def _get_batched_graph(self, B):
        E_single = self.static_edge_index.shape[1]
        offsets = torch.arange(B, device=self.static_edge_index.device).view(B, 1, 1) * self.D
        batched_index = self.static_edge_index.unsqueeze(0).repeat(B, 1, 1) + offsets
        batched_index = batched_index.transpose(0, 1).reshape(2, -1)
        batched_dist = self.static_edge_dist.repeat(B, 1)
        return batched_index, batched_dist

    def forward(self, x):
        B, C, D, H, W = x.shape
        x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        
        attn_map = self.spatial_attn(x_reshaped) 
        x_weighted = (x_reshaped * attn_map).sum(dim=(2, 3)) / (attn_map.sum(dim=(2, 3)) + 1e-6)
        x_max, _ = torch.max(x_reshaped.view(B * D, C, -1), dim=-1)
        x_nodes = self.compress_node(torch.cat([x_weighted, x_max], dim=-1))
        
        edge_index, edge_dist = self._get_batched_graph(B)
        x_graph = self.gnn(x_nodes, edge_index, edge_attr=edge_dist)
        
        x_graph = x_graph.view(B, D, C).permute(0, 2, 1)
        x_context = self.norm(x_graph).view(B, C, D, 1, 1)
        
        out = x + x * torch.sigmoid(x_context)
        return self.proj_out(out)
    

class ISAM(nn.Module):
    def __init__(self, blk, compressed_dim=64, D=20, D_window_size=5, D_heads=2):
        super().__init__()
        self.block = blk
        dim = blk.mlp.layers[1].out_features
        self.D = D
        self.compressed_dim = compressed_dim
        
        self.down_proj = nn.Sequential(
            nn.Conv3d(dim, compressed_dim, kernel_size=1),  
            nn.ReLU(inplace=True)
        )

        self.sgib = SGIB(
            channels=compressed_dim,
            D=D,
            window_size=D_window_size,
            heads=D_heads
        )

        self.up_proj = nn.Conv3d(compressed_dim, dim, kernel_size=1)

        self.gamma_gen = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x, domain=None):
        if domain == "patient":  # image encoder need to be finetuned
            x = self.block(x, domain) 

            bd, h, w, c = x.shape
            x3d = x.view(-1, self.D, h, w, c).permute(0, 4, 1, 2, 3).contiguous()

            x3d = self.down_proj(x3d)
            d_out = self.sgib(x3d)
            x3d = self.up_proj(d_out)

            # b, h, w, c = x_block.shape
            x3d = x3d.permute(0, 2, 3, 4, 1).contiguous().view(bd, h, w, c)

            hw_feat = x.permute(0, 3, 1, 2).contiguous()
            gamma = self.gamma_gen(hw_feat)
            gamma = gamma.permute(0, 2, 3, 1).contiguous()

            out = x + x3d * gamma

        else:
            out = self.block(x, domain)

        return out