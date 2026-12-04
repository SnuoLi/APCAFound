import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

try:
    from sam2.build_sam import build_sam2
    from decoder3d import Mask_decoder3d
    from hiclora import HiCLoRA_qkv
    from isam import ISAM
except:
    from .sam2.build_sam import build_sam2
    from .decoder3d import Mask_decoder3d
    from .hiclora import HiCLoRA_qkv
    from .isam import ISAM


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.linear = linear
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r

        self.lora_A = nn.Linear(linear.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, linear.out_features, bias=False)
  
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.linear.weight.requires_grad = False
        if linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.lora_B(self.lora_A(x)) * self.scale


class APCAFound(nn.Module):
    def __init__(
            self,
            config="sam2.1_hiera_t256.yaml",
            checkpoint="./pretrained_weights/MedSAM2_CTLesion.pt",
            slices_num=20,
            r_image_mid=8,
            r_image_inner=2,
            r_memory=4,
            alpha=8,
            adapter3d_dim=64,
            device='cpu',
    ):
        super().__init__()

        self.device = device
        model = build_sam2(config, checkpoint, device=device)

        for n, value in model.named_parameters():
            value.requires_grad = False 
            if 'memory_encoder.pix_feat_proj' in n:
                value.requires_grad = True
            if 'memory_encoder.fuser.layers' in n:
                value.requires_grad = True
            if 'memory_encoder.out_proj' in n:
                value.requires_grad = True

        self.is_partition_list = [True, True, True, True, True, False, True, False, True, False, True, True]
        self.window_size_list = [8, 8, 4, 4, 14, None, 14, None, 14, None, 14, 7]
        self.pad_hw_list = [(64, 64), (64, 64), (32, 32), (32, 32), (28, 28), None, (28, 28), None, (28, 28), None, (28, 28), (14, 14)]
        self.hw_list = [(64, 64), (64, 64), (32, 32), (32, 32), (16, 16), None, (16, 16), None, (16, 16), None, (16, 16), (8, 8)]

        blocks = nn.ModuleList()
        for block in model.image_encoder.trunk.blocks:
            blocks.append(
                ISAM(block, adapter3d_dim, slices_num)
            )
        model.image_encoder.trunk.blocks = blocks

        for t_layer_i, blk in enumerate(model.image_encoder.trunk.blocks):
            w_qkv_linear = blk.block.attn.qkv
            self.dim = w_qkv_linear.in_features

            blk.block.attn.qkv = HiCLoRA_qkv(
                w_qkv_linear,
                slices_num,
                r_image_mid,
                r_image_inner,
                window_size=self.window_size_list[t_layer_i],
                pad_hw=self.pad_hw_list[t_layer_i],
                hw=self.hw_list[t_layer_i],
                is_partition=self.is_partition_list[t_layer_i]
            )

        for layer in model.memory_attention.layers:
            # self attention
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r_memory, alpha)
            layer.self_attn.k_proj = LoRALinear(layer.self_attn.k_proj, r_memory, alpha)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r_memory, alpha)
            layer.self_attn.out_proj = LoRALinear(layer.self_attn.out_proj, r_memory, alpha)

            # cross attention (image)
            layer.cross_attn_image.q_proj = LoRALinear(layer.cross_attn_image.q_proj, r_memory, alpha)
            layer.cross_attn_image.k_proj = LoRALinear(layer.cross_attn_image.k_proj, r_memory, alpha)
            layer.cross_attn_image.v_proj = LoRALinear(layer.cross_attn_image.v_proj, r_memory, alpha)
            layer.cross_attn_image.out_proj = LoRALinear(layer.cross_attn_image.out_proj, r_memory, alpha)

            layer.linear1 = LoRALinear(layer.linear1, r_memory, alpha)
            layer.linear2 = LoRALinear(layer.linear2, r_memory, alpha)

        del model.sam_prompt_encoder
        del model.sam_mask_decoder
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.mask_downsample
        
        self.model = model

        self.decoder = Mask_decoder3d(256, 2)


    def reset_parameters(self) -> None:
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)


    def forward(self, image_batch, atlas_features=None):
        # print(image_batch.shape)
        img = image_batch[:, 0:1]
        atlas = image_batch[:, 1:2] if image_batch.shape[1]>1 else None

        # Prepate for images encoding
        b, c, d, h, w = img.shape
        img = img.repeat(1, 3, 1, 1, 1) 
        img = img.permute(0, 2, 1, 3, 4)  # (b, d, c, h, w)
        img = img.contiguous().view(b*d, 3, h, w)

        # Encode images
        backbone_out = self.model.forward_image(img, "patient")  # b*d,c,h,w
        _, vision_feats, vision_pos_embeds, feat_sizes = self.model._prepare_backbone_features(backbone_out) # h*w, b*d, c

        # Prepare for memory attention
        c = self.model.hidden_dim # 256
        h, w = feat_sizes[-1] # 16

        # Use altas memoryif available, otherwise use empty memory
        if atlas is not None:
            b, c, d, h, w = atlas.shape
            atlas = atlas.repeat(1, 3, 1, 1, 1) 
            atlas = atlas.permute(0, 2, 1, 3, 4)  #(b, d, c, h, w)
            atlas = atlas.contiguous().view(b*d, 3, h, w)     
 
            atlas_backbone_out = self.model.image_encoder(atlas, "atlas") 
            atlas_features = atlas_backbone_out["backbone_fpn"][-1] 

            c = self.model.hidden_dim # 256
            h, w = feat_sizes[-1] # 16
    
            atlasmem_out = self.model.memory_encoder(
                atlas_features, None, skip_mask_sigmoid=True  # sigmoid already applied
            )
            memory_feat = atlasmem_out["vision_features"]  # b*d,c,h,w
            memory_feat = memory_feat.view(b*d, 64, h*w).permute(2, 0, 1).contiguous()
            memory_pos = atlasmem_out["vision_pos_enc"][0]
            memory_pos = memory_pos.view(b*d, 64, h*w).permute(2, 0, 1).contiguous()

            atlas_high_res_features = [
                a.view(b, d, -1, *s).permute(0, 2, 1, 3, 4).contiguous()
                for a, s in zip(atlas_backbone_out["backbone_fpn"][:-1], feat_sizes[:-1])
            ]
        else:
            # Use empty memory for single image without memory bank
            memory_feat = torch.zeros(h * w, b * d, 64, device=self.device)
            memory_pos = torch.zeros(h * w, b * d, 64, device=self.device)

        # Apply memory attention
        pix_feat_with_mem = self.model.memory_attention(
            curr=vision_feats[-1],  # hw,bd,c
            curr_pos=vision_pos_embeds[-1],  # hw,bd,c
            memory=memory_feat,  # hw, bd, c
            memory_pos=memory_pos,  # hw, bd, c 
            num_obj_ptr_tokens=0
        )  # h*w,bd,c

        backbone_features = pix_feat_with_mem.view(h, w, b, d, c).permute(2, 4, 3, 0, 1).contiguous()  # b,c,d,h,w


        # Prepare high resolution features if available
        if len(vision_feats) > 1:  # h*w,b*d,c -> b,c,d,h,w
            high_res_features = [
                x.view(*s, b, d, -1).permute(2, 4, 3, 0, 1).contiguous()
                for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
            ]
        else:
            high_res_features = None

        masks = self.decoder(backbone_features, high_res_features, atlas_high_res_features)

        return masks
    

if __name__ == "__main__":

    model = APCAFound()
    
    input_shape = (1, 2, 20, 256, 256)  # (batch_size, channels, depth, height, width)
    input_data = torch.randn(input_shape)

    for name, param in model.named_parameters():
        print(f"{name}, param.shape: {param.shape}, trainable or not: {param.requires_grad}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6}M")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params / 1e6}M")

    masks = model(input_data)
    print(masks.shape)