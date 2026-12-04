from typing import Tuple, Union

import torch
import torch.nn as nn

from monai.networks.blocks import UnetrPrUpBlock, UnetrUpBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock

class AIGM(nn.Module):
    def __init__(
            self, 
            in_channels, 
            out_channels, 
            alpha=0.3,
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
        ):
        super().__init__()
        self.alpha = alpha

        self.image_encoder = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.atlas_encoder = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        
        self.align = nn.Conv3d(out_channels, out_channels, 1)
        self.norm = nn.InstanceNorm3d(out_channels, affine=False)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(out_channels * 2, out_channels, 3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
        )

        self.gate_conv = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )
        

    def forward(self, feat, atlas):
        feat = self.image_encoder(feat)
        atlas = self.atlas_encoder(atlas)
        atlas = self.align(atlas)

        fusion_input = torch.cat([feat, atlas], dim=1)
        fusion = self.fusion_conv(fusion_input)

        diff = self.norm(feat) - self.norm(atlas)
        gate = self.gate_conv(diff)
        
        out = feat + gate * fusion
        
        return out


class Mask_decoder3d(nn.Module):
    def __init__(
            self,
            in_channels: int = 256,
            out_channels: int = 2,
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
    ) -> None:
        super().__init__()

        self.adaUp1 = AIGM(in_channels, in_channels // 8)
        self.adaUp2 = AIGM(in_channels, in_channels // 4)

        self.decoder5 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=in_channels // 2,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )

        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=in_channels // 2,
            out_channels=in_channels // 4,
            kernel_size=3,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=in_channels // 4,
            out_channels=in_channels // 8,
            kernel_size=3,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=in_channels // 8,
            out_channels=in_channels // 16,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=(1, 2, 2),
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.out = UnetOutBlock(spatial_dims=3, in_channels=in_channels // 16, out_channels=out_channels)  


    def forward(self, backbone_features, high_res_features, atlas_features):
        enc1 = self.adaUp1(high_res_features[0], atlas_features[0])

        # print(enc1.shape)

        enc2 = self.adaUp2(high_res_features[1], atlas_features[1])

        # print(enc2.shape)

        dec3 = self.decoder5(backbone_features)

        # print(dec3.shape)

        dec2 = self.decoder4(dec3, enc2)

        # print(dec2.shape)
        
        dec1 = self.decoder3(dec2, enc1)

        # print(dec1.shape)

        out = self.decoder2(dec1)

        # print(out.shape)

        logits = self.out(out)
        return logits


# if __name__ == '__main__':
    
