import torch.nn as nn
import torch.nn.functional as F
import torch
from math import sqrt
from einops import rearrange
import numbers
from sobel import SobelOperator
import numpy as np


def weight_init(module):
    for n, m in module.named_children():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Sequential):
            weight_init(m)
        elif isinstance(
            m,
            (
                nn.ReLU,
                nn.Sigmoid,
                nn.Softmax,
                nn.PReLU,
                nn.AdaptiveAvgPool2d,
                nn.AdaptiveMaxPool2d,
                nn.AdaptiveAvgPool1d,
                nn.Sigmoid,
                nn.Identity,
            ),
        ):
            pass
        else:
            m.initialize()


class CropLayer(nn.Module):
    #   E.g., (-1, 0) means this layer should crop the first and last rows of the feature map. And (0, -1) crops the first and last columns
    def __init__(self, crop_set):
        super(CropLayer, self).__init__()
        self.rows_to_crop = -crop_set[0]
        self.cols_to_crop = -crop_set[1]
        assert self.rows_to_crop >= 0
        assert self.cols_to_crop >= 0

    def forward(self, input):
        return input[
            :,
            :,
            self.rows_to_crop : -self.rows_to_crop,
            self.cols_to_crop : -self.cols_to_crop,
        ]


class asyConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        padding_mode="zeros",
        deploy=False,
    ):
        super(asyConv, self).__init__()
        self.deploy = deploy
        if deploy:
            self.fused_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(kernel_size, kernel_size),
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=True,
                padding_mode=padding_mode,
            )
            self.initialize()
        else:
            self.square_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(kernel_size, kernel_size),
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
                padding_mode=padding_mode,
            )
            self.square_bn = nn.BatchNorm2d(num_features=out_channels)

            center_offset_from_origin_border = padding - kernel_size // 2
            ver_pad_or_crop = (
                center_offset_from_origin_border + 1,
                center_offset_from_origin_border,
            )
            hor_pad_or_crop = (
                center_offset_from_origin_border,
                center_offset_from_origin_border + 1,
            )
            if center_offset_from_origin_border >= 0:
                self.ver_conv_crop_layer = nn.Identity()
                ver_conv_padding = ver_pad_or_crop
                self.hor_conv_crop_layer = nn.Identity()
                hor_conv_padding = hor_pad_or_crop
            else:
                self.ver_conv_crop_layer = CropLayer(crop_set=ver_pad_or_crop)
                ver_conv_padding = (0, 0)
                self.hor_conv_crop_layer = CropLayer(crop_set=hor_pad_or_crop)
                hor_conv_padding = (0, 0)
            self.ver_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 1),
                stride=stride,
                padding=ver_conv_padding,
                dilation=dilation,
                groups=groups,
                bias=False,
                padding_mode=padding_mode,
            )

            self.hor_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(1, 3),
                stride=stride,
                padding=hor_conv_padding,
                dilation=dilation,
                groups=groups,
                bias=False,
                padding_mode=padding_mode,
            )
            self.ver_bn = nn.BatchNorm2d(num_features=out_channels)
            self.hor_bn = nn.BatchNorm2d(num_features=out_channels)
            self.initialize()

    def forward(self, input):
        if self.deploy:
            return self.fused_conv(input)
        else:
            square_outputs = self.square_conv(input)
            square_outputs = self.square_bn(square_outputs)
            vertical_outputs = self.ver_conv_crop_layer(input)
            vertical_outputs = self.ver_conv(vertical_outputs)
            vertical_outputs = self.ver_bn(vertical_outputs)
            horizontal_outputs = self.hor_conv_crop_layer(input)
            horizontal_outputs = self.hor_conv(horizontal_outputs)
            horizontal_outputs = self.hor_bn(horizontal_outputs)
            return square_outputs + vertical_outputs + horizontal_outputs

    def initialize(self):
        weight_init(self)


class MFA(nn.Module):
    def __init__(self, x, y):
        super(MFA, self).__init__()
        self.asyConv = asyConv(x, y, kernel_size=3, padding=1)
        self.oriConv = nn.Conv2d(x, y, 3, padding=1)
        self.atrConv = nn.Sequential(
            nn.Conv2d(x, y, 3, dilation=2, padding=2), nn.BatchNorm2d(y), nn.PReLU()
        )
        self.weight_gen = nn.Conv2d(y * 3, 3, 1)  

    def forward(self, f):
        p1 = self.oriConv(f)
        p2 = self.asyConv(f)
        p3 = self.atrConv(f)
        weights = F.softmax(self.weight_gen(torch.cat([p1, p2, p3], 1)), dim=1)
        w1, w2, w3 = weights.chunk(3, 1)
        return w1 * p1 + w2 * p2 + w3 * p3


class BasicConv(nn.Module):
    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        relu=True,
        bn=True,
        bias=False,
    ):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.bn = (
            nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True)
            if bn
            else None
        )
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat(
            (torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1
        )


class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(
            2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False
        )

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        out = self.avg_pool(x).view(b, c)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out).view(b, c, 1, 1)
        out = x * out.expand_as(x)
        return out



class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(
            in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias
        )

    def forward(self, x):
        return self.proj(x)


class SplitPatchEmbed(nn.Module):
    def __init__(self, n_label=128, embed_dim=48, bias=False):
        super().__init__()
        self.n_label = n_label
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(
            n_label, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias
        )

    def forward(self, x):
        outputs = []
        for batch_dict in x:
            if not batch_dict:
                outputs.append(
                    torch.zeros(0, self.embed_dim, 1, 1, device=self.proj.weight.device)
                )
                continue


            valid_labels = [l for l in batch_dict.keys() if 0 <= l < self.n_label]
            if not valid_labels:
                sample = next(iter(batch_dict.values()))
                batch_size = sample.shape[0]
                H, W = sample.shape[-2], sample.shape[-1]
                zero_out = torch.zeros(
                    batch_size, self.embed_dim, H, W, device=self.proj.weight.device
                )
                outputs.append(zero_out)
                continue

            labels = sorted(valid_labels)
            features = []
            for l in labels:
                data = batch_dict[l]

                if isinstance(data, np.ndarray):
                    tensor = torch.from_numpy(data).float()
                else:
                    tensor = data.float()

                features.append(tensor.to(self.proj.weight.device))
            input_tensor = torch.cat(features, dim=1)  

            sub_kernel = self.proj.weight[:, labels, :, :]

            output = F.conv2d(
                input=input_tensor,
                weight=sub_kernel,
                bias=self.proj.bias,
                stride=1,
                padding=1,
            )
            outputs.append(output)

        return (
            torch.cat(outputs, dim=0)
            if outputs
            else torch.zeros(0, self.embed_dim, 1, 1, device=self.proj.weight.device)
        )


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(
                n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv_h = nn.Conv2d(2, 1, kernel_size=(5, 1), padding=(2, 0))
        self.conv_v = nn.Conv2d(2, 1, kernel_size=(1, 5), padding=(0, 2))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        feat = torch.cat([avg_out, max_out], dim=1)

        h_feat = self.conv_h(feat)
        v_feat = self.conv_v(feat)
        return self.sigmoid(h_feat + v_feat)


class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=8):
        super().__init__()
        mid_channels = gate_channels // reduction_ratio
        self.conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(gate_channels, mid_channels, 1),  

            nn.ReLU(),

            nn.Conv2d(mid_channels, gate_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.conv(x)  
    
class DAB(nn.Module):
    def __init__(self, gate_channels):
        super().__init__()
        self.channel_gate = nn.Sequential(
            ChannelGate(gate_channels),
            nn.InstanceNorm2d(gate_channels)  
        )
        self.spatial_gate = nn.Sequential(
            SpatialGate(),
            nn.InstanceNorm2d(1)  
        )

    def forward(self, x):

        c_att = self.channel_gate(x)
        s_att = self.spatial_gate(x)

        alpha = torch.sigmoid(c_att.mean() - s_att.mean())  
        return x * (alpha*c_att + (1-alpha)*s_att)
    

class DCS(nn.Module):
    def __init__(self, channels, dilation_rates=[1,2,5,9]):
        super().__init__()
        self.num_branches = len(dilation_rates)  #
        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ) for rate in dilation_rates
        ])
        self.attn = nn.Sequential(
            nn.Conv2d(channels * self.num_branches, self.num_branches, kernel_size=1),
            nn.Softmax(dim=1)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * self.num_branches, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        features = [conv(x) for conv in self.conv_layers]  
        
        combined = torch.cat(features, dim=1)  
        attn_weights = self.attn(combined)     
        

        split_features = torch.chunk(combined, self.num_branches, dim=1)  
        weighted_features = [w * f for w, f in zip(
            attn_weights.chunk(self.num_branches, dim=1),  
            split_features
        )]
        fused = torch.cat(weighted_features, dim=1) 
        
        return self.fusion(fused) + x 
    


class CSE(nn.Module):
    def __init__(self, inp_channels):
        super(CSE, self).__init__()
        self.conv1 = nn.Conv2d(
            inp_channels, inp_channels, kernel_size=3, stride=1, padding=1
        )
        self.bn1 = nn.BatchNorm2d(inp_channels)
        self.se_block = SEBlock(inp_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.se_block(out)
        return out
 


class PGR(nn.Module):
    def __init__(self, inchannel):
        super().__init__()
        self.dcs = DCS(inchannel)
        self.dab = DAB(inchannel)
        self.cse = CSE(inchannel)
        
    def forward(self, x):
        identity = x
        x = self.dcs(x)
        x = self.dab(x)
        return self.cse(x) + identity

class HFP(nn.Module):
    def __init__(self, in_channels , out_channels):
        super().__init__()
        self.MFA = MFA(in_channels, out_channels)

        self.freq_branch = nn.Sequential(
                nn.Conv2d(out_channels, out_channels//8, 1),
                nn.ReLU(),
                nn.Conv2d(out_channels//8, out_channels, 1),
                nn.Sigmoid()
            )
        
        self.weight_gen = nn.Sequential(
            nn.Conv2d(out_channels*2, 2, kernel_size=3, padding=1),
            nn.Softmax(dim=1)
        )

    def HFR_approx(self, x):

        x_pool = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        return torch.abs(x - x_pool)  

    def forward(self, x):
        spatial_feat = self.MFA(x)
        freq_map = self.HFR_approx(x)
        freq_att = self.freq_branch(freq_map)  
        

        weights = self.weight_gen(torch.cat([spatial_feat, freq_att], dim=1))
        w_spatial, w_freq = weights.chunk(2, dim=1)
        return w_spatial * spatial_feat + w_freq * freq_att * x

class ImageGenerator(nn.Module):
    def __init__(
        self,
        inp_channels=1,
        out_channels=1,
        dim=16,
    ):
        super(ImageGenerator, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.patch_embed_split = SplitPatchEmbed(embed_dim=dim)
        self.sobel = SobelOperator()

        #PGR
        self.PGR1 = PGR(dim * 2)
        self.PGR2 = PGR(dim * 4)
        self.PGR3 = PGR(dim * 8)
        self.PGR4 = PGR(dim * 16)
        self.PGR5 = PGR(int(dim * 16))
        self.PGR6 = PGR(int(dim * 12))
        self.PGR7 = PGR(int(dim * 8))
        

        #HFP 模块 
        self.dcs1 = HFP(dim * 2, dim*2)
        self.dcs2 = HFP(dim * 4, dim * 4)
        self.dcs3 = HFP(dim * 8,dim * 8)
        self.dcs4 = HFP(dim * 16 , dim * 16)

        #下采样参数
        self.down1_2 = Downsample(dim * 2)
        self.down2_3 = Downsample(dim * 4)
        self.down3_4 = Downsample(dim * 8)

        # 上采样参数
        self.up4_3 = Upsample(int(dim * 16))  ## From Level 4 to Level 3
        self.up3_2 = Upsample(int(dim * 16))  ## From Level 3 to Level 2
        self.up2_1 = Upsample(int(dim * 12))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)


        self.output = nn.Conv2d(
            dim * 8, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.grad_cleaner = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

    def weights_init_normal(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)




    def forward(self, inp_img):
        # print('inp_img=', inp_img.shape)  #----------
        grad = self.sobel(inp_img)
        grad1 = self.patch_embed(grad)
        image = self.patch_embed(inp_img)

        input = torch.cat([image, grad1], 1)
        # print('input=', input.shape)   #----------
        # Encoder

        x1 = self.PGR1(input)
        x3 = self.dcs1(x1)
        image1 = self.down1_2(x3)

        # print('image1=', image1.shape)   #----------

        a1 = self.PGR2(image1)
        a3 = self.dcs2(a1)
        image2 = self.down2_3(a3)
        # print('image2=', image2.shape)   #----------
 
        b1 = self.PGR3(image2)
        b3 = self.dcs3(b1)
        image3 = self.down3_4(b3)
        # print('image3=', image3.shape)   #----------

        c1 = self.PGR4(image3)
        latent = self.dcs4(c1)
        # print('latent=', latent.shape)   #----------


        # Decoder
        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, b3], 1)
        # print('inp_dec_levle3=', inp_dec_level3.shape)   #----------
        out_dec_level3 = self.PGR5(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, a3], 1)
        # print('inp_dec_levle2=', inp_dec_level2.shape)   #----------
        out_dec_level2 = self.PGR6(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, x3], 1)
        # print('inp_dec_levle1=', inp_dec_level1.shape)   #----------
        out_dec_level1 = self.PGR7(inp_dec_level1)

        image = self.output(out_dec_level1) + inp_img
        # print('image=', image.shape)   #----------
        return image
