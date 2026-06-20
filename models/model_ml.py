import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import math

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        # self.norm = nn.BatchNorm2d(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.pos = nn.Conv2d(dim * mlp_ratio, dim * mlp_ratio, 3, padding=1, groups=dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.pos(x) + x
        x = x.permute(0, 2, 3, 1)
        x = self.act(x)
        x = self.fc2(x)

        return x

class LocalAttentionRGBT(nn.Module):
    def __init__(self, dim, ratio=8):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim // 2)
        self.linear2 = nn.Linear(dim // 2, dim // 2)
        self.conv1 = nn.Conv2d(dim//2, dim//2, 7, padding=3, groups=dim//2)
        self.conv2 = nn.Conv2d(dim//2, dim//2, 7, padding=3, groups=dim//2)
        self.fc_channel = nn.Sequential(nn.Linear(dim, dim // ratio, bias=False),
                                        nn.GELU(),
                                        nn.Linear(dim // ratio, dim, bias=False),)
        self.linear3 = nn.Linear(dim, dim//2)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.xavier_normal_(m.weight)

    def forward(self, rgb, t):
        rgb = self.linear1(rgb).permute(0, 3, 1, 2)
        t = self.linear2(t).permute(0, 3, 1, 2)
        co  = self.conv1(rgb * t)
        di = self.conv2(torch.abs(rgb-t))
        co_di = torch.cat([co, di], 1).permute(0, 2, 3, 1)
        b, h, w, c = co_di.size()

        attention_map = torch.mean(co_di.permute(0, 3, 1, 2), dim=1, keepdim=True).permute(0, 2, 3, 1)
        dot_product = torch.sum(attention_map * co_di, dim=[1, 2], keepdim=True) # B,1,1,C
        norm_1 = torch.norm(attention_map, p=2, dim=[1, 2], keepdim=True)
        norm_2 = torch.norm(co_di, p=2, dim=[1, 2], keepdim=True)
        cos_sim = dot_product / (norm_1 * norm_2 + 1e-6)
        attention_c = self.fc_channel(cos_sim).sigmoid()
        out = self.linear3(co_di * attention_c)
        return out

class Attention(nn.Module):
    def __init__(self, dim, num_head=8, window=7):
        super().__init__()
        self.num_head = num_head
        self.window = window

        self.local_rr1 = nn.Linear(dim, dim)
        self.local_rr2 = nn.Linear(dim, dim)
        self.local_rr3 = nn.Linear(dim, dim)
        self.conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)

        self.local_rx = LocalAttentionRGBT(dim, ratio=8)

        self.proj = nn.Linear(dim// 2 * 3, dim)
        self.proj_e = nn.Linear(dim// 2 * 3, dim//2)

        if window != 0:
            self.kv_rx = nn.Linear(dim, dim)
            self.q_rx = nn.Linear(dim // 2 * 3, dim // 2)
            self.pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))
            self.proj = nn.Linear(dim* 2, dim)
            self.proj_e = nn.Linear(dim * 2, dim//2)

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        self.norm_e = LayerNorm(dim//2, eps=1e-6, data_format="channels_last")


    def forward(self, x, x_e):
        B, H, W, C = x.size()
        x = self.norm(x)
        x_e = self.norm_e(x_e)


        # local RGB_RGB attention
        local_rr1 = self.local_rr1(x)
        local_rr2 = self.local_rr2(x).permute(0, 3, 1, 2)
        local_rr2 = self.local_rr3(self.conv(local_rr2).permute(0, 2, 3, 1))
        local_rr = local_rr1 * local_rr2

        # local RGB_X attention
        local_rx = self.local_rx(x, x_e)
        # attention can be added here

        if self.window != 0:
            kv_rx = self.kv_rx(x)
            kv_rx = kv_rx.reshape(B, H * W, 2, self.num_head, C // self.num_head // 2).permute(2, 0, 3, 1, 4)
            k_rx, v_rx = kv_rx.unbind(0)
            rx = torch.cat([x, x_e], dim=3)
            rx_pool = self.pool(rx.permute(0,3,1,2)).permute(0, 2, 3, 1)
            q_rx = self.q_rx(rx_pool)
            q_rx = q_rx.reshape(B, -1, self.num_head, C // self.num_head // 2).permute(0, 2, 1, 3)
            global_rx = (q_rx * (C // self.num_head // 2) ** -0.5) @ k_rx.transpose(-2, -1)
            global_rx = global_rx.softmax(dim=-1)
            global_rx = (global_rx @ v_rx).reshape(B, self.num_head, self.window, self.window,C // self.num_head // 2).permute(0, 1, 4, 2, 3).reshape(B, C // 2,self.window,self.window)
            global_rx = F.interpolate(global_rx, (H, W), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            x = torch.cat([local_rr, global_rx, local_rx], dim=3)
        else:
            x = torch.cat([local_rr, local_rx], dim=3)


        x_e = self.proj_e(x)
        x = self.proj(x)


        return x, x_e

class Block(nn.Module):
    def __init__(self, index, dim, num_head, window=7, mlp_ratio=4., drop_path=0.,block_index=0, last_block_index=50):
        super().__init__()
        
        self.index = index
        layer_scale_init_value = 1e-6 
        if block_index>last_block_index:
                window=0 
        self.attn = Attention(dim, num_head, window=window)
            
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.mlp = MLP(dim, mlp_ratio)
        self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_1_e = nn.Parameter(layer_scale_init_value * torch.ones((dim//2)), requires_grad=True)
        self.layer_scale_2_e = nn.Parameter(layer_scale_init_value * torch.ones((dim//2)), requires_grad=True)
        # self.mlp_e1 = MLP(dim//2, mlp_ratio)
        self.mlp_e2 = MLP(dim//2, mlp_ratio)

    def forward(self, x, x_e):
        res_x,res_e=x,x_e
        x,x_e=self.attn(x,x_e)

        x_e = res_e + self.drop_path(self.layer_scale_1_e.unsqueeze(0).unsqueeze(0) * x_e)
        x = res_x + self.drop_path(self.layer_scale_1.unsqueeze(0).unsqueeze(0) * x )

        x_e = x_e + self.drop_path(self.layer_scale_2_e.unsqueeze(0).unsqueeze(0) * self.mlp_e2(x_e))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(0).unsqueeze(0) * self.mlp(x))
        return x,x_e

class Model1(nn.Module):
    def __init__(self, img_size=224, in_chans=3, num_classes=1000, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], windows=[7, 7, 7, 7],
                 mlp_ratios=[4, 4, 4, 4],last_block=[50,50,50,50], num_heads=[2, 4, 10, 16], layer_scale_init_value=1e-6, head_init_scale=1., 
                 drop_path_rate=0., drop_rate=0., **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
                nn.Conv2d(3, dims[0] // 2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0] // 2),
                nn.GELU(),
                nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0]),
        )

        self.downsample_layers_e = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem_e = nn.Sequential(
                nn.Conv2d(1, dims[0] // 4, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0] // 4),
                nn.GELU(),
                nn.Conv2d(dims[0] // 4, dims[0]//2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0]//2),
        )

        self.downsample_layers.append(stem)
        self.downsample_layers_e.append(stem_e)

        for i in range(len(dims)-1):
            stride = 2
            downsample_layer = nn.Sequential(
                    nn.BatchNorm2d(dims[i]),
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers.append(downsample_layer)

            downsample_layer_e = nn.Sequential(
                    nn.BatchNorm2d(dims[i]//2),
                    nn.Conv2d(dims[i]//2, dims[i+1]//2, kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers_e.append(downsample_layer_e)

        self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        for i in range(len(dims)):
            stage = nn.Sequential(
                *[Block(index=cur+j, dim=dims[i], window=windows[i], drop_path=dp_rates[cur + j], num_head=num_heads[i], mlp_ratio=mlp_ratios[i],block_index=depths[i]-j,last_block_index=last_block[i]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # self.norm = LayerNorm(dims[-1], eps=1e-6, data_format="channels_first")
        self.pred = nn.Linear(dims[-1]//2*3, num_classes)
        self.apply(self._init_weights)
        self.con = nn.Linear(dims[-1]//2*3, 128)
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            # nn.init.constant_(m.bias, 0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x, x_e = x[:,:3,:,:], x[:,3,:,:]
        x_e = x_e.unsqueeze(1)
        assert len(x_e.shape)==4
        for i in range(4):
            x = self.downsample_layers[i](x)
            x_e = self.downsample_layers_e[i](x_e)
            x = x.permute(0, 2, 3, 1)
            x_e = x_e.permute(0, 2, 3, 1)
            for blk in self.stages[i]:
                x,x_e = blk(x,x_e)
            x = x.permute(0, 3, 1, 2)
            x_e = x_e.permute(0, 3, 1, 2)
        fuse = torch.cat([x, x_e],dim=1)
        return fuse.mean([-2, -1]) # global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        # print(x.shape)
        fuse = self.forward_features(x)
        logits = self.pred(fuse)
        con = self.con(fuse)
        return logits, con
        # return logits

class Model2(nn.Module):
    def __init__(self, img_size=224, in_chans=3, num_classes=1000, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], windows=[7, 7, 7, 7],
                 mlp_ratios=[4, 4, 4, 4],last_block=[50,50,50,50], num_heads=[2, 4, 10, 16], layer_scale_init_value=1e-6, head_init_scale=1.,
                 drop_path_rate=0., drop_rate=0., **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths

        self.downsample_layers = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
                nn.Conv2d(1, dims[0] // 2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0] // 2),
                nn.GELU(),
                nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0]),
        )

        self.downsample_layers_e = nn.ModuleList() # stem and 3 intermediate downsampling conv layers
        stem_e = nn.Sequential(
                nn.Conv2d(3, dims[0] // 4, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0] // 4),
                nn.GELU(),
                nn.Conv2d(dims[0] // 4, dims[0]//2, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(dims[0]//2),
        )

        self.downsample_layers.append(stem)
        self.downsample_layers_e.append(stem_e)

        for i in range(len(dims)-1):
            stride = 2
            downsample_layer = nn.Sequential(
                    nn.BatchNorm2d(dims[i]),
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers.append(downsample_layer)

            downsample_layer_e = nn.Sequential(
                    nn.BatchNorm2d(dims[i]//2),
                    nn.Conv2d(dims[i]//2, dims[i+1]//2, kernel_size=3, stride=stride, padding=1),
            )
            self.downsample_layers_e.append(downsample_layer_e)

        self.stages = nn.ModuleList() # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(len(dims)):
            stage = nn.Sequential(
                *[Block(index=cur+j, dim=dims[i], window=windows[i], drop_path=dp_rates[cur + j], num_head=num_heads[i], mlp_ratio=mlp_ratios[i],block_index=depths[i]-j,last_block_index=last_block[i]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # self.norm = LayerNorm(dims[-1], eps=1e-6, data_format="channels_first")
        self.pred = nn.Linear(dims[-1]//2*3, num_classes)
        self.apply(self._init_weights)
        self.con = nn.Linear(dims[-1]//2*3, 128)
    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            # nn.init.constant_(m.bias, 0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        # use rgb as x_e and use t as x
        x_e, x = x[:,:3,:,:], x[:,3,:,:]
        x = x.unsqueeze(1)
        assert len(x_e.shape)==4
        for i in range(4):
            x = self.downsample_layers[i](x)
            x_e = self.downsample_layers_e[i](x_e)
            x = x.permute(0, 2, 3, 1)
            x_e = x_e.permute(0, 2, 3, 1)
            for blk in self.stages[i]:
                x,x_e = blk(x,x_e)
            x = x.permute(0, 3, 1, 2)
            x_e = x_e.permute(0, 3, 1, 2)
        fuse = torch.cat([x, x_e],dim=1)
        return fuse.mean([-2, -1]) # global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        # print(x.shape)
        fuse = self.forward_features(x)
        logits = self.pred(fuse)
        con = self.con(fuse)
        return logits, con
        # return logits

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


@register_model
def tiny1(pretrained=False, **kwargs):   # 3, 3, 5, 2
    model = Model1(dims=[32, 64, 128, 256], mlp_ratios=[8, 8, 4, 4], depths=[2, 2, 4, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def tiny2(pretrained=False, **kwargs):   # 3, 3, 5, 2
    model = Model2(dims=[32, 64, 128, 256], mlp_ratios=[8, 8, 4, 4], depths=[2, 2, 4, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], **kwargs)
    model.default_cfg = _cfg()
    return model

@register_model
def small1(pretrained=False, **kwargs):   #
    model = Model1(dims=[48, 96, 192, 384], mlp_ratios=[8, 8, 4, 4], depths=[2, 2, 4, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], **kwargs)
    model.default_cfg = _cfg()
    return model


@register_model
def small2(pretrained=False, **kwargs):   #
    model = Model2(dims=[48, 96, 192, 384], mlp_ratios=[8, 8, 4, 4], depths=[2, 2, 4, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], **kwargs)
    model.default_cfg = _cfg()
    return model

@register_model
def base1(pretrained=False, drop_path_rate=0.15, **kwargs):   # 82.1 [3, 3, 12, 2]
    model = Model1(dims=[64, 128, 256, 512], mlp_ratios=[8, 8, 4, 4], depths=[3, 3, 12, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], drop_path_rate=drop_path_rate, **kwargs)
    model.default_cfg = _cfg()
    return model

@register_model
def base2(pretrained=False, drop_path_rate=0.15, **kwargs):   # 82.1 [3, 3, 12, 2]
    model = Model2(dims=[64, 128, 256, 512], mlp_ratios=[8, 8, 4, 4], depths=[3, 3, 12, 2], num_heads=[1, 2, 4, 8], windows=[0, 7, 7, 7], drop_path_rate=drop_path_rate, **kwargs)
    model.default_cfg = _cfg()
    return model



if __name__ == '__main__':
    input = torch.randn(1, 4, 480, 640)
    model = tiny2(pretrained=False)
    out = model(input)
    from fvcore.nn import flop_count_table, FlopCountAnalysis

    with torch.no_grad():
        print(flop_count_table(FlopCountAnalysis(model, input)))
