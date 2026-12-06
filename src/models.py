"""v2 model zoo. Every network returns LOGITS (no internal sigmoid).
v1 architectures are identical to the trained ones; sigmoid has no parameters,
so v1 state_dicts load unchanged with strict=True."""
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- Standard U-Net ----------------
class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        c = in_channels
        for f in features: self.downs.append(DoubleConv(c, f)); c = f
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2)); self.ups.append(DoubleConv(f * 2, f))
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)
    def forward(self, x):
        skips = []
        for down in self.downs: x = down(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x); skips = skips[::-1]
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x); s = skips[i // 2]
            if x.shape != s.shape: x = F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=True)
            x = self.ups[i + 1](torch.cat((s, x), 1))
        return self.final_conv(x)

# ---------------- Attention U-Net ----------------
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        g1, x1 = self.W_g(g), self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]: g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=True)
        return x * self.psi(self.relu(g1 + x1))

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64); self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = DoubleConv(64, 128); self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = DoubleConv(128, 256); self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = DoubleConv(256, 512); self.pool4 = nn.MaxPool2d(2, 2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2); self.attn4 = AttentionGate(512, 512, 256); self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2); self.attn3 = AttentionGate(256, 256, 128); self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.attn2 = AttentionGate(128, 128, 64); self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2); self.attn1 = AttentionGate(64, 64, 32); self.dec1 = DoubleConv(128, 64)
        self.final_conv = nn.Conv2d(64, out_channels, 1)
    @staticmethod
    def _match(d, e):
        return F.interpolate(d, size=e.shape[2:], mode="bilinear", align_corners=True) if d.shape[2:] != e.shape[2:] else d
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2)); e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d4 = self._match(self.up4(b), e4);  d4 = self.dec4(torch.cat((d4, self.attn4(g=d4, x=e4)), 1))
        d3 = self._match(self.up3(d4), e3); d3 = self.dec3(torch.cat((d3, self.attn3(g=d3, x=e3)), 1))
        d2 = self._match(self.up2(d3), e2); d2 = self.dec2(torch.cat((d2, self.attn2(g=d2, x=e2)), 1))
        d1 = self._match(self.up1(d2), e1); d1 = self.dec1(torch.cat((d1, self.attn1(g=d1, x=e1)), 1))
        return self.final_conv(d1)

# ---------------- ResUNet ----------------
class ResUNetResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False))
        self.skip = nn.Sequential()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False))
    def forward(self, x): return self.conv_block(x) + self.skip(x)

class ResUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.Conv2d(64, 64, 3, padding=1, bias=False))
        self.skip1 = nn.Conv2d(in_channels, 64, 1, bias=False)
        self.enc2 = ResUNetResidualBlock(64, 128, 2); self.enc3 = ResUNetResidualBlock(128, 256, 2)
        self.enc4 = ResUNetResidualBlock(256, 512, 2); self.bottleneck = ResUNetResidualBlock(512, 1024, 2)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2); self.dec4 = ResUNetResidualBlock(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2); self.dec3 = ResUNetResidualBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.dec2 = ResUNetResidualBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2); self.dec1 = ResUNetResidualBlock(128, 64)
        self.final_conv = nn.Conv2d(64, out_channels, 1)
    @staticmethod
    def _match(d, e):
        return F.interpolate(d, size=e.shape[2:], mode="bilinear", align_corners=True) if d.shape[2:] != e.shape[2:] else d
    def forward(self, x):
        e1 = self.enc1(x) + self.skip1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3); b = self.bottleneck(e4)
        d4 = self.dec4(torch.cat((self._match(self.up4(b), e4), e4), 1))
        d3 = self.dec3(torch.cat((self._match(self.up3(d4), e3), e3), 1))
        d2 = self.dec2(torch.cat((self._match(self.up2(d3), e2), e2), 1))
        d1 = self.dec1(torch.cat((self._match(self.up1(d2), e1), e1), 1))
        return self.final_conv(d1)

# ---------------- DAR-UNet (+ retrained-ablation switches) ----------------
class ChannelAttention(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, c // reduction, 1, bias=False), nn.ReLU(inplace=True),
                                nn.Conv2d(c // reduction, c, 1, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x): return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=3, bias=False); self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.conv1(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))

class CBAMBlock(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(c, reduction); self.sa = SpatialAttention()
    def forward(self, x): x = x * self.ca(x); return x * self.sa(x)

class ASPP(nn.Module):
    def __init__(self, cin, cout, rates=(1, 6, 12, 18)):
        super().__init__()
        self.aspp_layers = nn.ModuleList([nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))])
        for r in rates[1:]:
            self.aspp_layers.append(nn.Sequential(nn.Conv2d(cin, cout, 3, padding=r, dilation=r, bias=False),
                                                  nn.BatchNorm2d(cout), nn.ReLU(inplace=True)))
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False),
                                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(cout * (len(rates) + 1), cout, 1, bias=False), nn.BatchNorm2d(cout),
                                     nn.ReLU(inplace=True), nn.Dropout2d(0.3))
    def forward(self, x):
        res = [layer(x) for layer in self.aspp_layers]
        res.append(F.interpolate(self.global_pool(x), size=x.shape[2:], mode="bilinear", align_corners=False))
        return self.project(torch.cat(res, 1))

class DARResidualBlock(nn.Module):
    def __init__(self, cin, cout, dropout_prob=0.35):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                  nn.Dropout2d(dropout_prob), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Sequential()
        if cin != cout: self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.conv(x) + self.shortcut(x))

class DARUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, features=(32, 64, 128, 256),
                 deep_supervision=True, use_cbam=True, use_aspp=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder, self.decoder_ups, self.decoder_blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2); self.attention_gates = nn.ModuleList()
        c = in_channels
        for f in features:
            self.encoder.append(DARResidualBlock(c, f))
            self.attention_gates.append(CBAMBlock(f) if use_cbam else nn.Identity()); c = f
        self.bottleneck = (ASPP(features[-1], features[-1] * 2) if use_aspp
                           else DARResidualBlock(features[-1], features[-1] * 2))
        for f in reversed(features):
            self.decoder_ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2)); self.decoder_blocks.append(DARResidualBlock(f * 2, f))
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)
        if deep_supervision:
            self.ds_heads = nn.ModuleList([nn.Conv2d(features[3], out_channels, 1), nn.Conv2d(features[2], out_channels, 1),
                                           nn.Conv2d(features[1], out_channels, 1)])
    def forward(self, x):
        skips, size = [], x.shape[2:]
        for i, enc in enumerate(self.encoder):
            x = enc(x); skips.append(self.attention_gates[i](x)); x = self.pool(x)
        x = self.bottleneck(x); skips = skips[::-1]; aux = []
        for i, blk in enumerate(self.decoder_blocks):
            x = self.decoder_ups[i](x); s = skips[i]
            if x.shape != s.shape: x = F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat((s, x), 1))
            if self.training and self.deep_supervision and i < len(self.decoder_blocks) - 1:
                aux.append(F.interpolate(self.ds_heads[i](x), size=size, mode="bilinear", align_corners=False))
        out = self.final_conv(x)
        return [out] + aux if (self.training and self.deep_supervision) else out

# ---------------- SwinUNETR-2D (MONAI) ----------------
class SwinUNETR2D(nn.Module):
    """MONAI SwinUNETR, 2D. Pads 240->256 with each channel's background value, crops output back."""
    def __init__(self, in_channels=4, out_channels=3, feature_size=48, pad_to=256):
        super().__init__()
        from monai.networks.nets import SwinUNETR
        self.net = SwinUNETR(in_channels=in_channels, out_channels=out_channels,
                             feature_size=feature_size, spatial_dims=2)
        self.pad_to = pad_to
    def forward(self, x):
        H, W = x.shape[-2:]; ph, pw = self.pad_to - H, self.pad_to - W; t, l = ph // 2, pw // 2
        bg = x.amin(dim=(2, 3), keepdim=True)
        y = self.net(F.pad(x - bg, (l, pw - l, t, ph - t)) + bg)
        return y[..., t:t + H, l:l + W]

# ---------------- registry ----------------
V1_CLASSES = {"unet": UNet, "attunet": AttentionUNet, "resunet": ResUNet, "darunet": DARUNet}

def load_v1(name, path, map_location="cpu"):
    m = V1_CLASSES[name](in_channels=4, out_channels=1)
    m.load_state_dict(torch.load(path, map_location=map_location, weights_only=True), strict=True)
    return m

def build(name, out_channels=3):
    if name == "unet":            return UNet(4, out_channels)
    if name == "attunet":         return AttentionUNet(4, out_channels)
    if name == "resunet":         return ResUNet(4, out_channels)
    if name == "darunet":         return DARUNet(4, out_channels)
    if name == "darunet_noaspp":  return DARUNet(4, out_channels, use_aspp=False)
    if name == "darunet_nocbam":  return DARUNet(4, out_channels, use_cbam=False)
    if name == "swinunetr":       return SwinUNETR2D(4, out_channels)
    raise ValueError(name)

V2_MODELS = ["unet", "attunet", "resunet", "darunet", "darunet_noaspp", "darunet_nocbam", "swinunetr"]
