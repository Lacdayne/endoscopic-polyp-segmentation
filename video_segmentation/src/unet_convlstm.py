# file: src/unet_convlstm.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ConvLSTM cell — lưu trữ trạng thái theo không gian (H, W)
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels, kernel_size, padding=padding)

    def forward(self, x, h_c):
        h, c = h_c  # (h, c) mỗi cái [B, hidden, H, W]
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


# ConvLSTM wrapper — xử lý cả chuỗi frame
class ConvLSTM(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size)

    def forward(self, x_seq):
        # x_seq: [T, B, C, H, W]
        T, B, C, H, W = x_seq.shape
        device = x_seq.device
        h = torch.zeros(B, self.cell.hidden_channels, H, W, device=device)
        c = torch.zeros_like(h)
        outputs = []
        for t in range(T):
            h, c = self.cell(x_seq[t], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=0), (h, c)  # [T, B, Hc, H, W]


# Các block UNet cơ bản
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            conv_block(in_ch, out_ch)
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = conv_block(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # đảm bảo cùng kích thước spatial (tránh mismatch)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# UNet + ConvLSTM ở bottleneck
class UNetConvLSTM(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base_ch=32, seq_len=5, convlstm_hidden=None):
        super().__init__()
        if convlstm_hidden is None:
            convlstm_hidden = base_ch * 8

        self.seq_len = seq_len

        # --- Encoder ---
        self.inc = conv_block(in_ch, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)

        # --- Bottleneck ---
        self.bottleneck_conv = conv_block(base_ch * 8, base_ch * 8)
        self.convlstm = ConvLSTM(in_channels=base_ch * 8, hidden_channels=convlstm_hidden)

        # --- Decoder ---
        self.up3 = Up(convlstm_hidden, base_ch * 4)
        self.up2 = Up(base_ch * 4, base_ch * 2)
        self.up1 = Up(base_ch * 2, base_ch)
        self.outc = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x_seq):
        """
        x_seq: [T, B, C, H, W]
        return: [B, 1, H, W]
        """
        T, B, C, H, W = x_seq.shape
        enc1s, enc2s, enc3s, bottlenecks = [], [], [], []

        # --- Encoder cho từng frame ---
        for t in range(T):
            x = x_seq[t]
            e1 = self.inc(x)
            e2 = self.down1(e1)
            e3 = self.down2(e2)
            e4 = self.down3(e3)
            bott = self.bottleneck_conv(e4)

            enc1s.append(e1)
            enc2s.append(e2)
            enc3s.append(e3)
            bottlenecks.append(bott)

        # --- ConvLSTM xử lý chuỗi bottleneck ---
        bott_seq = torch.stack(bottlenecks, dim=0)  # [T, B, Cb, h, w]
        lstm_out_seq, (h_last, c_last) = self.convlstm(bott_seq)

        # lấy output frame giữa (hoặc cuối) làm đặc trưng chính
        merged = lstm_out_seq[self.seq_len // 2]  # ổn định hơn so với last

        # --- Decoder với skip connections ---
        skip1 = enc1s[self.seq_len // 2]
        skip2 = enc2s[self.seq_len // 2]
        skip3 = enc3s[self.seq_len // 2]

        x = self.up3(merged, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        out = torch.sigmoid(self.outc(x))
        return out
