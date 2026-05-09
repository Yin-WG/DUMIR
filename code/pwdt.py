import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


class PWD1d(nn.Module):
    """
    1D参数化小波下采样器
    专门为序列数据设计
    """

    def __init__(self, in_channels, out_channels, target_len=30,
                 wt_type='db4'):
        super(PWD1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.target_len = target_len

        # 1. 维度投影（针对视觉：1024→768）
        if in_channels != out_channels:
            self.dim_proj = nn.Linear(in_channels, out_channels)
        else:
            self.dim_proj = nn.Identity()

        # 2. 创建1D小波滤波器
        self.wt_filter = self.create_wavelet_filter_1d(
            wt_type, out_channels, torch.float
        )
        # 保存滤波器长度用于计算padding
        self.filter_len = self.wt_filter.shape[-1]

        # 3. 可学习的小波系数缩放
        self.wavelet_scale = nn.Parameter(torch.ones(1, out_channels * 2, 1) * 0.1)

        # 4. 并行卷积路径（补充小波变换）
        self.para_conv = nn.Sequential(
            nn.Conv1d(out_channels, out_channels * 2, kernel_size=3,
                      stride=2, padding=1, groups=out_channels),
            nn.BatchNorm1d(out_channels * 2),
            nn.ReLU()
        )

        # 5. 自适应融合
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))

        # 6. 逐步下采样到目标长度
        self.progressive_downsample = self.build_downsample_layers(
            out_channels, target_len
        )

    def create_wavelet_filter_1d(self, wave, in_size, dtype=torch.float):
        """创建1D小波滤波器"""
        w = pywt.Wavelet(wave)

        # 分解滤波器
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=dtype)
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=dtype)

        # 正确构建滤波器形状：[out_channels, in_channels/groups, kernel_size]
        # 对于分组卷积，in_channels = groups * (in_channels_per_group)
        # 这里我们想要每个通道独立处理，所以groups=in_size
        filter_len = len(dec_lo)

        # 创建低通和高通滤波器
        dec_lo_full = dec_lo.repeat(in_size, 1, 1)  # [in_size, 1, filter_len]
        dec_hi_full = dec_hi.repeat(in_size, 1, 1)  # [in_size, 1, filter_len]

        # 组合成 [in_size*2, 1, filter_len]
        dec_filters = torch.cat([dec_lo_full, dec_hi_full], dim=0)

        return nn.Parameter(dec_filters, requires_grad=False)

    def wavelet_transform_1d(self, x, filters):
        """1D小波变换 - 修复padding问题"""
        b, c, l = x.shape

        # 手动计算padding，替代padding='same'
        # 公式：padding = (kernel_size - 1) // 2
        padding = (self.filter_len - 1) // 2

        # 使用分组卷积实现小波变换
        # filters形状应为: [c*2, 1, filter_len]
        # groups=c 表示每个通道独立处理
        x_wt = F.conv1d(x, filters, stride=2, groups=c, padding=padding)

        return x_wt  # [b, c*2, l//2]

    def build_downsample_layers(self, channels, target_len):
        """构建逐步下采样层"""
        layers = []

        # 第一层：降维
        layers.append(
            nn.Sequential(
                nn.Conv1d(channels * 2, channels, kernel_size=1),
                nn.BatchNorm1d(channels),
                nn.ReLU()
            )
        )

        # 自适应池化到目标长度
        layers.append(nn.AdaptiveAvgPool1d(target_len))

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape

        # 1. 维度投影
        x_proj = self.dim_proj(x)  # [B, L, out_channels]
        x_proj = x_proj.transpose(1, 2)  # [B, out_channels, L]

        # 2. 小波变换路径
        if L % 2 != 0:
            # 填充到偶数长度
            x_padded = F.pad(x_proj, (0, 1))
            L_padded = L + 1
        else:
            x_padded = x_proj
            L_padded = L

        x_wt = self.wavelet_transform_1d(x_padded, self.wt_filter)  # [B, out_channels*2, L//2]
        x_wt = x_wt * self.wavelet_scale

        # 3. 并行卷积路径
        x_conv = self.para_conv(x_proj)  # [B, out_channels*2, L//2]

        # 4. 融合两种路径的特征
        alpha = torch.sigmoid(self.fusion_weight)
        fused = alpha * x_wt + (1 - alpha) * x_conv

        # 5. 逐步下采样到目标长度
        # 先处理到合适的中间长度
        current_len = fused.shape[2]
        if current_len > self.target_len * 4:
            # 需要多次下采样
            while current_len > self.target_len * 2:
                fused = F.avg_pool1d(fused, kernel_size=2, stride=2)
                current_len = current_len // 2

        # 最终自适应池化到目标长度
        output = self.progressive_downsample(fused)  # [B, out_channels, target_len]

        return output.transpose(1, 2)  # [B, target_len, out_channels]


class MultiModalWaveletDownsampler(nn.Module):
    """
    多模态小波下采样系统
    统一处理文本、语音、视觉三种模态
    """

    def __init__(self):
        super(MultiModalWaveletDownsampler, self).__init__()

        # 语音下采样器：480→30，768→768
        self.audio_downsampler = PWD1d(
            in_channels=768,
            out_channels=768,
            target_len=30,
            wt_type='db4',  # Daubechies 4阶小波
        )

        # 视觉下采样器：230→30，1024→768
        self.video_downsampler = PWD1d(
            in_channels=1024,
            out_channels=768,
            target_len=30,
            wt_type='db4',
        )

    def forward(self, audio, video):
        # 语音：下采样
        audio_down = self.audio_downsampler(audio)  # [B, 30, 768]

        # 视觉：下采样 + 降维
        video_down = self.video_downsampler(video)  # [B, 30, 768]

        return audio_down, video_down


# ====== 测试代码 ======
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 模拟输入数据
    batch_size = 16

    # 文本: [16, 30, 768]
    text_input = torch.randn(batch_size, 30, 768).to(device)

    # 语音: [16, 480, 768]
    audio_input = torch.randn(batch_size, 480, 768).to(device)

    # 视觉: [16, 230, 1024]
    video_input = torch.randn(batch_size, 230, 1024).to(device)

    print(f"输入形状:")
    print(f"文本: {text_input.shape}")
    print(f"语音: {audio_input.shape}")
    print(f"视觉: {video_input.shape}")


    # 测试小波版本（如果pywt可用）
    try:
        print("\n3. 测试小波下采样器:")
        wavelet_system = MultiModalWaveletDownsampler().to(device)
        audio_out_wavelet, video_out_wavelet = wavelet_system(audio_input, video_input)
        print(f"✓ 小波版语音输出: {audio_out_wavelet.shape}")
        print(f"✓ 小波版视觉输出: {video_out_wavelet.shape}")
    except Exception as e:
        print(f"✗ 小波版本出错: {e}")
        print("  建议使用混合下采样器")