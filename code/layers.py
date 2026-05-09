from torch import nn
import torch.nn.functional as F


class WindowAttentionDownsampler(nn.Module):
    def __init__(self, input_dim, target_dim, output_len):
        super().__init__()
        # 1. 维度投影层：如果输入维度不是 768，先映射到 768
        self.proj = nn.Linear(input_dim, target_dim) if input_dim != target_dim else nn.Identity()
        
        # 2. 局部特征提取：使用深度卷积（Depthwise Conv）或普通卷积
        # 卷积可以捕捉到语音/视频在时间轴上的局部变化
        self.conv = nn.Conv1d(target_dim, target_dim, kernel_size=3, stride=1, padding=1)
        
        # 3. 自适应对齐：强制将 L 维度压缩到 30
        # 混合池化：同时保留平均特征和显著特征（如语音中的尖锐信号）
        self.avg_pool = nn.AdaptiveAvgPool1d(output_len)
        self.max_pool = nn.AdaptiveMaxPool1d(output_len)
        
        self.norm = nn.LayerNorm(target_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x shape: [B, L, input_dim]
        
        # 步骤 1: 维度映射 -> [B, L, 768]
        x = self.proj(x)
        
        # 步骤 2: 准备进入 Conv1d -> [B, 768, L]
        x = x.transpose(1, 2)
        
        # 步骤 3: 局部特征提取
        x = torch.relu(self.conv(x))
        
        # 步骤 4: 自适应对齐至 output_len (30)
        # 结合平均值和最大值，防止信息丢失
        x = (self.avg_pool(x) + self.max_pool(x)) / 2
        
        # 步骤 5: 还原形状 -> [B, 30, 768]
        x = x.transpose(1, 2)
        return self.norm(self.dropout(x))

class ModalityProjector(nn.Module):
    """
    将模态映射到公共空间，并进行归一化
    """
    def __init__(self, modality_dim=768, out_dim=768, use_l2norm=True):
        super().__init__()

        self.use_l2norm = use_l2norm
        self.proj = nn.Linear(modality_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, modality_feats):

        feats = self.proj(modality_feats)   # 映射
        feats = self.norm(feats)             # 稳定分布

        if self.use_l2norm:
            feats = F.normalize(feats, dim=-1)  # 统一尺度

        return feats



import torch
import torch.nn as nn
import torch.nn.functional as F

class TextGuidedAudioSelector(nn.Module):
    """
    Text-guided soft selection of audio tokens via cross-attention.

    Input:
        text:  (B, T, D)   e.g. (B, 30, 768)
        audio: (B, A, D)   e.g. (B, 480, 768)

    Output:
        aligned_audio: (B, T, D)
        attn:          (B, T, A)  (optional, for visualization)
    """
    def __init__(self, dim=768, temperature=None, return_attn=False):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5
        self.temperature = temperature
        self.return_attn = return_attn

    def forward(self, text, audio):
        """
        text:  (B, T, D)
        audio: (B, A, D)
        """
        # 1. L2 normalize for cosine similarity
        text_n = F.normalize(text, dim=-1)
        audio_n = F.normalize(audio, dim=-1)

        # 2. Similarity (B, T, A)
        sim = torch.matmul(text_n, audio_n.transpose(1, 2)) * self.scale

        # Optional temperature sharpening
        if self.temperature is not None:
            sim = sim / self.temperature

        # 3. Attention over audio tokens
        attn = F.softmax(sim, dim=-1)

        # 4. Weighted sum of audio features
        aligned_audio = torch.matmul(attn, audio)

        if self.return_attn:
            return aligned_audio, attn
        else:
            return aligned_audio


class TextGuidedAudioTopK(nn.Module):
    """
    Text-guided hard Top-K selection of audio tokens.
    """
    def __init__(self, modality_dim=768, hidden=768, k=30):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_features=modality_dim, out_features=hidden)
        self.text_weight = nn.Linear(in_features=768, out_features=1)

    def forward(self, text, audio):
        """
        text:  (B, T, D)
        audio: (B, A, D)
        """
        if text.size(-1) != audio.size(-1):
            audio = self.proj(audio)
        # Normalize
        text_n = F.normalize(text, dim=-1)
        audio_n = F.normalize(audio, dim=-1)

        # Similarity (B, T, A)
        sim = torch.matmul(text_n, audio_n.transpose(1, 2))

        w = torch.softmax(self.text_weight(text), dim=1)
        audio_score = (sim * w).sum(dim=1)

        # Aggregate text dimension → audio relevance
        # audio_score = sim.mean(dim=1)  # (B, A)

        # Top-K audio indices
        _, topk_idx = torch.topk(audio_score, k=self.k, dim=-1)

        # Gather audio tokens
        B, _, D = audio.shape
        idx = topk_idx.unsqueeze(-1).expand(B, self.k, D)
        selected_audio = torch.gather(audio, dim=1, index=idx)

        return selected_audio
