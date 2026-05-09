import torch
import torch.nn.functional as F
from torch import nn
from data.__init__ import benchmarks

from ..SubNets.FeatureNets import BERTEncoder
from ..SubNets.transformers_encoder.transformer import TransformerEncoder


# ====== 下采样模块 ======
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


class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, mem):
        # x 是 Query (比如文本), mem 是 Key/Value (比如语音)
        attn_out, _ = self.mha(x, mem, mem)
        x = self.norm(x + attn_out) # 残差连接
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


# ====== 动态门控 ======
class DynamicGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)

class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query_proj = nn.Linear(dim, 1) # 计算权重

    def forward(self, x):
        # x: [B, L, D]
        # 1. 计算每一帧的得分
        scores = self.query_proj(x) # [B, L, 1]
        weights = F.softmax(scores, dim=1)
        
        # 2. 加权求和
        pooled = torch.sum(x * weights, dim=1) # [B, D]
        return pooled

# ====== MULT模型：粗细粒度分类（无KL） ======
class MULT(nn.Module):
    def __init__(self, args):
        super().__init__()

        # -----------------------------
        # 文本编码器
        # -----------------------------
        self.text_subnet = BERTEncoder.from_pretrained(
            '/data/gongweiyin/mode/' + args.text_backbone,
            cache_dir=args.cache_path
        )

        # text_dim = args.text_feat_dim
        audio_dim = args.audio_feat_dim
        video_dim = args.video_feat_dim

        self.embed_dim = hidden_dim = args.embed_dim
        self.num_heads = args.nheads
        

       

        self.video_downsampler = WindowAttentionDownsampler(
            input_dim=video_dim, 
            target_dim=hidden_dim, 
            output_len=args.output_len
        )
        self.audio_downsampler = WindowAttentionDownsampler(
            input_dim=audio_dim, 
            target_dim=hidden_dim, 
            output_len=args.output_len
        )
        
        # -----------------------------
        # Transformer 跨模态交互
        # -----------------------------
        self.trans_l_with_a = CrossModalAttention(self.embed_dim, self.num_heads, args.attn_dropout)
        self.trans_l_with_v = CrossModalAttention(self.embed_dim, self.num_heads, args.attn_dropout)
        self.trans_a_with_v = CrossModalAttention(self.embed_dim, self.num_heads, args.attn_dropout)




        # -----------------------------
        # 动态门控
        # -----------------------------
        self.g_la = DynamicGate(hidden_dim)
        self.g_lv = DynamicGate(hidden_dim)
        self.g_av = DynamicGate(hidden_dim)
        self.g_fusion = DynamicGate(hidden_dim)

        self.fusion_norm = nn.LayerNorm(hidden_dim)

        # -----------------------------
        # 融合头
        # -----------------------------
        self.fusion_proj = nn.Linear(hidden_dim * 4, hidden_dim)

        # -----------------------------
        # 粗粒度分类
        # -----------------------------
        
        self.num_coarse = args.tri_num_labels
        self.coarse_head = nn.Linear(hidden_dim, self.num_coarse)

       
        self.num_fine = args.num_labels
        self.fine_head = nn.Linear(hidden_dim + self.num_coarse, self.num_fine)


        self.att_pool_la = AttentionPooling(hidden_dim)
        self.att_pool_lv = AttentionPooling(hidden_dim)
        self.att_pool_lav = AttentionPooling(hidden_dim)


    def forward(self, text_feats, video_feats, audio_feats):

        # ===== 1. 单模态编码 =====
        text_seq = self.text_subnet(text_feats)
        audio_seq = self.audio_downsampler(audio_feats)
        video_seq = self.video_downsampler(video_feats)

        text = text_seq
        audio = audio_seq
        video = video_seq
        

        # ===== 2. 跨模态交互 =====
        inter_la = self.trans_l_with_a(text, audio)
        inter_lv = self.trans_l_with_v(text, video)
        inter_av = self.trans_a_with_v(audio, video)
       

        h_la = self.g_la(self.att_pool_la(inter_la))
        h_lv = self.g_lv(self.att_pool_lv(inter_lv))
        h_lav = self.g_av(self.att_pool_lav(inter_av))
       

       

        # ===== 3. 融合 =====
        fusion = torch.cat([h_lv, h_la, h_lav, text_seq[:, 0, :]], dim=-1)
        fusion = self.fusion_proj(fusion)
        fusion = self.g_fusion(fusion)
        fusion = self.fusion_norm(fusion)

        # ===== 4. 粗粒度分类 =====
        coarse_logits = self.coarse_head(fusion)
      

        # ===== 5. 细粒度分类 =====
        fine_input = torch.cat([fusion, coarse_logits], dim=-1)
        fine_logits = self.fine_head(fine_input)

        return fine_logits, coarse_logits
