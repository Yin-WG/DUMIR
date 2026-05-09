import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np

# --- 1. 专家网络定义 ---
class MLPExpert(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super(MLPExpert, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.fc(x)

# --- 2. 稀疏调度器 (Sparse Dispatcher) ---
class SparseDispatcher(object):
    def __init__(self, num_experts, gates):
        self._gates = gates
        self._num_experts = num_experts
        
        nonzero_indices = torch.nonzero(gates)
        if nonzero_indices.numel() == 0:
            self._batch_index = torch.arange(gates.size(0), device=gates.device)
            self._expert_index = torch.zeros_like(self._batch_index)
            self._part_sizes = [0] * num_experts
            self._part_sizes[0] = gates.size(0)
            self._nonzero_gates = torch.ones((gates.size(0), 1), device=gates.device)
        else:
            sorted_experts, index_sorted_experts = nonzero_indices.sort(0)
            _, self._expert_index = sorted_experts.split(1, dim=1)
            self._batch_index = nonzero_indices[index_sorted_experts[:, 1], 0]
            self._part_sizes = (gates > 0).sum(0).tolist()
            gates_exp = gates[self._batch_index.flatten()]
            self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index]
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, original_shape):
        stitched = torch.cat(expert_out, 0)
        stitched = stitched.mul(self._nonzero_gates)
        combined = torch.zeros(original_shape, device=stitched.device, dtype=stitched.dtype)
        combined.index_add_(0, self._batch_index, stitched)
        return combined

# --- 3. 核心单模态 MoE 模块 (含 FFT 错误处理) ---
class MultimodalFrePromptMoE(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_size, k=2, noisy_gating=True):
        super(MultimodalFrePromptMoE, self).__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.k = k
        self.noisy_gating = noisy_gating

        self.complex_dim = input_dim // 2 + 1
        self.freq_channels = 2 * self.complex_dim 
        
        self.freq_modulator = nn.Sequential(
            nn.Linear(self.freq_channels, input_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // 4, input_dim)
        )
        
        self.w_gate = nn.Parameter(torch.zeros(input_dim, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(input_dim, num_experts))
        self.experts = nn.ModuleList([MLPExpert(input_dim, input_dim, hidden_size) for _ in range(num_experts)])
        
        self.softplus = nn.Softplus()

    def frequency_prompt(self, ref):
        # ref: [B, L_ref, C] -> 压缩序列维度取全局特征
        ref_global = ref.mean(dim=1).contiguous() # 确保内存连续，减少 cuFFT 报错概率
        
        # --- 针对 CUFFT_INTERNAL_ERROR 的安全处理 ---
        try:
            # 优先尝试在 GPU 上进行快速 FFT
            fft = torch.fft.rfft(ref_global, dim=-1, norm='ortho')
        except RuntimeError as e:
            if "CUFFT_INTERNAL_ERROR" in str(e) or "cuda runtime error" in str(e):
                # 如果 GPU 报错，回退到 CPU 计算 (CPU 上 FFT 非常稳定)
                fft = torch.fft.rfft(ref_global.to('cpu'), dim=-1, norm='ortho').to(ref_global.device)
            else:
                raise e
        
        freq = torch.cat([fft.real, fft.imag], dim=-1) # [B, freq_channels]
        
        # 处理可能的维度偏差
        if freq.shape[-1] > self.freq_channels:
            freq = freq[:, :self.freq_channels]
        
        # 生成提示权重
        prompt_weight = torch.sigmoid(self.freq_modulator(freq)) # [B, C]
        return prompt_weight.unsqueeze(1) # [B, 1, C]

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        clean_logits = x @ self.w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = self.softplus(raw_noise_stddev) + noise_epsilon
            logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
        else:
            logits = clean_logits

        top_logits, top_indices = logits.topk(min(self.k, self.num_experts), dim=1)
        top_k_gates = F.softmax(top_logits, dim=1)
        zeros = torch.zeros_like(logits)
        gates = zeros.scatter(1, top_indices, top_k_gates)
        return gates

    def forward(self, x, ref):
        B, L, C = x.shape
        # 频域引导
        prompt = self.frequency_prompt(ref)
        x_enhanced = x * prompt + x
        
        # 展平进行 MoE 分发
        x_flat = x_enhanced.reshape(-1, C)
        gates = self.noisy_top_k_gating(x_flat, self.training)
        
        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x_flat)
        expert_outputs = [self.experts[i](expert_inputs[i]) for i in range(len(expert_inputs))]
        
        combined_output = dispatcher.combine(expert_outputs, x_flat.shape)
        return combined_output.view(B, L, C)

# --- 4. 完整的三模态交互系统 ---
class TripleModalityExpertSystem(nn.Module):
    def __init__(self, input_dim=768, num_experts=4, k=2):
        super(TripleModalityExpertSystem, self).__init__()
        
        # 文本、音频、视觉三个支路的独立 MoE
        self.moe_t = MultimodalFrePromptMoE(input_dim, num_experts, 1024, k)
        self.moe_a = MultimodalFrePromptMoE(input_dim, num_experts, 1024, k)
        self.moe_v = MultimodalFrePromptMoE(input_dim, num_experts, 1024, k)
        
        # 最终融合层
        self.final_proj = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim),
            nn.LayerNorm(input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, 1) 
        )

    def forward(self, text, audio, vision):
        # 1. 互引导机制：利用其它模态作为频域参考
        ref_t = torch.cat([audio, vision], dim=1)
        feat_t = self.moe_t(text, ref_t)
        
        ref_a = torch.cat([text, vision], dim=1)
        feat_a = self.moe_a(audio, ref_a)
        
        ref_v = torch.cat([text, audio], dim=1)
        feat_v = self.moe_v(vision, ref_v)
        
        # 2. 全局池化
        t_gap = feat_t.mean(dim=1)
        a_gap = feat_a.mean(dim=1)
        v_gap = feat_v.mean(dim=1)
        
        # 3. 特征拼接融合
        merged = torch.cat([t_gap, a_gap, v_gap], dim=-1) 
        output = self.final_proj(merged)
        
        return output, (feat_t, feat_a, feat_v)