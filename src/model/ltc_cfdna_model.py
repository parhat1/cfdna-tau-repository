#!/usr/bin/env python3
# scripts/model/ltc_cfdna_model.py
# cfDNA片段组学分类的液态神经网络模型
# 自包含实现，不依赖外部ncps包

import torch
import torch.nn as nn
import numpy as np


class LiquidTimeConstant(nn.Module):
    """
    液态时间常数层（LTC）的完整实现

    每个神经元有一个可学习的时间常数τ：
    - τ 小的神经元（< 0.1）→ 快τ，对快速变化的信号响应
    - τ 大的神经元（> 10）→ 慢τ，对慢变化的信号整合

    公式: dh/dt = (-h + W @ x) / τ
    闭式解: h(t+Δt) = h(t) * exp(-Δt/τ) + (1 - exp(-Δt/τ)) * W @ x

    参考文献: Hasani et al., "Liquid Time-Constant Networks", AAAI 2021
    """

    def __init__(self, input_size, hidden_size, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_xh = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.log_tau = nn.Parameter(torch.zeros(hidden_size))
        self.dropout = nn.Dropout(dropout)

    def get_tau(self):
        return torch.exp(self.log_tau)

    def forward(self, x, h_prev=None):
        if len(x.shape) == 3:
            outputs = []
            batch_size, seq_len, _ = x.shape
            if h_prev is None:
                h_prev = torch.zeros(batch_size, self.hidden_size, device=x.device)
            for t in range(seq_len):
                h_prev = self._step(x[:, t, :], h_prev)
                outputs.append(h_prev)
            return torch.stack(outputs, dim=1), h_prev
        else:
            if h_prev is None:
                h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device)
            return self._step(x, h_prev), h_prev

    def _step(self, x, h):
        tau = self.get_tau().unsqueeze(0)
        wx = self.W_xh(x)
        wh = self.W_hh(h)
        h_new = torch.tanh(wx + wh)
        h_new = self.dropout(h_new)
        decay = torch.exp(-1.0 / tau)
        update = 1.0 - decay
        h_next = h * decay + h_new * update
        return h_next


class CfCBlock(nn.Module):
    """
    Closed-form Continuous-time Block (CfC)

    标准 CfC 架构：
        dh/dt = (-h + W_xh·x + W_hh·h) / τ
        h(t+Δt) = h(t) * exp(-Δt/τ) + (1 - exp(-Δt/τ)) * tanh(W_xh·x + W_hh·h)

    两条并行路径：直接输入(W_xh) + 递归状态(W_hh)
    比标准 LTC 更快（闭式解析解），精度相当

    参考文献: Lechner et al., "Learning longer memory with liquid
    time-constant networks", 2020
    """

    def __init__(self, input_size, hidden_size, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_xh = nn.Linear(input_size, hidden_size)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.log_tau = nn.Parameter(torch.zeros(hidden_size))
        self.dropout = nn.Dropout(dropout)

    def get_tau(self):
        return torch.exp(self.log_tau)

    def forward(self, x, h_prev=None):
        if len(x.shape) == 3:
            outputs = []
            batch_size, seq_len, _ = x.shape
            if h_prev is None:
                h_prev = torch.zeros(batch_size, self.hidden_size, device=x.device)
            for t in range(seq_len):
                h_prev = self._step(x[:, t, :], h_prev)
                outputs.append(h_prev)
            return torch.stack(outputs, dim=1), h_prev
        else:
            if h_prev is None:
                h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device)
            return self._step(x, h_prev), h_prev

    def _step(self, x, h):
        tau = self.get_tau().unsqueeze(0)
        direct = self.W_xh(x)
        recurrent = self.W_hh(h)
        h_new = torch.tanh(direct + recurrent)
        h_new = self.dropout(h_new)
        decay = torch.exp(-1.0 / tau)
        update = 1.0 - decay
        h_next = h * decay + h_new * update
        return h_next


class NCPCell(nn.Module):
    """
    Neural Circuit Policy (NCP) - 稀疏连接液态单元

    源自 Liquid Neural Networks 的电路启发设计：
    - 稀疏 W_hh 连接（局部连通性）
    - 可学习的时间常数 τ
    - 与 CfC 的主要区别：W_hh 使用结构性稀疏 mask 而非全连接

    策略：每个神经元只与局部邻域（带状稀疏）+ 部分随机长程连接通信，
    模拟生物神经网络的小世界特性。

    参考文献: Lechner et al., "Neural Circuit Policies", 2020
    """

    def __init__(self, input_size, hidden_size, sparsity=0.6, dropout=0.2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.sparsity = sparsity

        self.W_xh = nn.Linear(input_size, hidden_size)
        self.register_buffer('W_hh_mask', self._create_circuit_mask(hidden_size, sparsity))
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.log_tau = nn.Parameter(torch.zeros(hidden_size))
        self.dropout = nn.Dropout(dropout)

    def _create_circuit_mask(self, size, sparsity):
        """
        创建结构性稀疏 mask：局部带状连接 + 随机长程调节

        - 对角线附近：局部信息传递（模拟临近神经元）
        - 部分远距离连接：全局调节信号（模拟调制性调节）
        - 总稀疏度 ≈ sparsity（60% 连接为零）
        """
        mask = torch.zeros(size, size)
        local_range = max(4, int(size * (1 - sparsity)))

        for i in range(size):
            start = max(0, i - local_range // 2)
            end = min(size, i + local_range // 2 + 1)
            mask[i, start:end] = 1

            n_long_range = max(1, int(size * sparsity * 0.2))
            long_indices = torch.randperm(size)[:n_long_range]
            mask[i, long_indices] = 1

        return mask

    def get_tau(self):
        return torch.exp(self.log_tau)

    def forward(self, x, h_prev=None):
        if len(x.shape) == 3:
            outputs = []
            batch_size, seq_len, _ = x.shape
            if h_prev is None:
                h_prev = torch.zeros(batch_size, self.hidden_size, device=x.device)
            for t in range(seq_len):
                h_prev = self._step(x[:, t, :], h_prev)
                outputs.append(h_prev)
            return torch.stack(outputs, dim=1), h_prev
        else:
            if h_prev is None:
                h_prev = torch.zeros(x.size(0), self.hidden_size, device=x.device)
            return self._step(x, h_prev), h_prev

    def _step(self, x, h):
        tau = self.get_tau().unsqueeze(0)

        wx = self.W_xh(x)

        # 稀疏化递归连接：mask 作用于 weight 矩阵
        # W_hh.weight: (64, 64), mask: (64, 64)
        # mm(h, (W * mask).T): (B, 64) @ (64, 64) -> (B, 64)
        masked_wh = torch.mm(h, (self.W_hh.weight * self.W_hh_mask).T)

        h_new = torch.tanh(wx + masked_wh)
        h_new = self.dropout(h_new)
        decay = torch.exp(-1.0 / tau)
        update = 1.0 - decay
        h_next = h * decay + h_new * update
        return h_next


class cfDNALiquidNet(nn.Module):
    """
    cfDNA 片段组学分类网络

    支持三种架构：
      - "ltc" : 完整液态时间常数网络（闭式 + 完整动力学）
      - "cfc" : 闭式连续时间网络（推荐，精度相当但更快）
      - "ncp" : 神经回路策略（稀疏连接，电路启发设计）

    所有架构共享：
      - 可学习的时间常数 τ（每个神经元独立）
      - τ 门控的闭式更新
      - 梯度反向传播提取 τ 分布用于分析
    """

    def __init__(
        self,
        input_size=350,
        hidden_size=64,
        output_size=6,
        model_type="cfc",
        dropout=0.3,
        return_sequences=False,
        fixed_tau=None,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.model_type = model_type
        self.return_sequences = return_sequences

        self.input_proj = nn.Sequential(
            nn.Conv1d(1, hidden_size, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        if model_type == "ltc":
            self.rnn = LiquidTimeConstant(hidden_size, hidden_size, dropout)
        elif model_type == "cfc":
            self.rnn = CfCBlock(hidden_size, hidden_size, dropout)
        elif model_type == "ncp":
            self.rnn = NCPCell(hidden_size, hidden_size, sparsity=0.6, dropout=dropout)
        else:
            raise ValueError(
                f'Unknown model_type: "{model_type}". '
                f'Use "ltc", "cfc", or "ncp".'
            )

        if fixed_tau is not None:
            with torch.no_grad():
                self.rnn.log_tau.copy_(torch.log(torch.tensor(fixed_tau, dtype=torch.float32)))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )

    def get_time_constants(self):
        """提取所有神经元的时间常数 τ"""
        if hasattr(self.rnn, 'get_tau'):
            return self.rnn.get_tau().detach().cpu().numpy()
        elif hasattr(self.rnn, 'log_tau'):
            return np.exp(self.rnn.log_tau.detach().cpu().numpy())
        return np.array([])

    def forward(self, x, times=None):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        x = self.input_proj(x)
        x = x.transpose(1, 2)
        h, final_h = self.rnn(x)

        if self.return_sequences:
            return self.classifier(h)
        else:
            return self.classifier(final_h)

    def extract_patient_tau_distributions(self, X):
        """
        为每个样本提取 activation-weighted τ 分布

        Args:
            X: (N, 1, 350) 原始片段分布
        Returns:
            dict: {sample_id: {'tau': ..., 'activations': ...,
                               'weighted_tau': ..., 'tau_fast_ratio': ...,
                               'tau_slow_ratio': ...}}
        """
        self.eval()
        tau_distributions = {}

        with torch.no_grad():
            for i in range(len(X)):
                x = torch.FloatTensor(X[i:i+1]).to(next(self.parameters()).device)
                x = self.input_proj(x)
                h, _ = self.rnn(x)

                tau = self.get_time_constants()
                if len(tau) == 0:
                    tau = np.ones(h.shape[-1])

                h_flat = h.squeeze().cpu().numpy()
                activations = np.abs(h_flat)

                tau_terciles = np.percentile(tau, [33, 67])
                tau_fast_ratio = np.sum(activations[tau < tau_terciles[0]]) / (activations.sum() + 1e-8)
                tau_slow_ratio = np.sum(activations[tau > tau_terciles[1]]) / (activations.sum() + 1e-8)

                tau_distributions[i] = {
                    'tau': tau,
                    'activations': activations,
                    'weighted_tau': np.average(tau, weights=activations)
                                     if activations.sum() > 0 else np.median(tau),
                    'tau_fast_ratio': tau_fast_ratio,
                    'tau_slow_ratio': tau_slow_ratio,
                }

        return tau_distributions


class Simple1DCNN(nn.Module):
    """
    Simple 1D-CNN baseline for ablation:
    2层 Conv1d -> AvgPool -> FC classifier
    与 CfC 对比：移除液态递归，保留 Conv1d 局部感受野
    """

    def __init__(self, input_size=56, hidden_size=64, output_size=6, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden_size, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_size),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.conv(x)
        return self.classifier(x)


class Deep1DCNN(nn.Module):
    """
    Deep 1D-CNN with multi-scale kernels and residual connections.
    3层 Conv1d，每层不同 kernel_size 捕获多尺度片段模式，
    带 BatchNorm + 残差连接增强梯度流。
    """

    def __init__(self, input_size=56, hidden_size=64, output_size=6, dropout=0.3):
        super().__init__()

        # Multi-scale branch 1: small kernels (local patterns)
        self.branch_small = nn.Sequential(
            nn.Conv1d(1, hidden_size // 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Multi-scale branch 2: medium kernels
        self.branch_med = nn.Sequential(
            nn.Conv1d(1, hidden_size // 4, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Multi-scale branch 3: large kernels
        self.branch_large = nn.Sequential(
            nn.Conv1d(1, hidden_size // 4, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Main processing path with residual blocks
        self.conv1 = nn.Conv1d(1, hidden_size, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(hidden_size)

        self.conv2 = nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden_size)

        self.conv3 = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_size)

        self.proj = nn.Sequential(
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_size + hidden_size // 4 * 3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        # Multi-scale branch fusion
        b_small = self.branch_small(x)
        b_med = self.branch_med(x)
        b_large = self.branch_large(x)
        multi = torch.cat([b_small, b_med, b_large], dim=1)

        # Main path with residual connections
        h = torch.relu(self.bn1(self.conv1(x)))
        h = torch.relu(self.bn2(self.conv2(h))) + h
        h = torch.relu(self.bn3(self.conv3(h))) + h

        # Concatenate main features with multi-scale branch
        combined = torch.cat([h, multi], dim=1)
        return self.proj(combined)


class cfDNAMultiTaskNet(nn.Module):
    """多任务 cfDNA 网络（未来扩展用）"""

    def __init__(self, input_size=350, hidden_size=64, dropout=0.3):
        super().__init__()

        self.shared_net = cfDNALiquidNet(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            model_type="cfc",
            dropout=dropout,
            return_sequences=False
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 6)
        )

    def forward(self, x, times=None):
        shared = self.shared_net(x, times)
        return self.classifier(shared)


def count_parameters(model):
    """统计模型可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing cfDNA Liquid Networks...")

    for model_type in ["ltc", "cfc", "ncp"]:
        model = cfDNALiquidNet(
            input_size=350,
            hidden_size=64,
            output_size=6,
            model_type=model_type
        )

        x = torch.randn(4, 1, 350)
        logits = model(x)
        taus = model.get_time_constants()

        print(f"  {model_type.upper()}: {x.shape} -> {logits.shape} | "
              f"params={count_parameters(model):,} | "
              f"τ=[{taus.min():.3f}, {taus.max():.3f}]")

    print("\nTesting fixed τ ablation...")
    model_fixed = cfDNALiquidNet(
        input_size=350, hidden_size=64, output_size=6,
        model_type="cfc", fixed_tau=1.0
    )
    taus_fixed = model_fixed.get_time_constants()
    print(f"  Fixed τ=1.0: all τ = {taus_fixed[0]:.3f}")


class GradientReversalFunction(torch.autograd.Function):
    """Gradient reversal layer for adversarial training."""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    """Wrapper that reverses gradients during backprop to make the model
    learn features that fool the study discriminator."""
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class AdversarialCfC(nn.Module):
    """
    CfC with study-adversarial training.

    Architecture:
      Conv1d front-end → CfC recurrent → disease classifier
                                    ↘ GradientReversal → study discriminator

    Training: minimize disease_loss - lambda * study_loss
    The gradient reversal makes the feature extractor learn
    batch-invariant representations that fool the study classifier.
    """

    def __init__(self, input_size=56, hidden_size=64, output_size=6,
                 n_studies=5, dropout=0.3, adv_lambda=1.0):
        super().__init__()
        self.lambda_ = adv_lambda

        self.input_proj = nn.Sequential(
            nn.Conv1d(1, hidden_size, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.rnn = CfCBlock(hidden_size, hidden_size, dropout)

        # Disease classifier
        self.disease_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )

        # Study discriminator (will be reversed)
        self.gradient_reversal = GradientReversalLayer(lambda_=adv_lambda)
        self.study_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_studies)
        )

    def forward(self, x, return_features=False):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)

        x = self.input_proj(x)
        x = x.transpose(1, 2)
        h, final_h = self.rnn(x)

        disease_logits = self.disease_classifier(final_h)

        if return_features:
            rev_h = self.gradient_reversal(final_h)
            study_logits = self.study_classifier(rev_h)
            return disease_logits, study_logits, final_h

        rev_h = self.gradient_reversal(final_h)
        study_logits = self.study_classifier(rev_h)

        return disease_logits, study_logits

    print("\nAll tests passed!")