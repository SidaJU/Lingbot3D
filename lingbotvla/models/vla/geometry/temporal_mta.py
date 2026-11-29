from __future__ import annotations
import torch
from torch import Tensor, nn
import torch.nn.functional as F

class MotionAwareTemporalEncoder(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, dim_feedforward=dim*4, dropout=dropout, batch_first=True, norm_first=True, activation='gelu')
        self.layers = nn.ModuleList([layer for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
    def forward(self, query: Tensor, layer_features: list[Tensor] | None = None) -> Tensor:
        if query.ndim != 4: raise ValueError(f'query must be [B,T,K,D], got {tuple(query.shape)}')
        b,t,k,d = query.shape
        x = query.reshape(b*t,k,d)
        if layer_features:
            feats=[]
            for f in layer_features:
                if f.ndim != 4 or f.shape[:3] != (b,t,k): raise ValueError(f'MTA feature shape mismatch: {tuple(f.shape)}')
                feats.append(f.reshape(b*t,k,d))
            x = x + torch.stack(feats).mean(0)
        x = x.reshape(b,t*k,d).transpose(1,2)
        x = F.avg_pool1d(x, kernel_size=max(1,k), stride=max(1,k)).transpose(1,2)
        x = x.unsqueeze(2).expand(b,t,k,d).reshape(b*t,k,d)
        for block in self.layers: x = block(x)
        return self.norm(x).reshape(b,t,k,d)

def flow_supervision_loss(pred_flow: Tensor, target_flow: Tensor, valid_mask: Tensor | None = None, channel_weights=(1.,1.)) -> Tensor:
    if pred_flow.shape != target_flow.shape: raise ValueError(f'flow shape mismatch: {tuple(pred_flow.shape)} vs {tuple(target_flow.shape)}')
    diff=(pred_flow.float()-target_flow.float()).abs()
    if diff.shape[-1] == len(channel_weights): diff=diff*pred_flow.new_tensor(channel_weights)
    if valid_mask is not None:
        while valid_mask.ndim < diff.ndim: valid_mask=valid_mask.unsqueeze(-1)
        diff=diff*valid_mask.to(diff.dtype)
        return diff.sum()/valid_mask.to(diff.dtype).sum().clamp_min(1.)/diff.shape[-1]
    return diff.mean()


def estimate_rgb_flow(current_rgb: Tensor, future_rgb: Tensor, output_size: int = 32) -> Tensor:
    """Generate a dense forward flow target from paired RGB tensors using Farneback."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise ImportError("opencv-python is required for RGB flow target generation") from exc
    cur = current_rgb[:, 0] if current_rgb.ndim == 5 else current_rgb
    fut = future_rgb[:, 0] if future_rgb.ndim == 6 else future_rgb[:, 0] if future_rgb.ndim == 5 else future_rgb
    if cur.ndim != 4 or fut.ndim != 4:
        raise ValueError(f"Expected current/future RGB tensors, got {tuple(cur.shape)} and {tuple(fut.shape)}")
    values = []
    for a, b in zip(cur.detach().float().cpu().permute(0, 2, 3, 1).numpy(),
                    fut.detach().float().cpu().permute(0, 2, 3, 1).numpy()):
        a = np.clip(a, 0, 1) if a.min() >= 0 else (a + 1) / 2
        b = np.clip(b, 0, 1) if b.min() >= 0 else (b + 1) / 2
        ga = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor((b * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow = cv2.resize(flow, (output_size, output_size), interpolation=cv2.INTER_AREA)
        values.append(flow)
    return torch.from_numpy(np.stack(values)).to(device=current_rgb.device, dtype=current_rgb.dtype)
