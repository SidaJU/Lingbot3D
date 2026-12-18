"""Contact geometry heads for the shared Gaussian prefix."""
import torch
import torch.nn.functional as F
from torch import nn


METRIC_UNIT_M = 0.1


def masked_mean(values, valid):
    valid = valid.bool()
    return torch.where(valid, values, 0.0).sum() / valid.sum().clamp_min(1)


class ContactGeometryHeads(nn.Module):
    def __init__(self, hidden_size, *, event_weight, distance_weight, sdf_weight, positive_weight):
        super().__init__()
        self.weights = {"event": event_weight, "distance": distance_weight, "sdf": sdf_weight}
        self.heads = nn.ModuleDict({
            name: nn.Linear(hidden_size, 2) for name, weight in self.weights.items() if weight > 0
        })
        self.positive_weight = positive_weight

    def _predict(self, tokens):
        pooled = tokens.mean(dim=1)
        return {name: head(pooled).float() for name, head in self.heads.items()}

    def predict(self, tokens):
        raw = self._predict(tokens)
        predictions = {}
        if "event" in raw:
            predictions["contact_probability"] = raw["event"].sigmoid()
        for name in ("distance", "sdf"):
            if name in raw:
                predictions[f"{name}_m"] = raw[name] * METRIC_UNIT_M
        return predictions

    def forward(self, tokens, targets):
        if targets is None or targets.shape != (tokens.shape[0], 5, 2):
            raise ValueError("Contact geometry supervision requires LeRobot targets with shape [B,5,2]")
        event, event_valid, distance, sdf, geometry_valid = targets.float().unbind(dim=1)
        predictions = self._predict(tokens)
        losses = {}
        if "event" in predictions:
            logits = predictions["event"]
            error = F.binary_cross_entropy_with_logits(
                logits, event, pos_weight=logits.new_full((2,), self.positive_weight), reduction="none",
            )
            losses["event"] = masked_mean(error, event_valid)
        # Express the metric regressions in units of 10 cm; Huber transitions at 1 cm.
        if "distance" in predictions:
            error = F.smooth_l1_loss(predictions["distance"], distance / METRIC_UNIT_M, beta=0.1, reduction="none")
            losses["distance"] = masked_mean(error, geometry_valid)
        if "sdf" in predictions:
            error = F.smooth_l1_loss(predictions["sdf"], sdf / METRIC_UNIT_M, beta=0.1, reduction="none")
            losses["sdf"] = masked_mean(error, geometry_valid)
        weighted = sum(self.weights[name] * loss for name, loss in losses.items())
        metrics = {f"contact_geometry/{name}_loss": loss.detach() for name, loss in losses.items()}
        metrics["contact_geometry/event_valid"] = event_valid.sum()
        metrics["contact_geometry/regression_valid"] = geometry_valid.sum()
        return weighted, metrics


def gaussian_normal_loss(prediction, teacher, image_valid):
    """Compare per-Gaussian camera-space normals with MoGe's top-view normal map."""
    teacher = teacher.float().permute(0, 3, 1, 2)
    pixel_valid = torch.isfinite(teacher).all(dim=1, keepdim=True) & (teacher.norm(dim=1, keepdim=True) > 0)
    teacher = torch.where(pixel_valid, teacher, 0.0)
    shape = prediction.shape[-2:]
    teacher = F.interpolate(teacher, size=shape, mode="bilinear", align_corners=False)
    mask = F.interpolate(pixel_valid.float(), size=shape, mode="bilinear", align_corners=False)[:, 0] >= 0.999
    mask = mask & image_valid.reshape(-1, 1, 1)
    teacher = F.normalize(teacher, dim=1, eps=1e-6)
    directions = F.normalize(prediction.float(), dim=1, eps=1e-6)
    return masked_mean(1.0 - (directions * teacher).sum(dim=1).clamp(-1.0, 1.0), mask)
