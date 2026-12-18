"""Spatial first-contact targets and exact fingertip mesh distance queries."""
import torch
import torch.nn.functional as F

METRIC_UNIT_M = 0.1
CONTACT_SIGMA_M = 0.015
GEOMETRY_RADIUS_M = 0.10


def metric_float(value):
    return value.view(torch.float32) if value.dtype == torch.int32 else value.float()


@torch.no_grad()
def project_contact_uv(points, point_valid, intrinsics, extrinsics, target_hw):
    """Normalized source-image coordinates of the tracked replay contact points."""
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = metric_float(points)
        k, e = metric_float(intrinsics), metric_float(extrinsics)
        camera_points = points @ e[:, :3, :3].transpose(1, 2) + e[:, None, :3, 3]
        projected = camera_points @ k.transpose(1, 2)
        z = camera_points[..., 2]
        uv = projected[..., :2] / z[..., None].clamp_min(1e-6)
        uv = uv / uv.new_tensor([target_hw[1], target_hw[0]])
        valid = (point_valid.bool() & (z > 1e-6) & torch.isfinite(uv).all(dim=-1)
                 & ((uv >= 0) & (uv < 1)).all(dim=-1))
        return torch.where(valid[..., None], uv, float("nan")), valid


def query_centers(depth, intrinsics, extrinsics, target_hw):
    """Unproject decoder depths with FP32 camera matrices and source-grid centers."""
    with torch.autocast(device_type=depth.device.type, enabled=False):
        z = depth.detach().float().squeeze(1)
        h, w = z.shape[-2:]
        target_h, target_w = target_hw
        k, e = metric_float(intrinsics), metric_float(extrinsics)
        y, x = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij")
        u, v = (x.float()+.5)*target_w/w, (y.float()+.5)*target_h/h
        xyz = torch.stack(((u-k[:,None,None,0,2])*z/k[:,None,None,0,0],
                           (v-k[:,None,None,1,2])*z/k[:,None,None,1,1], z), dim=-1).flatten(1,2)
        inv = torch.linalg.inv(e)
        return xyz @ inv[:,:3,:3].transpose(1,2) + inv[:,None,:3,3]


def _mean(values, mask):
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


def convex_mesh_sdf(points, triangles, chunk_size=1024):
    """Exact distance to a closed convex triangular mesh, outside positive."""
    a, b, c = triangles.unbind(dim=1)
    n = F.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1)
    if not points.numel():
        return points.new_empty(0)
    outputs = []
    for query in points.split(chunk_size):
        p = query[:, None, :]
        plane = ((p - a) * n).sum(-1)
        projection = p - plane[..., None] * n
        inside_face = torch.ones_like(plane, dtype=torch.bool)
        edge_distance = torch.full_like(plane, float("inf"))
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            offset = p - start
            t = ((offset * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
            edge_distance = torch.minimum(edge_distance, (offset - t[..., None] * edge).square().sum(-1))
            cross = torch.cross(edge.expand_as(projection), projection - start, dim=-1)
            inside_face &= (cross * n).sum(-1) >= -1e-9
        squared = torch.where(inside_face, plane.square(), edge_distance).min(dim=1).values
        distance = squared.clamp_min(0).sqrt()
        outputs.append(torch.where((plane <= 1e-7).all(dim=1), -distance, distance))
    return torch.cat(outputs)


@torch.no_grad()
def spatial_targets(means, targets, intrinsics, extrinsics, target_hw, grid_hw, image_valid=None):
    """Generate maps at the decoder's source-pixel grid and actual 3D centers.

    Contact uses a metric-width kernel at the tracked first-contact candidate.
    When no decoder center is close enough to represent a positive candidate,
    the projected localization target bootstraps that hand. Geometry queries the convex finger
    surfaces at detached Gaussian centers. No teacher monocular depth is
    interpreted as metric ground truth.
    """
    batch, count, _ = means.shape
    height, width = grid_hw
    if count != height * width:
        raise ValueError("Gaussian center and contact grid sizes disagree")
    device = means.device
    # Keep distance geometry in FP32 even inside mixed-precision training.
    with torch.autocast(device_type=device.type, enabled=False):
        means = means.detach().float()
        points = metric_float(targets["points"])
        point_valid = targets["point_valid"].bool()
        event = targets["event"].bool()
        event_valid = targets["event_valid"].bool()
        geometry_valid = targets["geometry_valid"].bool()
        poses = metric_float(targets["poses"])
        triangles = metric_float(targets["triangles"])
        triangle_valid = targets["triangle_valid"].bool()
        k, e = metric_float(intrinsics), metric_float(extrinsics)
        camera_points = torch.einsum("bij,bhj->bhi", e[:, :3, :3], points) + e[:, None, :3, 3]
        z = camera_points[..., 2]
        xy = torch.einsum("bij,bhj->bhi", k, camera_points)[..., :2] / z[..., None].clamp_min(1e-6)
        ys, xs = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        target_h, target_w = target_hw
        u = (xs.flatten().float() + 0.5) * target_w / width
        v = (ys.flatten().float() + 0.5) * target_h / height
        dx = (u[None, :, None] - xy[:, None, :, 0]) * z[:, None, :] / k[:, None, 0, 0:1]
        dy = (v[None, :, None] - xy[:, None, :, 1]) * z[:, None, :] / k[:, None, 1, 1:2]
        projected = torch.exp(-(dx.square() + dy.square()) / (2 * CONTACT_SIGMA_M ** 2))
        point_distance_sq = (means[:, :, None] - points[:, None]).square().sum(-1)
        world_probability = torch.exp(-point_distance_sq / (2 * CONTACT_SIGMA_M ** 2))
        # A positive target must be represented by at least one nearby center.
        # Until the reconstruction reaches the target, supervise its source ray
        # rather than presenting an all-negative contact map.
        anchored = (point_distance_sq.amin(dim=1) <= (2 * CONTACT_SIGMA_M) ** 2) & point_valid
        probability = torch.where(anchored[:, None, :], world_probability, projected)
        probability *= event[:, None, :].float()
        in_frame = (z > 1e-6) & (xy[..., 0] >= 0) & (xy[..., 0] < target_w) & (xy[..., 1] >= 0) & (xy[..., 1] < target_h)
        event_mask = event_valid & (~event | (point_valid & in_frame))
        if image_valid is not None:
            event_mask &= image_valid.reshape(-1, 1).bool()
            geometry_valid = geometry_valid & image_valid.reshape(-1, 1).bool()
        event_mask = event_mask[:, None, :].expand(-1, count, -1)
        region = point_distance_sq <= GEOMETRY_RADIUS_M ** 2
        geom_mask = region & geometry_valid[:, None] & point_valid[:, None] & torch.isfinite(means).all(-1, keepdim=True)
        distance = means.new_zeros((batch, count, 2))
        sdf = torch.zeros_like(distance)
        for b in range(batch):
            for hand in range(2):
                mask = geom_mask[b, :, hand]
                query = means[b, mask]
                if not query.numel():
                    continue
                values = []
                for finger in range(2):
                    pose = poses[b, hand, finger]
                    local = (query - pose[:3, 3]) @ pose[:3, :3]
                    mesh = triangles[b, hand, finger, triangle_valid[b, hand, finger]]
                    values.append(convex_mesh_sdf(local, mesh))
                values = torch.stack(values, -1)
                closest = values.abs().argmin(-1, keepdim=True)
                signed = values.gather(-1, closest).squeeze(-1)
                sdf[b, mask, hand] = signed
                distance[b, mask, hand] = signed.abs()
    return probability, event_mask, distance, sdf, geom_mask, anchored & event & event_valid


def field_loss(raw, means, targets, intrinsics, extrinsics, target_hw, weights, image_valid=None,
               return_maps=False):
    b, _, h, w = raw.shape
    p, pm, d, s, gm, anchor = spatial_targets(means, targets, intrinsics, extrinsics, target_hw, (h, w), image_valid)
    logits, dp, sp = raw.float().permute(0, 2, 3, 1).reshape(b, h*w, 6).split(2, dim=-1)
    # Balance contact neighborhoods against background, without adding weight
    # to frames that have an invalid event label.
    positive = pm & (p >= 0.1)
    negative = pm & ~positive
    err = F.binary_cross_entropy_with_logits(logits, p, reduction="none")
    pos_loss, neg_loss = _mean(err, positive), _mean(err, negative)
    groups = positive.any().float() + negative.any().float()
    event_loss = (pos_loss + neg_loss) / groups.clamp_min(1)
    dist_loss = _mean(F.smooth_l1_loss(F.softplus(dp), d / METRIC_UNIT_M, beta=0.1, reduction="none"), gm)
    sdf_loss = _mean(F.smooth_l1_loss(sp, s / METRIC_UNIT_M, beta=0.1, reduction="none"), gm)
    losses = {"event": event_loss, "distance": dist_loss, "sdf": sdf_loss}
    total = sum(weights[name] * loss for name, loss in losses.items())
    metrics = {f"contact_geometry/{name}_loss": loss.detach() for name, loss in losses.items()}
    metrics.update({"contact_geometry/event_valid": pm.sum().detach(),
                    "contact_geometry/positive_pixels": positive.sum().detach(),
                    "contact_geometry/anchored_positive_hands": anchor.sum().detach(),
                    "contact_geometry/regression_valid": gm.sum().detach()})
    if return_maps:
        # Reuse the exact masked supervision from this training forward.
        def grid(value):
            return value.detach().reshape(b, h, w, 2).permute(0, 3, 1, 2)

        maps = {"contact_probability_map": grid(p), "event_valid_map": grid(pm),
                "distance_map_m": grid(d), "sdf_map_m": grid(s), "geometry_valid_map": grid(gm),
                "anchored_positive_hands": anchor.detach()}
        return total, metrics, maps
    return total, metrics


def field_predictions(raw):
    logits, distance, sdf = raw.float().split(2, dim=1)
    return {"contact_probability_map": logits.sigmoid(),
            "distance_map_m": F.softplus(distance) * METRIC_UNIT_M,
            "sdf_map_m": sdf * METRIC_UNIT_M}
