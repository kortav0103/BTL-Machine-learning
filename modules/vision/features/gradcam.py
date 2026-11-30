"""Grad-CAM for a frozen CNN with a fitted, standardized binary linear probe."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F


@torch.enable_grad()
def predicted_class_map(encoder, layer, probe, image):
    """Return the saved probe's label and its normalized Grad-CAM on one BCHW tensor."""
    activations = []
    hook = layer.register_forward_hook(lambda _module, _inputs, output: activations.append(output))
    try:
        embedding = encoder(image.detach().requires_grad_(True))
    finally:
        hook.remove()
    (features,) = activations

    scaler, classifier = (step for _, step in probe.steps)
    if not isinstance(scaler, StandardScaler) or tuple(classifier.classes_) != (0, 1):
        raise ValueError("Expected a fitted StandardScaler followed by a binary linear probe.")
    label = int(probe.predict(embedding.detach().cpu().numpy())[0])
    weights = torch.as_tensor(classifier.coef_[0], device=image.device, dtype=image.dtype)
    scale = torch.as_tensor(scaler.scale_, device=image.device, dtype=image.dtype)
    # Centering and the intercept are constants with respect to the feature map.
    signed_score = (2 * label - 1) * (embedding @ (weights / scale))
    gradient, = torch.autograd.grad(signed_score.sum(), features)
    channel_weights = gradient.mean(dim=(-2, -1), keepdim=True)
    heatmap = (channel_weights * features).sum(dim=1, keepdim=True).relu().detach()
    heatmap = F.interpolate(heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False)
    heatmap /= heatmap.amax().clamp_min(torch.finfo(heatmap.dtype).tiny)
    return label, np.asarray(heatmap[0, 0].cpu())
