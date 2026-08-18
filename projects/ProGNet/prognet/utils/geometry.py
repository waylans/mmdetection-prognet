import math

import torch


def gaussian_radius(height, width, min_overlap=0.7):
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4 * a1 * c1))) / 2
    a2 = 4.0
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 4 * a2 * c2))) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4 * a3 * c3))) / (2 * a3)
    return min(r1, r2, r3)


def draw_gaussian(heatmap, center, radius):
    diameter = 2 * radius + 1
    coords = torch.arange(diameter, device=heatmap.device, dtype=heatmap.dtype) - radius
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    gaussian = torch.exp(-(x * x + y * y) / max(2 * (diameter / 6) ** 2, 1e-6))
    x0, y0 = int(center[0]), int(center[1])
    height, width = heatmap.shape[-2:]
    left, right = min(x0, radius), min(width - x0, radius + 1)
    top, bottom = min(y0, radius), min(height - y0, radius + 1)
    if left + right <= 0 or top + bottom <= 0:
        return heatmap
    masked_heatmap = heatmap[y0 - top : y0 + bottom, x0 - left : x0 + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    torch.maximum(masked_heatmap, masked_gaussian, out=masked_heatmap)
    return heatmap

