import pytest


torch = pytest.importorskip("torch")

from projects.ProGNet.prognet.models.point_head import CrossModalPointHead


def test_point_head_outputs_and_prompts():
    module = CrossModalPointHead(
        in_channels=32,
        hidden_channels=32,
        max_points=4,
        score_threshold=0.0,
    )
    visible = torch.randn(2, 32, 8, 10)
    thermal = torch.randn(2, 32, 8, 10)
    heatmap, size = module(visible, thermal)
    points, labels = module.points(heatmap, prompt_size=1024)
    assert heatmap.shape == (2, 1, 8, 10)
    assert size.shape == (2, 2, 8, 10)
    assert len(points) == 2
    assert all(point.shape == (4, 2) for point in points)
    assert all(label.shape == (4,) for label in labels)

