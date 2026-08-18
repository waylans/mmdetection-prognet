import pytest


torch = pytest.importorskip("torch")

from projects.ProGNet.prognet.utils.geometry import draw_gaussian, gaussian_radius


def test_gaussian_radius_is_non_negative():
    assert gaussian_radius(8, 11) >= 0


def test_draw_gaussian_peaks_at_center():
    heatmap = torch.zeros(16, 16)
    draw_gaussian(heatmap, (7, 5), 2)
    assert heatmap[5, 7] == 1
    assert heatmap.sum() > 1

