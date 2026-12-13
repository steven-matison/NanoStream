
import numpy as np

from dashcam_walker import HUD_MASKS, mask_hud


def test_mask_hud_blacks_zones_on_a_copy():
    f = np.full((720, 1280, 3), 200, np.uint8)
    out = mask_hud(f, HUD_MASKS["pdr"])
    assert f.min() == 200                               # the picture keeps its overlay
    assert out[700, 640].max() == 0                      # the G and RPM band
    assert out[50, 100].max() == 0                       # the speed readout
    assert out[360, 640].min() == 200                    # the road
    assert mask_hud(f, HUD_MASKS["none"]) is f
