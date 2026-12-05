import pytest

from minimax_h3_blackwell.presets import KNOTS_8STEP_SHIFT6, frame_count, render_options


def test_frame_count_matches_h3_latent_grid():
    assert frame_count(5.0) == 124
    assert frame_count(10.0) == 243
    assert frame_count(1.0) == 39
    with pytest.raises(ValueError):
        frame_count(0)


def test_knots_count():
    knots = [float(x) for x in KNOTS_8STEP_SHIFT6.split(",")]
    assert len(knots) == 9
    assert knots[0] == 1.0
    assert knots[-1] == 0.0
    assert knots == sorted(knots, reverse=True)


def test_render_options_variants():
    broll = render_options("broll")
    assert "radial-warmup=0" in broll
    assert "spark-topk=0.12" in broll
    assert "spark-topk-late=0.08" in broll
    assert "step-cache=taylor" in broll
    assert "pv-tau=0.0" in broll
    assert "vae-tileshare=0" in broll

    pres = render_options("presenter", checkpoint="/models/ref2va.safetensors")
    assert pres[0] == "checkpoint=/models/ref2va.safetensors"
    assert "step-cache=reuse+taylor" in pres
    assert "reuse-blocks=45" in pres
    assert "vae-tileshare=0" in pres
