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
    assert "spark-warmup=0.25" in broll
    assert "spark-topk=0.2" in broll
    assert "reblock-reuse-all=on" in broll
    assert "step-cache=taylor" in broll
    assert "taylor-skips=3" in broll
    assert all(not opt.startswith(("radial-warmup", "pv-tau", "vae-tileshare", "spark-topk-late")) for opt in broll)

    pres = render_options("presenter", checkpoint="/models/ref2va.safetensors")
    assert pres[0] == "checkpoint=/models/ref2va.safetensors"
    assert "step-cache=taylor" in pres
    assert "spark-warmup=0.25" in pres

    noskip = render_options("broll", step_skips=0)
    assert "step-cache=off" in noskip
    assert all(not opt.startswith("taylor-skips=") for opt in noskip)

    skip2 = render_options("broll", step_skips=2)
    assert "step-cache=taylor" in skip2
    assert "taylor-skips=2" in skip2

    with pytest.raises(ValueError):
        render_options("broll", step_skips=4)
