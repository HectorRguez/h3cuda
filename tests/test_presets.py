import pytest

from h3cuda.presets import KNOTS_8STEP_SHIFT6, frame_count, render_options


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
    assert "attention=spark" in broll
    assert "spark-warmup=0.25" in broll
    assert "spark-topk=0.2" in broll
    assert "spark-reuse-mask=on" in broll
    assert "step-skips=2" in broll
    assert "attn-cache-skips=1" in broll
    assert all(not opt.startswith(("taylor-skips=", "radial-warmup", "pv-tau", "vae-tileshare")) for opt in broll)

    dense = render_options("broll", attention="dense")
    assert "attention=dense" in dense
    assert "step-skips=2" in dense
    assert "attn-cache-skips=1" in dense
    assert all(not opt.startswith("spark-") for opt in dense)

    pres = render_options("presenter", checkpoint="/models/dit_ref2va_fp8.safetensors")
    assert pres[0] == "checkpoint=/models/dit_ref2va_fp8.safetensors"
    assert "attention=spark" in pres
    assert "step-skips=2" in pres
    assert "attn-cache-skips=1" in pres

    ref = render_options("ref2va", checkpoint="/models/dit_ref2va_fp8.safetensors")
    assert ref[0] == "checkpoint=/models/dit_ref2va_fp8.safetensors"
    assert "attention=spark" in ref

    exact = render_options("broll", step_skips=0, attn_cache_skips=0)
    assert "step-skips=0" in exact
    assert "attn-cache-skips=0" in exact

    skip3 = render_options("broll", step_skips=3)
    assert "step-skips=3" in skip3

    with pytest.raises(ValueError):
        render_options("broll", step_skips=4)
    with pytest.raises(ValueError):
        render_options("broll", attn_cache_skips=3)
    with pytest.raises(ValueError):
        render_options("broll", attention="invalid")  # type: ignore[arg-type]
