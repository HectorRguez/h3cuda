from pathlib import Path
from unittest.mock import MagicMock

import pytest

from h3cuda.cli import main
from h3cuda.engine import H3Server, ServerConfig


def test_server_command_fl2va():
    cfg = ServerConfig(
        models_dir=Path("/models"),
        cache_dir=Path("/cache"),
        engine_bin=Path("/opt/h3cuda/bin/h3cuda"),
        partition="fl2va",
        listen="0.0.0.0:8765",
    )
    cmd = cfg.build_command()
    assert cmd[:2] == ["/opt/h3cuda/bin/h3cuda", "serve"]
    assert "/models/dit_fl2va_fp8.safetensors" in cmd
    assert cmd[cmd.index("--partition") + 1] == "fl2va"
    assert cmd[cmd.index("--attention") + 1] == "spark"
    assert cmd[cmd.index("--spark-warmup") + 1] == "0.25"
    assert cmd[cmd.index("--spark-topk") + 1] == "0.2"
    assert cmd[cmd.index("--spark-reuse-mask") + 1] == "on"
    assert cmd[cmd.index("--step-skips") + 1] == "2"
    assert cmd[cmd.index("--attn-cache-skips") + 1] == "1"
    assert cmd[cmd.index("--cuda-graph") + 1] == "on"
    assert "--vae-tileshare" not in cmd
    assert "--radial-warmup" not in cmd
    assert "--pv-tau" not in cmd


def test_server_command_ref2va_and_dense():
    cfg = ServerConfig(models_dir=Path("/models"), partition="ref2va", attention="dense")
    cmd = cfg.build_command()
    assert "/models/dit_ref2va_fp8.safetensors" in cmd
    assert cmd[cmd.index("--partition") + 1] == "ref2va"
    assert cmd[cmd.index("--attention") + 1] == "dense"


def test_server_base_url_normalizes_wildcard():
    srv = H3Server(ServerConfig(listen="0.0.0.0:9000"))
    assert srv.base_url == "http://127.0.0.1:9000"


def test_server_render_seconds_and_frames():
    srv = H3Server(ServerConfig(models_dir=Path("/models"), partition="fl2va"))
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"status": "ok"}
    srv._client = MagicMock()
    srv._client.post.return_value = mock_resp

    res = srv.render(prompt="test prompt", out=Path("/outputs/clip.mp4"), seconds=10.0, seed=7)
    assert res == {"status": "ok"}
    payload = srv._client.post.call_args.kwargs["json"]
    assert payload["frames"] == 243
    assert payload["out"] == "/outputs/clip.mp4"
    assert "attention=spark" in payload["options"]
    assert "spark-warmup=0.25" in payload["options"]
    assert "spark-topk=0.2" in payload["options"]
    assert "step-skips=2" in payload["options"]
    assert "attn-cache-skips=1" in payload["options"]

    with pytest.raises(ValueError):
        srv.render(prompt="test", out="/tmp/a.mp4", seconds=5.0, frames=124)


def test_cli_serve_dry_run_and_info(capsys):
    rc = main(["serve", "--dry-run", "--partition", "fl2va"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "/opt/h3cuda/bin/h3cuda serve" in out
    assert "--attention spark" in out
    assert "--spark-warmup 0.25" in out
    assert "--spark-topk 0.2" in out
    assert "--step-skips 2" in out
    assert "--attn-cache-skips 1" in out

    rc_info = main(["info"])
    assert rc_info == 0
    info_out = capsys.readouterr().out
    assert '"engine": "h3cuda"' in info_out
    assert '"license": "MIT"' in info_out
    assert '"attention=spark"' in info_out


def test_cli_serve_step_skips_and_dense_override(capsys):
    rc0 = main(["serve", "--dry-run", "--partition", "fl2va", "--attention", "dense", "--step-skips", "0", "--attn-cache-skips", "0"])
    assert rc0 == 0
    out0 = capsys.readouterr().out
    assert "--attention dense" in out0
    assert "--step-skips 0" in out0
    assert "--attn-cache-skips 0" in out0

    rc2 = main(["serve", "--dry-run", "--partition", "fl2va", "--step-skips", "2"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "--step-skips 2" in out2


def test_server_render_step_skips_and_attention_override():
    srv = H3Server(ServerConfig(models_dir=Path("/models"), partition="fl2va"))
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"status": "ok"}
    srv._client = MagicMock()
    srv._client.post.return_value = mock_resp

    srv.render(prompt="test prompt", out=Path("/outputs/default.mp4"), seconds=10.0)
    payload0 = srv._client.post.call_args.kwargs["json"]
    assert "step-skips=2" in payload0["options"]
    assert "attn-cache-skips=1" in payload0["options"]
    assert "attention=spark" in payload0["options"]

    srv.render(prompt="test prompt", out=Path("/outputs/exact.mp4"), seconds=10.0, attention="dense", step_skips=0, attn_cache_skips=0)
    payload2 = srv._client.post.call_args.kwargs["json"]
    assert "attention=dense" in payload2["options"]
    assert "step-skips=0" in payload2["options"]
    assert "attn-cache-skips=0" in payload2["options"]


def test_server_render_ref2va_without_and_with_lipsync():
    srv = H3Server(ServerConfig(models_dir=Path("/models"), partition="fl2va"))
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"status": "ok"}
    srv._client = MagicMock()
    srv._client.post.return_value = mock_resp

    # Image-only Ref2VA without lip-sync: auto-swaps to ref2va checkpoint and generates audio by default.
    srv.render(prompt="subject walks down street", out=Path("/outputs/ref_gen.mp4"), mode="ref2va", seconds=5.0, refs=[Path("/tmp/subj.png")])
    p1 = srv._client.post.call_args.kwargs["json"]
    assert p1["mode"] == "ref2va"
    assert p1["audio"] == "generate"
    assert p1["refs"] == ["/tmp/subj.png"]
    assert "checkpoint=/models/dit_ref2va_fp8.safetensors" in p1["options"]

    # Silent image-only Ref2VA: respects explicit audio="none".
    srv.render(prompt="subject walks", out=Path("/outputs/ref_none.mp4"), mode="ref2va", seconds=5.0, refs=[Path("/tmp/subj.png")], audio="none")
    p2 = srv._client.post.call_args.kwargs["json"]
    assert p2["audio"] == "none"

    # Lip-sync presenter mode with audio ref defaults to audio="forced".
    srv.render(prompt="speaking", out=Path("/outputs/lip.mp4"), mode="presenter", seconds=5.0, refs=[Path("/tmp/subj.png"), Path("/tmp/voice.wav")])
    p3 = srv._client.post.call_args.kwargs["json"]
    assert p3["audio"] == "forced"

    # Presenter mode with image-only ref safely falls back to audio="generate".
    srv.render(prompt="speaking", out=Path("/outputs/no_drv.mp4"), mode="presenter", seconds=5.0, refs=[Path("/tmp/subj.png")])
    p4 = srv._client.post.call_args.kwargs["json"]
    assert p4["audio"] == "generate"
