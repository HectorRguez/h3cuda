from pathlib import Path
from unittest.mock import MagicMock

import pytest

from minimax_h3_blackwell.cli import main
from minimax_h3_blackwell.engine import H3Server, ServerConfig


def test_server_command_fl2va():
    cfg = ServerConfig(
        models_dir=Path("/models"),
        cache_dir=Path("/cache"),
        engine_bin=Path("/opt/tela/bin/tela"),
        partition="fl2va",
        listen="0.0.0.0:8765",
    )
    cmd = cfg.build_command()
    assert cmd[:2] == ["/opt/tela/bin/tela", "serve"]
    assert "dit=int8" in cmd
    assert "/models/diffusion_models/minimax-h3-fl2va-v11-8step-int8.safetensors" in cmd
    assert "--spark-warmup" in cmd
    assert cmd[cmd.index("--spark-warmup") + 1] == "0.25"
    assert "--spark-topk" in cmd
    assert cmd[cmd.index("--spark-topk") + 1] == "0.2"
    assert "--vae-tileshare" not in cmd
    assert "--radial-warmup" not in cmd
    assert "--pv-tau" not in cmd
    assert "--lora" in cmd and cmd[cmd.index("--lora") + 1] == "none"


def test_server_command_ref2va():
    cfg = ServerConfig(models_dir=Path("/models"), partition="ref2va")
    cmd = cfg.build_command()
    assert "/models/diffusion_models/minimax-h3-ref2va-v11-8step-int8.safetensors" in cmd
    assert cmd[cmd.index("--spark-topk") + 1] == "0.2"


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
    assert "spark-warmup=0.25" in payload["options"]
    assert "spark-topk=0.2" in payload["options"]

    with pytest.raises(ValueError):
        srv.render(prompt="test", out="/tmp/a.mp4", seconds=5.0, frames=124)


def test_cli_serve_dry_run_and_info(capsys):
    rc = main(["serve", "--dry-run", "--partition", "fl2va"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--spark-warmup 0.25" in out
    assert "--spark-topk 0.2" in out
    assert "--vae-tileshare" not in out
    assert "--radial-warmup" not in out

    rc_info = main(["info"])
    assert rc_info == 0
    info_out = capsys.readouterr().out
    assert '"spark-warmup=0.25"' in info_out


def test_cli_serve_step_skips_default_and_override(capsys):
    rc0 = main(["serve", "--dry-run", "--partition", "fl2va"])
    assert rc0 == 0
    out0 = capsys.readouterr().out
    assert "--step-cache off" in out0
    assert "--taylor-skips" not in out0

    rc2 = main(["serve", "--dry-run", "--partition", "fl2va", "--step-skips", "2"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "--step-cache taylor" in out2
    assert "--taylor-skips 2" in out2


def test_server_render_step_skips_override():
    srv = H3Server(ServerConfig(models_dir=Path("/models"), partition="fl2va"))
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"status": "ok"}
    srv._client = MagicMock()
    srv._client.post.return_value = mock_resp

    srv.render(prompt="test prompt", out=Path("/outputs/default.mp4"), seconds=10.0)
    payload0 = srv._client.post.call_args.kwargs["json"]
    assert "step-cache=off" in payload0["options"]

    srv.render(prompt="test prompt", out=Path("/outputs/fast.mp4"), seconds=10.0, step_skips=2)
    payload2 = srv._client.post.call_args.kwargs["json"]
    assert "step-cache=taylor" in payload2["options"]
    assert "taylor-skips=2" in payload2["options"]
