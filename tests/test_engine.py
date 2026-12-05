from pathlib import Path

from minimax_h3_tela.engine import ServerConfig, TelaServer


def test_server_command_track_a_lightvae():
    cfg = ServerConfig(
        models_dir=Path("/models"),
        cache_dir=Path("/cache"),
        tela_bin=Path("/opt/tela/bin/tela"),
        partition="fl2va",
        track="int8",
        lightvae=True,
        listen="0.0.0.0:8765",
    )
    cmd = cfg.build_command()
    assert cmd[:2] == ["/opt/tela/bin/tela", "serve"]
    assert "dit=int8" in cmd
    assert "--video-vae" in cmd
    assert "--video-vae-decode" in cmd
    assert "/models/vae/minimax_h3_lightvae_12layer_int8_convrot.safetensors" in cmd
    assert "--vae-tileshare" in cmd
    assert cmd[cmd.index("--vae-tileshare") + 1] == "4"
    assert "--lora" in cmd and cmd[cmd.index("--lora") + 1] == "none"


def test_server_command_track_b_nvfp4_full_vae():
    cfg = ServerConfig(
        models_dir=Path("/models"),
        partition="ref2va",
        track="nvfp4",
        lightvae=False,
    )
    cmd = cfg.build_command()
    assert "dit=nvfp4" in cmd
    assert "/models/diffusion_models/minimax-h3-ref2va-v11-8step-nvfp4.safetensors" in cmd
    assert "--video-vae-decode" not in cmd
    assert cmd[cmd.index("--vae-tileshare") + 1] == "6"


def test_server_base_url_normalizes_wildcard():
    srv = TelaServer(ServerConfig(listen="0.0.0.0:9000"))
    assert srv.base_url == "http://127.0.0.1:9000"


def test_cli_serve_dry_run(capsys):
    from minimax_h3_tela.cli import main

    rc = main(["serve", "--dry-run", "--partition", "fl2va", "--lightvae"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--video-vae-decode" in out
    assert "--radial-warmup 4" in out
