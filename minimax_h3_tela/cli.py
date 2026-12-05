"""CLI entrypoint for `minimax-h3-tela`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from minimax_h3_tela.engine import ServerConfig, TelaServer
from minimax_h3_tela.presets import DEFAULT_HEIGHT, DEFAULT_WIDTH, frame_count, mode_b_options
from minimax_h3_tela.weights import convert_lightvae_to_convrot_int8, prepare_weights


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = ServerConfig(
        models_dir=Path(args.models_dir),
        cache_dir=Path(args.cache_dir),
        tela_bin=Path(args.tela_bin),
        partition=args.partition,
        track=args.track,
        lightvae=args.lightvae,
        listen=args.listen,
        checkpoint=args.checkpoint,
        cuda_graph=args.cuda_graph,
    )
    cmd = cfg.build_command()
    if args.dry_run:
        print(" ".join(cmd))
        return 0
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    env = cfg.build_env()
    Path(env["CUDA_CACHE_PATH"]).mkdir(parents=True, exist_ok=True)
    os.execvpe(cmd[0], cmd, env)
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    frames = args.frames if args.frames is not None else frame_count(args.seconds)
    cfg = ServerConfig(
        models_dir=Path(args.models_dir),
        cache_dir=Path(args.cache_dir),
        tela_bin=Path(args.tela_bin),
        partition="ref2va" if args.mode == "presenter" else "fl2va",
        track=args.track,
        lightvae=args.lightvae,
        listen=args.listen,
    )
    refs = []
    if args.ref_image:
        refs.append(args.ref_image)
    if args.ref_audio:
        refs.append(args.ref_audio)

    with TelaServer(cfg) as srv:
        res = srv.render(
            prompt=args.prompt,
            out=args.out,
            frames=frames,
            mode=args.mode,
            width=args.width,
            height=args.height,
            seed=args.seed,
            first_frame=args.first_frame,
            refs=refs or None,
        )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_prepare_weights(args: argparse.Namespace) -> int:
    res = prepare_weights(
        Path(args.models_dir),
        tela_bin=Path(args.tela_bin),
        bake_int8=args.bake_int8,
        bake_nvfp4=args.bake_nvfp4,
        lightvae_src=Path(args.lightvae_src) if args.lightvae_src else None,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_convert_lightvae(args: argparse.Namespace) -> int:
    res = convert_lightvae_to_convrot_int8(
        Path(args.src),
        Path(args.out),
        swap_w1=not args.no_swap_w1,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    payload = {
        "tela_bin": os.environ.get("TELA_BIN", "/opt/tela/bin/tela"),
        "mode_b_broll_lightvae": mode_b_options("broll", lightvae=True),
        "mode_b_presenter_lightvae": mode_b_options("presenter", lightvae=True),
        "frames_5s": frame_count(5.0),
        "frames_10s": frame_count(10.0),
        "recommended_modal_burst": {"gpu": "RTX-PRO-6000", "cpu": 4, "memory_mib": 8192},
        "recommended_modal_warm": {"gpu": "RTX-PRO-6000", "cpu": 2, "memory_mib": 4096},
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="minimax-h3-tela", description="PyTorch-less CUDA MiniMax-H3 Mode B engine")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--models-dir", default=os.environ.get("TELA_MODELS", "/models"))
        sp.add_argument("--cache-dir", default=os.environ.get("TELA_CACHE", "/cache"))
        sp.add_argument("--tela-bin", default=os.environ.get("TELA_BIN", "/opt/tela/bin/tela"))

    p_srv = sub.add_parser("serve", help="Launch `tela serve` with locked Mode B flags")
    add_common(p_srv)
    p_srv.add_argument("--partition", choices=("fl2va", "ref2va"), default="fl2va")
    p_srv.add_argument("--track", choices=("int8", "nvfp4"), default="int8")
    p_srv.add_argument("--lightvae", action=argparse.BooleanOptionalAction, default=True)
    p_srv.add_argument("--listen", default="0.0.0.0:8765")
    p_srv.add_argument("--checkpoint", default=None)
    p_srv.add_argument("--cuda-graph", default="auto")
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved command and exit")
    p_srv.set_defaults(func=_cmd_serve)

    p_ren = sub.add_parser("render", help="One-shot render via local `tela serve`")
    add_common(p_ren)
    p_ren.add_argument("--prompt", required=True)
    p_ren.add_argument("-o", "--out", required=True)
    p_ren.add_argument("--mode", choices=("broll", "fl2va", "presenter"), default="broll")
    p_ren.add_argument("--track", choices=("int8", "nvfp4"), default="int8")
    p_ren.add_argument("--lightvae", action=argparse.BooleanOptionalAction, default=True)
    p_ren.add_argument("--seconds", type=float, default=10.0)
    p_ren.add_argument("--frames", type=int, default=None)
    p_ren.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p_ren.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p_ren.add_argument("--seed", type=int, default=42)
    p_ren.add_argument("--first-frame", default=None)
    p_ren.add_argument("--ref-image", default=None)
    p_ren.add_argument("--ref-audio", default=None)
    p_ren.add_argument("--listen", default="127.0.0.1:8765")
    p_ren.set_defaults(func=_cmd_render)

    p_prep = sub.add_parser("prepare-weights", help="Download base weights and pre-fold 8-step v1.1 LoRAs")
    add_common(p_prep)
    p_prep.add_argument("--bake-int8", action=argparse.BooleanOptionalAction, default=True)
    p_prep.add_argument("--bake-nvfp4", action=argparse.BooleanOptionalAction, default=False)
    p_prep.add_argument("--lightvae-src", default=None, help="Optional path to lightvae-lite-h3-decoder.safetensors")
    p_prep.set_defaults(func=_cmd_prepare_weights)

    p_lv = sub.add_parser("convert-lightvae", help="Convert 12-layer LightVAE safetensors to ConvRot-256 INT8")
    p_lv.add_argument("--src", required=True)
    p_lv.add_argument("--out", required=True)
    p_lv.add_argument("--no-swap-w1", action="store_true")
    p_lv.set_defaults(func=_cmd_convert_lightvae)

    p_info = sub.add_parser("info", help="Show locked Mode B preset configuration")
    p_info.set_defaults(func=_cmd_info)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
