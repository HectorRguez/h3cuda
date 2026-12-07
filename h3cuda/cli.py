"""CLI entrypoint for `h3cuda` (standalone `h3cuda` Blackwell CUDA engine)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from h3cuda.engine import H3Server, ServerConfig
from h3cuda.presets import DEFAULT_HEIGHT, DEFAULT_WIDTH, frame_count, render_options
from h3cuda.weights import prepare_weights


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = ServerConfig(
        models_dir=Path(args.models_dir),
        cache_dir=Path(args.cache_dir),
        engine_bin=Path(args.engine_bin),
        partition=args.partition,
        listen=args.listen,
        checkpoint=args.checkpoint,
        attention=args.attention,
        cuda_graph=args.cuda_graph,
        step_skips=args.step_skips,
        attn_cache_skips=args.attn_cache_skips,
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
    refs: list[str] = list(args.ref_image or [])
    if args.ref_audio:
        refs.append(args.ref_audio)
    use_ref2va = args.mode in ("ref2va", "presenter") or bool(refs)
    cfg = ServerConfig(
        models_dir=Path(args.models_dir),
        cache_dir=Path(args.cache_dir),
        engine_bin=Path(args.engine_bin),
        partition="ref2va" if use_ref2va else "fl2va",
        listen=args.listen,
        attention=args.attention,
        step_skips=args.step_skips,
        attn_cache_skips=args.attn_cache_skips,
    )

    with H3Server(cfg) as srv:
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
            audio=args.audio,
            attention=args.attention,
            step_skips=args.step_skips,
            attn_cache_skips=args.attn_cache_skips,
        )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_prepare_weights(args: argparse.Namespace) -> int:
    res = prepare_weights(
        Path(args.models_dir),
        engine_bin=Path(args.engine_bin),
        hf_dir=Path(args.hf_dir) if args.hf_dir else None,
        bake_fp8=args.bake_fp8,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_info(_: argparse.Namespace) -> int:
    payload = {
        "engine": "h3cuda",
        "license": "MIT",
        "engine_bin": os.environ.get("H3CUDA_BIN", "/opt/h3cuda/bin/h3cuda"),
        "options_broll": render_options("broll"),
        "options_presenter": render_options("presenter"),
        "frames_5s": frame_count(5.0),
        "frames_10s": frame_count(10.0),
        "recommended_container_burst": {"gpu": "RTX-PRO-6000", "cpu": 4, "memory_mib": 8192},
        "recommended_container_warm": {"gpu": "RTX-PRO-6000", "cpu": 2, "memory_mib": 4096},
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="h3cuda",
        description="Standalone MIT-licensed RTX Blackwell (sm_120a) CUDA inference engine for MiniMax-H3",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--models-dir", default=os.environ.get("H3CUDA_MODELS", "/models"))
        sp.add_argument("--cache-dir", default=os.environ.get("H3CUDA_CACHE", "/cache"))
        sp.add_argument("--engine-bin", default=os.environ.get("H3CUDA_BIN", "/opt/h3cuda/bin/h3cuda"))

    p_srv = sub.add_parser("serve", help="Launch the standalone `h3cuda` CUDA HTTP server")
    add_common(p_srv)
    p_srv.add_argument("--partition", choices=("fl2va", "ref2va"), default="fl2va")
    p_srv.add_argument("--listen", default="0.0.0.0:8765")
    p_srv.add_argument("--checkpoint", default=None)
    p_srv.add_argument("--attention", choices=("spark", "dense"), default="spark")
    p_srv.add_argument("--cuda-graph", choices=("on", "off"), default="on")
    p_srv.add_argument(
        "--step-skips",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help="Middle denoising steps to skip (default 2 = 6/8 non-consecutive Taylor, 0 = exact 8/8, 3 = 5/8)",
    )
    p_srv.add_argument(
        "--attn-cache-skips",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="VRAM-backed FP8 interior-layer attention cache steps (default 1 = Step 4->6, 0 = off)",
    )
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved command and exit")
    p_srv.set_defaults(func=_cmd_serve)

    p_ren = sub.add_parser("render", help="One-shot render via local `h3cuda` HTTP server")
    add_common(p_ren)
    p_ren.add_argument("--prompt", required=True)
    p_ren.add_argument("-o", "--out", required=True)
    p_ren.add_argument("--mode", choices=("broll", "fl2va", "ref2va", "presenter"), default="broll")
    p_ren.add_argument("--seconds", type=float, default=10.0)
    p_ren.add_argument("--frames", type=int, default=None)
    p_ren.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p_ren.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p_ren.add_argument("--seed", type=int, default=42)
    p_ren.add_argument("--first-frame", default=None)
    p_ren.add_argument(
        "--ref-image",
        action="append",
        default=[],
        help="Reference image path for Ref2VA (repeatable for multi-reference scenes)",
    )
    p_ren.add_argument("--ref-audio", default=None, help="Optional reference or driving audio path")
    p_ren.add_argument(
        "--audio",
        choices=("none", "generate", "forced"),
        default=None,
        help="Audio mode: 'generate' (synthesize speech/SFX, or clone voice if --ref-audio given), 'forced' (lip-sync lock), or 'none'",
    )
    p_ren.add_argument("--attention", choices=("spark", "dense"), default="spark")
    p_ren.add_argument(
        "--step-skips",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help="Middle denoising steps to skip (default 2 = 6/8 non-consecutive Taylor, 0 = exact 8/8, 3 = 5/8)",
    )
    p_ren.add_argument(
        "--attn-cache-skips",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="VRAM-backed FP8 interior-layer attention cache steps (default 1 = Step 4->6, 0 = off)",
    )
    p_ren.add_argument("--listen", default="127.0.0.1:8765")
    p_ren.set_defaults(func=_cmd_render)

    p_prep = sub.add_parser(
        "prepare-weights",
        help="Download official MiniMaxAI/MiniMax-H3 + LightX2V Turbo LoRAs and bake native Blackwell FP8 weights",
    )
    add_common(p_prep)
    p_prep.add_argument("--hf-dir", default=None, help="Optional existing local MiniMaxAI/MiniMax-H3 snapshot path")
    p_prep.add_argument("--bake-fp8", action=argparse.BooleanOptionalAction, default=True)
    p_prep.set_defaults(func=_cmd_prepare_weights)

    p_info = sub.add_parser("info", help="Show default preset configuration")
    p_info.set_defaults(func=_cmd_info)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
