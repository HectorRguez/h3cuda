import importlib.util
from pathlib import Path

from h3cuda.comfyui import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    MiniMaxH3BlackwellI2V,
    MiniMaxH3BlackwellRef2VA,
    MiniMaxH3BlackwellT2V,
    build_comfy_payload,
)


def test_comfyui_node_mappings_and_schemas():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "MiniMaxH3BlackwellT2V",
        "MiniMaxH3BlackwellI2V",
        "MiniMaxH3BlackwellRef2VA",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    t2v_in = MiniMaxH3BlackwellT2V.INPUT_TYPES()["required"]
    assert "prompt" in t2v_in and "attention" in t2v_in and "step_skips" in t2v_in
    assert t2v_in["step_skips"][1]["default"] == 2

    i2v_in = MiniMaxH3BlackwellI2V.INPUT_TYPES()["required"]
    assert "first_frame" in i2v_in

    ref_schema = MiniMaxH3BlackwellRef2VA.INPUT_TYPES()
    assert "ref_image" in ref_schema["required"] and "audio_mode" in ref_schema["required"]
    assert "ref_audio" in ref_schema["optional"]
    assert "ref_image_2" in ref_schema["optional"]
    assert "ref_image_3" in ref_schema["optional"]


def test_comfyui_root_entrypoint_loads_like_custom_node():
    repo_root = Path(__file__).resolve().parent.parent
    init_py = repo_root / "__init__.py"
    spec = importlib.util.spec_from_file_location("h3cuda_custom_node", init_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.NODE_CLASS_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())
    assert set(mod.NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_DISPLAY_NAME_MAPPINGS.keys())


def test_build_comfy_payload_defaults_and_overrides():
    p = build_comfy_payload(
        prompt="rainy alley",
        out_path=Path("/tmp/out.mp4"),
        mode="broll",
        seconds=10.0,
        width=1344,
        height=768,
        seed=42,
        attention="spark",
        step_skips=0,
    )
    assert p["frames"] == 243
    assert p["size"] == "1344x768"
    assert p["audio"] == "none"
    assert "attention=spark" in p["options"]
    assert "step-skips=0" in p["options"]

    p_ref = build_comfy_payload(
        prompt="presenter speaking",
        out_path=Path("/tmp/ref.mp4"),
        mode="presenter",
        seconds=5.0,
        width=1344,
        height=768,
        seed=7,
        attention="dense",
        step_skips=2,
        refs=[Path("/tmp/img.png"), Path("/tmp/a.wav")],
        audio="forced",
    )
    assert p_ref["frames"] == 124
    assert p_ref["mode"] == "presenter"
    assert p_ref["audio"] == "forced"
    assert p_ref["refs"] == ["/tmp/img.png", "/tmp/a.wav"]
    assert "attention=dense" in p_ref["options"]
    assert "step-skips=2" in p_ref["options"]

    p_ref_gen = build_comfy_payload(
        prompt="subject in cafe",
        out_path=Path("/tmp/ref_gen.mp4"),
        mode="ref2va",
        seconds=5.0,
        width=1344,
        height=768,
        seed=7,
        attention="spark",
        step_skips=2,
        refs=[Path("/tmp/img.png")],
        audio="generate",
    )
    assert p_ref_gen["mode"] == "ref2va"
    assert p_ref_gen["audio"] == "generate"
    assert p_ref_gen["refs"] == ["/tmp/img.png"]
