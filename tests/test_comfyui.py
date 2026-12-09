import ast
import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from h3cuda.comfyui import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    MiniMaxH3BlackwellI2V,
    MiniMaxH3BlackwellRef2VA,
    MiniMaxH3BlackwellT2V,
    _output_mp4_path,
    _post_render,
    _to_server_path,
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

    i2v_schema = MiniMaxH3BlackwellI2V.INPUT_TYPES()
    assert "first_frame" in i2v_schema["required"]
    assert "last_frame" in i2v_schema["optional"]

    ref_schema = MiniMaxH3BlackwellRef2VA.INPUT_TYPES()
    assert "ref_image" in ref_schema["required"] and "audio_mode" in ref_schema["required"]
    assert "ref_audio" in ref_schema["optional"]
    assert "ref_image_2" in ref_schema["optional"]
    assert "ref_image_3" in ref_schema["optional"]


@pytest.mark.parametrize("folder_module_name", ["h3cuda", "ComfyUI-h3cuda"])
def test_comfyui_root_entrypoint_loads_like_custom_node_without_httpx(folder_module_name: str):
    """Simulate ComfyUI's exact nodes.py loader in a fresh interpreter with httpx blocked."""
    repo_root = Path(__file__).resolve().parent.parent
    probe = f"""
import importlib.abc, importlib.util, sys
from pathlib import Path

class BlockHttpx(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "httpx" or fullname.startswith("httpx."):
            raise ModuleNotFoundError("No module named 'httpx'")
        return None

sys.meta_path.insert(0, BlockHttpx())
repo_root = Path({str(repo_root)!r})
spec = importlib.util.spec_from_file_location({folder_module_name!r}, repo_root / "__init__.py")
mod = importlib.util.module_from_spec(spec)
sys.modules[{folder_module_name!r}] = mod
spec.loader.exec_module(mod)
assert set(mod.NODE_CLASS_MAPPINGS.keys()) == {{"MiniMaxH3BlackwellT2V", "MiniMaxH3BlackwellI2V", "MiniMaxH3BlackwellRef2VA"}}
assert set(mod.NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(mod.NODE_CLASS_MAPPINGS.keys())
"""
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0, f"ComfyUI import failed for {folder_module_name}: {res.stderr}"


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

    p_i2v = build_comfy_payload(
        prompt="smooth transition",
        out_path="/outputs/i2v.mp4",
        mode="fl2va",
        seconds=5.0,
        width=1344,
        height=768,
        seed=1,
        attention="spark",
        step_skips=2,
        first_frame="/outputs/f0.png",
        last_frame="/outputs/f1.png",
    )
    assert p_i2v["first_frame"] == "/outputs/f0.png"
    assert p_i2v["last_frame"] == "/outputs/f1.png"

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


def test_comfyui_shared_dir_docker_mapping_and_unique_names(tmp_path: Path, monkeypatch):
    host_dir = tmp_path / "outputs"
    host_dir.mkdir()
    monkeypatch.setenv("H3CUDA_COMFY_SHARED_DIR", str(host_dir))
    monkeypatch.setenv("H3CUDA_SERVER_SHARED_DIR", "/outputs")

    p1 = _output_mp4_path("h3cuda_t2v", 42, host_dir)
    p2 = _output_mp4_path("h3cuda_t2v", 42, host_dir)
    assert p1 != p2
    assert _to_server_path(p1, host_dir) == f"/outputs/{p1.name}"

    sub = host_dir / ".h3cuda_tmp_abc" / "first_frame.png"
    assert _to_server_path(sub, host_dir) == "/outputs/.h3cuda_tmp_abc/first_frame.png"


def test_post_render_surfaces_server_json_error():
    class ErrorHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.dumps({"ok": False, "error": "DiT checkpoint not found: /models/dit.safetensors"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ErrorHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with pytest.raises(RuntimeError, match="DiT checkpoint not found"):
            _post_render(url, {"prompt": "hi", "out": "/tmp/x.mp4"})
    finally:
        srv.shutdown()
        srv.server_close()


def test_colab_notebook_json_and_python_syntax():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "h3cuda_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}.py")
