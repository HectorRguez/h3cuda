from pathlib import Path
import sys
import types

from minimax_h3_blackwell.weights import BAKED_ARTIFACTS, OFFICIAL_H3_REPO, TURBO_LORAS, prepare_weights


def test_weight_specs_reference_official_hf_and_turbo():
    assert OFFICIAL_H3_REPO == "MiniMaxAI/MiniMax-H3"
    assert {s.partition for s in TURBO_LORAS} == {"fl2va", "ref2va"}
    assert "dit_fl2va_fp8.safetensors" in BAKED_ARTIFACTS
    assert "dit_ref2va_fp8.safetensors" in BAKED_ARTIFACTS
    assert "qwen3vl_50l_fp8.safetensors" in BAKED_ARTIFACTS
    assert "video_vae_fp8.safetensors" in BAKED_ARTIFACTS
    assert "audio_vae_fp32.safetensors" in BAKED_ARTIFACTS
    assert "tokenizer.json" in BAKED_ARTIFACTS


def test_prepare_weights_skips_when_already_baked(tmp_path: Path):
    for name in BAKED_ARTIFACTS:
        (tmp_path / name).write_bytes(b"ok")
    res = prepare_weights(tmp_path, engine_bin=Path("/opt/h3cuda/bin/h3cuda"), bake_fp8=True)
    assert res["status"] == "up_to_date"
    assert res["downloaded"] == []
    assert res["baked"] == []


def test_prepare_weights_invokes_h3cuda_bake(tmp_path: Path, monkeypatch):
    hf_dir = tmp_path / "hf_snap"
    (hf_dir / "FL2VA" / "tokenizer").mkdir(parents=True)
    (hf_dir / "FL2VA" / "tokenizer" / "tokenizer.json").write_text("{}")

    models_dir = tmp_path / "models"
    lora_dir = models_dir / "_loras"
    lora_dir.mkdir(parents=True)
    for spec in TURBO_LORAS:
        (lora_dir / spec.filename).write_bytes(b"0" * 1_000_001)

    called: list[list[str]] = []

    def fake_run(cmd, check=False):
        called.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        for name in BAKED_ARTIFACTS:
            if name != "tokenizer.json":
                (out_dir / name).write_bytes(b"baked")

    monkeypatch.setattr("minimax_h3_blackwell.weights.subprocess.run", fake_run)

    stub = types.ModuleType("huggingface_hub")
    stub.hf_hub_download = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not download loras"))
    stub.snapshot_download = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not download hf_dir"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)

    res = prepare_weights(
        models_dir,
        engine_bin=Path("/opt/h3cuda/bin/h3cuda"),
        hf_dir=hf_dir,
        bake_fp8=True,
    )
    assert len(called) == 1
    assert called[0][:2] == ["/opt/h3cuda/bin/h3cuda", "bake"]
    assert called[0][called[0].index("--hf-dir") + 1] == str(hf_dir)
    assert called[0][called[0].index("--out-dir") + 1] == str(models_dir)
    assert (models_dir / "tokenizer.json").is_file()
    assert set(res["baked"]) == set(BAKED_ARTIFACTS)
