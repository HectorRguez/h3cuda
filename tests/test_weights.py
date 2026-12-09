from pathlib import Path
import sys
import types

from h3cuda.weights import BAKED_ARTIFACTS, OFFICIAL_H3_REPO, TURBO_LORAS, prepare_weights


def test_weight_specs_reference_official_hf_and_turbo():
    assert OFFICIAL_H3_REPO == "MiniMaxAI/MiniMax-H3"
    assert {s.partition for s in TURBO_LORAS} == {"fl2va", "ref2va"}
    assert "dit_fl2va_fp8.safetensors" in BAKED_ARTIFACTS
    assert "dit_ref2va_fp8.safetensors" in BAKED_ARTIFACTS
    assert "qwen3vl_50l_fp8.safetensors" in BAKED_ARTIFACTS
    assert "video_vae_bf16.safetensors" in BAKED_ARTIFACTS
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

    monkeypatch.setattr("h3cuda.weights.subprocess.run", fake_run)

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


def test_prepare_weights_filters_duplicate_hf_files(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    snap_calls: list[dict] = []

    def fake_snapshot(**kwargs):
        snap_calls.append(kwargs)
        snap = tmp_path / "snap"
        (snap / "FL2VA" / "tokenizer").mkdir(parents=True, exist_ok=True)
        (snap / "FL2VA" / "tokenizer" / "tokenizer.json").write_text("{}")
        return str(snap)

    def fake_lora(repo, filename, **kwargs):
        p = Path(kwargs["local_dir"]) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * 1_000_001)
        return str(p)

    stub = types.ModuleType("huggingface_hub")
    stub.snapshot_download = fake_snapshot
    stub.hf_hub_download = fake_lora
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    monkeypatch.setattr("h3cuda.weights.subprocess.run", lambda cmd, check=False: None)

    prepare_weights(models_dir, engine_bin=Path("/opt/h3cuda/bin/h3cuda"), partitions="fl2va", bake_fp8=True)
    assert len(snap_calls) == 1
    patterns = snap_calls[0]["allow_patterns"]
    assert any(p.startswith("FL2VA/transformer/") for p in patterns)
    assert not any(p.startswith("Ref2VA/") for p in patterns)


def test_prepare_weights_low_disk_stages_and_cleans_up(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    stages: list[tuple[list[str], list[str]]] = []

    def fake_snapshot(**kwargs):
        snap = Path(kwargs["local_dir"])
        cache = Path(kwargs["cache_dir"])
        assert "_hf_stage" in str(cache)
        (snap / "FL2VA" / "tokenizer").mkdir(parents=True, exist_ok=True)
        (snap / "FL2VA" / "tokenizer" / "tokenizer.json").write_text("{}")
        (cache / "blob.bin").write_bytes(b"temp")
        return str(snap)

    def fake_lora(repo, filename, **kwargs):
        assert "_hf_stage" in str(kwargs["cache_dir"])
        p = Path(kwargs["local_dir"]) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * 1_000_001)
        return str(p)

    def fake_run(cmd, check=False):
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        flags = [a for a in cmd if a.startswith("--no-")]
        stages.append((flags, list(cmd)))
        if "--no-video-vae" not in flags:
            (out_dir / "video_vae_bf16.safetensors").write_bytes(b"ok")
        if "--no-audio-vae" not in flags:
            (out_dir / "audio_vae_fp32.safetensors").write_bytes(b"ok")
        if "--no-text" not in flags:
            (out_dir / "qwen3vl_50l_fp8.safetensors").write_bytes(b"ok")
        if "--no-fl2va" not in flags:
            (out_dir / "dit_fl2va_fp8.safetensors").write_bytes(b"ok")
        if "--no-ref2va" not in flags:
            (out_dir / "dit_ref2va_fp8.safetensors").write_bytes(b"ok")

    stub = types.ModuleType("huggingface_hub")
    stub.snapshot_download = fake_snapshot
    stub.hf_hub_download = fake_lora
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)
    monkeypatch.setattr("h3cuda.weights.subprocess.run", fake_run)

    res = prepare_weights(
        models_dir,
        engine_bin=Path("/opt/h3cuda/bin/h3cuda"),
        partitions="both",
        low_disk=True,
    )
    assert len(stages) == 4
    assert not (models_dir / "_hf_stage").exists()
    assert set(res["baked"]) == set(BAKED_ARTIFACTS)

    # Re-running is a clean no-op
    res2 = prepare_weights(models_dir, engine_bin=Path("/opt/h3cuda/bin/h3cuda"), partitions="both", low_disk=True)
    assert res2["status"] == "up_to_date"
