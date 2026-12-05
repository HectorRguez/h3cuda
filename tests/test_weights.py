from pathlib import Path

from minimax_h3_blackwell.weights import BAKE_PAIRS, BASE_DOWNLOADS, prepare_weights


def test_weight_specs_are_consistent():
    dests = {spec.dest_rel for spec in BASE_DOWNLOADS}
    for base_rel, lora_rel, _ in BAKE_PAIRS:
        assert base_rel in dests
        assert lora_rel in dests


def test_prepare_weights_skips_existing_and_bakes(tmp_path: Path, monkeypatch):
    for spec in BASE_DOWNLOADS:
        p = tmp_path / spec.dest_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * 1_000_001)

    called: list[list[str]] = []

    def fake_run(cmd, check=False):
        called.append(cmd)
        out_path = Path(cmd[cmd.index("--out") + 1])
        out_path.write_bytes(b"baked")

    monkeypatch.setattr("minimax_h3_blackwell.weights.subprocess.run", fake_run)

    # Stub huggingface_hub so prepare_weights needs no network or optional dep in unit tests.
    import sys
    import types

    stub = types.ModuleType("huggingface_hub")
    stub.hf_hub_download = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not download"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", stub)

    res = prepare_weights(tmp_path, engine_bin=Path("/opt/tela/bin/tela"), bake_int8=True)
    assert res["downloaded"] == []
    assert len(res["baked"]) == 2
    assert len(called) == 2
    assert called[0][:2] == ["/opt/tela/bin/tela", "quantize"]
