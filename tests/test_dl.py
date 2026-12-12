"""mlpilot.dl: the deep-learning training contract (PyTorch first, Keras adapter)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
import mlpilot.dl as dl  # noqa: E402


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    n = 1000
    df = pl.DataFrame({"age": rng.integers(18, 80, n), "amount": rng.lognormal(3, 1, n), "plan": rng.choice(["a", "b", "c"], n)})
    y = (((df["age"] < 35) & (df["plan"] != "c")).to_numpy() ^ (rng.random(n) < 0.05)).astype(int)
    return df.with_columns(churn=pl.Series(np.where(y == 1, "yes", "no")))


@pytest.fixture(scope="module")
def seqs():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 16, 3)).astype("float32")
    return X, (X[:, :, 0].mean(1) > 0).astype(int)


@pytest.mark.parametrize("arch", ["mlp", "ft_transformer"])
def test_tabular_train_save_load_score(table, arch, tmp_path):
    res = dl.train(table, target="churn", architecture=arch, epochs=8, device="cpu", seed=1)
    assert res.metrics["accuracy"] > 0.8 and res.model.classes_ == ["no", "yes"]
    assert {"train_loss", "val_loss", "val_auc", "lr", "epoch_seconds", "samples_per_s", "rss_gb"} <= set(res.history[0])
    assert res.manifest["data_fingerprint"] and res.manifest["architecture"] == arch
    path = res.model.save(tmp_path / "m")
    from mlpilot.automl import load_model
    from mlpilot.deploy.scoring import score
    m2 = load_model(path)
    assert isinstance(m2, dl.DLModel) and m2.architecture == arch
    np.testing.assert_allclose(m2.predict_proba(table.head(50)), res.model.predict_proba(table.head(50)), rtol=1e-5, atol=1e-6)
    out = score(path, table.head(20).with_columns(extra=pl.lit(1)), keep=["age"])
    assert out.columns == ["age", "prediction", "proba_no", "proba_yes"] and set(out["prediction"]) <= {"no", "yes"}
    (path / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_model(path)


@pytest.mark.parametrize("arch", ["lstm", "gru", "rnn", "cnn1d", "transformer"])
def test_sequence_architectures_learn(seqs, arch):
    res = dl.train(seqs, architecture=arch, epochs=8, device="cpu", lr=3e-3)
    assert res.metrics["auc"] > 0.75, res
    assert res.model.predict(seqs[0][:5]).shape == (5,)


def test_images_regression_and_errors(seqs, tmp_path):
    rng = np.random.default_rng(2)
    imgs = rng.normal(size=(240, 12, 12, 1)).astype("float32")              # channels last: transposed for the CNN
    y = (imgs[:, :6, :, 0].mean((1, 2)) > 0).astype(int)
    r = dl.train((imgs, y), epochs=6, device="cpu")
    assert r.model.encoder.kind == "image" and r.model.encoder.channels_last and r.metrics["accuracy"] > 0.6
    X, _ = seqs
    yr = X[:, :, 1].sum(1) * 3 + 10
    reg = dl.train((X, yr), architecture="cnn1d", epochs=10, device="cpu", lr=3e-3)
    assert reg.model.encoder.task == "regression" and reg.metrics["r2"] > 0.3
    assert abs(float(np.mean(reg.model.predict(X))) - float(np.mean(yr))) < 3        # predictions back in target units
    with pytest.raises(ValueError, match="doesn't take"):
        dl.train(seqs, architecture="mlp", epochs=1)
    with pytest.raises(TypeError, match="Unknown training option"):
        dl.train(seqs, epochs=1, bogus=1)
    custom = dl.train(seqs, model=lambda shape, out: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(shape[0] * shape[1], out)), epochs=2)
    assert custom.model.predict(X[:3]).shape == (3,)
    with pytest.raises(ValueError, match="registered"):
        custom.model.save(tmp_path / "custom")


def test_checkpoint_resume_is_exact(seqs, tmp_path):
    full = dl.train(seqs, architecture="gru", epochs=6, device="cpu", patience=0, checkpoint_dir=tmp_path / "a")
    stop_at = {"n": 0}

    def stop_after_3(row):
        stop_at["n"] += 1
        if stop_at["n"] == 3:
            raise dl.StopTraining()
    part = dl.train(seqs, architecture="gru", epochs=6, device="cpu", patience=0, checkpoint_dir=tmp_path / "b", callbacks=[stop_after_3])
    assert len(part.history) == 3 and part.stopped_early
    resumed = dl.train(seqs, architecture="gru", epochs=6, device="cpu", patience=0, checkpoint_dir=tmp_path / "b", resume=True)
    assert [r["epoch"] for r in resumed.history] == list(range(6))
    assert resumed.history[-1]["val_loss"] == pytest.approx(full.history[-1]["val_loss"], rel=1e-5)
    assert (tmp_path / "b" / "best.pt").exists() and (tmp_path / "b" / "last.pt").exists()


def test_early_stopping_and_spec_round_trip(seqs):
    spec = dl.TrainSpec.build(architecture="lstm", epochs=50, patience=2, lr=1e-6, device="cpu", monitor="val_accuracy")
    res = dl.train(seqs, spec)
    assert res.stopped_early and len(res.history) < 50
    again = dl.TrainSpec.from_dict(spec.to_dict())
    assert again == spec and again.config.monitor == "val_accuracy"


def test_hpo_with_pruning(seqs):
    out = dl.tune(seqs, architecture="lstm", device="cpu", epochs=4, n_trials=4, seed=0,
                  space={"lr": ("float", 1e-4, 3e-2, "log"), "params.hidden": [16, 32], "batch_size": [32, 64]})
    assert out.trials.height == 4 and set(out.best_params) == {"lr", "params.hidden", "batch_size"}
    assert out.result is not None and out.result.model.params["hidden"] == out.best_params["params.hidden"]


def test_keras_backend_same_contract(table, seqs, tmp_path):
    import importlib.util
    if importlib.util.find_spec("tensorflow") is None:     # what mlpilot.dl does: Keras on PyTorch when there's no TensorFlow
        os.environ.setdefault("KERAS_BACKEND", "torch")
    pytest.importorskip("keras")
    res = dl.train(seqs, backend="keras", architecture="gru", epochs=4, lr=3e-3)
    assert res.model.backend == "keras" and "auc" in res.metrics and len(res.history) == 4
    p = res.model.save(tmp_path / "k")
    from mlpilot.automl import load_model
    m2 = load_model(p)
    np.testing.assert_allclose(m2.predict_proba(seqs[0][:10]), res.model.predict_proba(seqs[0][:10]), rtol=1e-4, atol=1e-5)
    t = dl.train(table, target="churn", backend="keras", epochs=3)
    assert t.model.predict(table.head(5)).shape == (5,)


def test_devices():
    devs = dl.list_devices()
    assert devs[-1]["kind"] == "cpu" and dl.select_device("cpu") == "cpu"
    assert dl.select_device("auto") in [d["device"] for d in devs]
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            dl.select_device("gpu")


@pytest.mark.skipif(not hasattr(torch, "distributed") or not torch.distributed.is_available(), reason="no torch.distributed")
def test_ddp_two_processes(tmp_path):
    """Two DDP processes (Gloo on CPU): one shared model, rank 0 writes the checkpoint."""
    script = tmp_path / "ddp.py"
    script.write_text(textwrap.dedent(f"""
        import os, json, numpy as np, mlpilot.dl as dl
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 10, 2)).astype("float32"); y = (X[:, :, 0].mean(1) > 0).astype(int)
        r = dl.train((X, y), architecture="gru", epochs=3, device="cpu", checkpoint_dir=r"{tmp_path / 'ck'}")
        if os.environ["RANK"] == "0":
            open(r"{tmp_path / 'out.json'}", "w").write(json.dumps({{"world": r.manifest["world_size"], "acc": r.metrics["accuracy"]}}))
    """))
    # the environment torchrun gives each worker (started directly: torchrun's launcher needs libuv on Windows)
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    base = {**os.environ, "USE_LIBUV": "0", "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port), "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}
    # output goes to files, not pipes: draining one rank's pipe while the other fills its own would deadlock both
    # (rank 0 waits for rank 1 in a collective while rank 1 blocks writing warnings)
    logs = [tmp_path / f"rank{r}.log" for r in (0, 1)]
    files = [open(log, "w") for log in logs]
    try:
        procs = [subprocess.Popen([sys.executable, str(script)], env={**base, "RANK": str(r), "LOCAL_RANK": str(r)},
                                  stdout=files[r], stderr=subprocess.STDOUT) for r in (0, 1)]
        for p in procs:
            p.wait(timeout=300)
    finally:
        for f in files:
            f.close()
    for p, log in zip(procs, logs):
        assert p.returncode == 0, log.read_text(errors="replace")[-2000:]
    import json
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["world"] == 2 and 0 <= out["acc"] <= 1 and (tmp_path / "ck" / "last.pt").exists()
