import pytest

from glancehop.errors import GlanceHopError
from glancehop.model import MODELS, ensure_model, model_path


def test_existing_model_not_downloaded(tmp_path):
    path = model_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    assert ensure_model(tmp_path, download=lambda *a: pytest.fail("downloaded")) == path


def test_downloads_missing_model(tmp_path):
    calls = []

    def download(url, dest):
        calls.append(url)
        dest.write_bytes(b"model")

    path = ensure_model(tmp_path, download=download, out=lambda _: None)
    assert calls == [MODELS["face"][1]] and path.read_bytes() == b"model"
    assert ensure_model(tmp_path, "hand", download=download, out=lambda _: None).name == "hand_landmarker.task"


def test_download_failure_gives_curl_hint(tmp_path):
    def download(url, dest):
        raise OSError("ssl")

    with pytest.raises(GlanceHopError, match="curl"):
        ensure_model(tmp_path, download=download, out=lambda _: None)


def test_default_download_writes_file(tmp_path, monkeypatch):
    import io

    import glancehop.model as model

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen = {}

    def fake_urlopen(url, context):
        seen["url"], seen["context"] = url, context
        return Response(b"bytes")

    monkeypatch.setattr(model.urllib.request, "urlopen", fake_urlopen)
    path = ensure_model(tmp_path, "hand", out=lambda _: None)
    assert path.read_bytes() == b"bytes" and seen["url"] == MODELS["hand"][1] and seen["context"] is not None


def test_bundled_model_wins(tmp_path, monkeypatch):
    import sys

    bundle = tmp_path / "bundle"
    (bundle / "models").mkdir(parents=True)
    (bundle / "models" / MODELS["face"][0]).write_bytes(b"x")
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert ensure_model(tmp_path / "home", download=lambda *a: pytest.fail("downloaded")) == \
        bundle / "models" / MODELS["face"][0]
    path = ensure_model(tmp_path / "home", "hand", download=lambda url, dest: dest.write_bytes(b"h"), out=lambda _: None)
    assert path == model_path(tmp_path / "home", "hand")
