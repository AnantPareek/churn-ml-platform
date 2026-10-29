import re

from src import registry


def test_model_version_is_short_sha256_of_bytes(tmp_path) -> None:
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"world")
    v1 = registry.model_version([a, b])
    assert re.fullmatch(r"[0-9a-f]{8}", v1)
    assert registry.model_version([a, b]) == v1
    b.write_bytes(b"world!")
    assert registry.model_version([a, b]) != v1
