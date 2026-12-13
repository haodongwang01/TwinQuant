"""Environment provenance must reject changed or incomplete official wheels."""
import base64
import hashlib
from importlib.metadata import PackagePath
from pathlib import Path
import runpy
from types import SimpleNamespace


VERIFY = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           'environments/sglang/verify_official.py'))['verify_record']


def test_official_wheel_integrity_rejects_changed_missing_and_unhashed_files(tmp_path):
    data = b'official attention implementation'
    path = tmp_path / 'attention.so'
    path.write_bytes(data)
    item = PackagePath('attention.so')
    item.hash = SimpleNamespace(mode='sha256', value=base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).decode().rstrip('='))
    dist = SimpleNamespace(files=[item], locate_file=lambda name:tmp_path / name)
    assert VERIFY(dist)['passed']
    path.write_bytes(b'patched implementation')
    assert VERIFY(dist)['failures'] == ['attention.so: modified']
    path.unlink()
    assert not VERIFY(dist)['passed']
    item.hash = None
    assert not VERIFY(dist)['passed']
    dist.files = None
    assert not VERIFY(dist)['passed']
