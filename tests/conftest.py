import re
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from store import open_stores  # noqa: E402


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """임시 폴더를 쓰는 설정. 데이터·크로마·캐시가 실제 data/ 와 섞이지 않는다."""
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    for key in ("data_dir", "items_file", "chroma_dir", "collect_cache", "source_log"):
        text = re.sub(rf'^{key} = ".*"$', f'{key} = "{(tmp_path / key).as_posix()}"', text, flags=re.M)
    text = text.replace("request_interval_sec = 0.6", "request_interval_sec = 0.0")
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("REGLENS_CONFIG", str(path))
    monkeypatch.setenv("REGLENS_CHROMA_DIR", (tmp_path / "chroma_dir").as_posix())  # 테스트는 지정한 임시 폴더를 그대로 쓴다
    config.get_settings.cache_clear()
    yield config.get_settings()
    config.get_settings.cache_clear()


@pytest.fixture
def stores(settings):
    return open_stores(DeterministicFakeEmbedding(size=32), settings)
