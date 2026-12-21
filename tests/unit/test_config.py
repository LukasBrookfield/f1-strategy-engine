"""Finding the config from anywhere in the repo, and resolving its paths."""

from pathlib import Path

import pytest

from f1_strategy_engine.config import CONFIG_ENV_VAR, find_config_path, get_config
from f1_strategy_engine.constants import CONFIG_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fresh_config(monkeypatch):
    """get_config is cached: clear it around each test, and ignore any override."""
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    get_config.cache_clear()
    yield
    get_config.cache_clear()


def test_found_from_a_subdirectory(monkeypatch):
    monkeypatch.chdir(REPO_ROOT / "tests" / "unit")
    assert find_config_path() == REPO_ROOT / CONFIG_PATH


def test_env_var_wins(monkeypatch, tmp_path):
    custom = tmp_path / "other.yaml"
    monkeypatch.setenv(CONFIG_ENV_VAR, str(custom))
    assert find_config_path() == custom


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match=CONFIG_ENV_VAR):
        find_config_path(start=tmp_path)


def test_relative_paths_resolve_against_the_repo_root(monkeypatch):
    monkeypatch.chdir(REPO_ROOT / "notebooks")
    assert get_config().raw_dir == REPO_ROOT / "data" / "raw"
