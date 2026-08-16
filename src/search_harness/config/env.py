import os
from typing import Optional

from dotenv import load_dotenv

_env_path: Optional[str] = None
_loaded = False


def set_env_path(path: str) -> None:
    global _env_path
    _env_path = path


def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    global _loaded
    if not _loaded:
        try:
            load_dotenv(_env_path)
        except Exception:
            pass
        _loaded = True
    return os.environ.get(key, default)
