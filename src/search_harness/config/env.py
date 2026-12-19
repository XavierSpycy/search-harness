import os
from typing import Optional

# dotenv 惰性导入：本模块被 graph 包（trace/shadow/training）间接依赖，
# 而训练环境（slime conda env）通过 PYTHONPATH 使用 harness 源码、
# 不安装其依赖——顶层 `from dotenv import load_dotenv` 会在无 dotenv
# 的环境里炸掉整个 import 链。缺失时 .env 不加载，os.environ 照常工作。

_env_path: Optional[str] = None
_loaded = False


def set_env_path(path: str) -> None:
    global _env_path
    _env_path = path


def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    global _loaded
    if not _loaded:
        try:
            from dotenv import load_dotenv

            load_dotenv(_env_path)
        except Exception:
            # dotenv 缺失或 .env 损坏：环境变量直接走 os.environ
            pass
        _loaded = True
    return os.environ.get(key, default)
