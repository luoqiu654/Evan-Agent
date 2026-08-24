"""core/llm/config.py — 各厂商密钥的统一 dotenv 加载配置。

- 零第三方依赖：内置极简 .env 解析器（不依赖 python-dotenv）；
- 项目根目录的 .env 在首次访问时自动加载（不覆盖已存在的环境变量）；
- 提供 get_env() 多候选变量名读取，供各厂商客户端解析密钥。
"""

import os
from pathlib import Path
from typing import Optional, Tuple

# 项目根目录（core/llm/config.py → 上溯两级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ENV_LOADED = False


def _parse_env_file(path: Path):
    """解析 .env 文件：KEY=VALUE 行，支持 # 注释与成对引号剥离。"""
    entries = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return entries
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            entries[key] = value
    return entries


def load_env(force: bool = False) -> None:
    """加载项目根目录 .env 到 os.environ（setdefault：不覆盖已有环境变量）。"""
    global _ENV_LOADED
    if _ENV_LOADED and not force:
        return
    entries = _parse_env_file(PROJECT_ROOT / ".env")
    for key, value in entries.items():
        os.environ.setdefault(key, value)
    _ENV_LOADED = True


def get_env(*names: str, default: Optional[str] = None) -> Optional[str]:
    """按候选顺序返回第一个非空环境变量（自动先加载 .env）。"""
    load_env()
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def require_env(*names: str) -> Tuple[str, str]:
    """返回 (变量名, 值)；全部候选缺失时抛 ValueError（由调用方转译为 LLMConfigError）。"""
    load_env()
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return name, value.strip()
    raise ValueError(f"未配置环境变量（任选其一）: {', '.join(names)}")
