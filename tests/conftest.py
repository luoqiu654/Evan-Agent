"""tests/conftest.py — pytest 公共夹具：注入项目根目录到 sys.path 并注册本地工具。"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("AGENT_LLM_MODE", "mock")

import pytest  # noqa: E402

import tools_impl  # noqa: E402,F401  import 即注册本地工具


@pytest.fixture(autouse=True)
def _fresh_session_store():
    """每个测试独立的会话存储，避免跨测试污染。"""
    from core.memory import session_store

    session_store.clear()
    yield
    session_store.clear()
