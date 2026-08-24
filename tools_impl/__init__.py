"""tools_impl — 主线本地工具实现。

import 本包即自动完成所有本地工具到 core.tool_registry 的注册；
core 内核不反向依赖本包（core 可脱离 tools_impl 单独使用）。
"""


def register_all():
    """显式导入全部工具模块，触发注册。"""
    from tools_impl import calculator, file_system, flaky_tool, mock_search  # noqa: F401


register_all()
