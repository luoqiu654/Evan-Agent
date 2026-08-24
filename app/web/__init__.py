"""app/web — Streamlit Web 前端：单 Agent 连续对话 + Session 管理 + Trace 面板。

【声明】Web 为上层演示层：复用 app/session_manager.py 的会话管理与
app/visualize/trace_render.py 的 Trace 解析，不修改 core 任何源码。
启动方式（在项目根目录 Evan Agent/ 下）：
    streamlit run app/web/app.py
"""
