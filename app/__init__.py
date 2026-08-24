"""app — 上层演示层：多智能体调度器、CLI入口、Streamlit可视化。

重要约束：app 为上层演示层，公共主线正确性由 eval 脚本直接调用 core 完成，
**不依赖 app**；本层仅复用 core.create_agent_session / core.agent_run，不重新实现 AgentLoop。
"""
