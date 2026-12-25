"""Run acton-ai as an agent in Harbor.

    harbor run -d terminal-bench@2.0 \
        --agent-import-path acton_ai_harbor:ActonAI \
        -m anthropic/claude-opus-5-6
"""

from acton_ai_harbor.agent import ActonAI

__all__ = ["ActonAI"]
