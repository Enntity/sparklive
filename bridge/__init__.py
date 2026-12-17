# SPDX-License-Identifier: Apache-2.0
"""Real-time interactive Voice-Call Bridge, Embodiment layer, and Bot Adapters for SparkLive."""

from .embodiment import (
    VOICE_REGISTERS,
    REGISTER_PROFILES,
    EmbodimentDirector,
    HumanProsodyTracker,
    StreamingSentenceSplitter,
    SpeechSegmentPlan,
)
from .adapters import (
    BotEvent,
    BotAdapter,
    OpenAISSEAdapter,
    AnthropicSSEAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    AgentWSAdapter,
    EchoAdapter,
    create_adapter_from_config,
)
from .turn_engine import (
    TurnEvent,
    HybridFastVAD,
    AtdTurnDetector,
)
from .tool_runner import (
    ToolSpec,
    BackgroundTask,
    BackgroundToolManager,
)

__all__ = [
    "VOICE_REGISTERS",
    "REGISTER_PROFILES",
    "EmbodimentDirector",
    "HumanProsodyTracker",
    "StreamingSentenceSplitter",
    "SpeechSegmentPlan",
    "BotEvent",
    "BotAdapter",
    "OpenAISSEAdapter",
    "AnthropicSSEAdapter",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "AgentWSAdapter",
    "EchoAdapter",
    "create_adapter_from_config",
    "TurnEvent",
    "HybridFastVAD",
    "AtdTurnDetector",
    "ToolSpec",
    "BackgroundTask",
    "BackgroundToolManager",
]
