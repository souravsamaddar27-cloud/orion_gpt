"""
Orion memory subsystem.

Four memory tiers + salience scoring + a unified orchestrator. See
:mod:`core.contracts` for the :class:`MemoryItem` shape.
"""

from core.memory.base import MemoryStore
from core.memory.episodic import EpisodicMemoryStore
from core.memory.orchestrator import MemoryOrchestrator
from core.memory.procedural import ProceduralMemoryStore
from core.memory.salience import score as salience_score
from core.memory.semantic import SemanticMemoryStore
from core.memory.session import SessionMemoryStore

__all__ = [
    "MemoryStore",
    "SessionMemoryStore",
    "EpisodicMemoryStore",
    "SemanticMemoryStore",
    "ProceduralMemoryStore",
    "MemoryOrchestrator",
    "salience_score",
]
