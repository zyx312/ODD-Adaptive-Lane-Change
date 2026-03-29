"""Simple memory system for trading agents to store and retrieve past experiences."""

import json
import os
from pathlib import Path


class AgentMemory:
    """Lightweight memory store for agent reflections and past trading decisions.

    Stores recommendations as JSON files and retrieves relevant past experiences
    using simple keyword matching. For production use, replace with a vector
    database (e.g., ChromaDB, Pinecone).
    """

    def __init__(self, persona: str, memory_dir: str = "./memory"):
        self.persona = persona
        self.memory_dir = Path(memory_dir) / persona
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def add_memory(self, situation: str, recommendation: str, outcome: str = ""):
        """Store a trading memory."""
        memory = {
            "situation": situation,
            "recommendation": recommendation,
            "outcome": outcome,
        }
        filename = f"memory_{len(list(self.memory_dir.glob('*.json')))}.json"
        with open(self.memory_dir / filename, "w") as f:
            json.dump(memory, f, indent=2)

    def get_memories(self, situation: str, n_matches: int = 2) -> list[dict]:
        """Retrieve the most relevant past memories for a given situation.

        Uses simple keyword overlap scoring. For production, use embeddings.
        """
        memories = []
        for filepath in self.memory_dir.glob("*.json"):
            with open(filepath) as f:
                memories.append(json.load(f))

        if not memories:
            return []

        # Simple relevance scoring based on keyword overlap
        situation_words = set(situation.lower().split())
        scored = []
        for mem in memories:
            mem_words = set(mem["situation"].lower().split())
            overlap = len(situation_words & mem_words)
            scored.append((overlap, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored[:n_matches]]

    def clear(self):
        """Clear all memories for this persona."""
        for filepath in self.memory_dir.glob("*.json"):
            filepath.unlink()
