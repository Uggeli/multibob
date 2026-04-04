"""Per-user triple store manager with disk persistence.

Each user gets their own TripleStore saved under:
    {base_dir}/{user_id}/

Stores are loaded lazily on first access and saved after mutations.

Usage:
    manager = UserStoreManager(dim=768, base_dir="data/stores")
    store = manager.get("user_123")     # loads from disk or creates empty
    store.add(text, amr, embedding)     # mutate as usual
    manager.save("user_123")            # persist to disk
    manager.save_all()                  # persist all dirty stores
"""

from __future__ import annotations

import threading
from pathlib import Path

from core.triple_store import TripleStore


class UserStoreManager:
    """Manages per-user TripleStores with lazy loading and persistence."""

    def __init__(self, dim: int, base_dir: str | Path = "data/stores"):
        self.dim = dim
        self.base_dir = Path(base_dir)
        self._stores: dict[str, TripleStore] = {}
        self._dirty: set[str] = set()
        self._lock = threading.Lock()

    def _user_dir(self, user_id: str) -> Path:
        # Sanitize user_id to prevent path traversal
        safe_id = user_id.replace("/", "_").replace("..", "_").replace("\\", "_")
        return self.base_dir / safe_id

    def get(self, user_id: str) -> TripleStore:
        """Get or create a user's triple store. Loads from disk if saved."""
        with self._lock:
            if user_id in self._stores:
                return self._stores[user_id]

            user_dir = self._user_dir(user_id)
            if (user_dir / "meta.json").exists():
                store = TripleStore.load(user_dir)
            else:
                store = TripleStore(dim=self.dim)

            self._stores[user_id] = store
            return store

    def mark_dirty(self, user_id: str) -> None:
        """Mark a user's store as needing a save."""
        self._dirty.add(user_id)

    def save(self, user_id: str) -> None:
        """Persist a user's store to disk."""
        with self._lock:
            store = self._stores.get(user_id)
            if store is None:
                return
            store.save(self._user_dir(user_id))
            self._dirty.discard(user_id)

    def save_all(self) -> None:
        """Persist all dirty stores."""
        with self._lock:
            for user_id in list(self._dirty):
                store = self._stores.get(user_id)
                if store:
                    store.save(self._user_dir(user_id))
            self._dirty.clear()

    def evict(self, user_id: str) -> None:
        """Save and remove a user's store from memory."""
        self.save(user_id)
        with self._lock:
            self._stores.pop(user_id, None)

    def list_users(self) -> list[str]:
        """List all user IDs with saved stores on disk."""
        if not self.base_dir.exists():
            return []
        return [
            d.name for d in self.base_dir.iterdir()
            if d.is_dir() and (d / "meta.json").exists()
        ]

    @property
    def loaded_users(self) -> list[str]:
        """List user IDs currently loaded in memory."""
        return list(self._stores.keys())
