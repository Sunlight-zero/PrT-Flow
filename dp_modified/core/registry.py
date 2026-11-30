"""Small string-to-class registry used by config builders."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar


T = TypeVar("T")


class Registry(Generic[T]):
    """A minimal registry with explicit duplicate checks."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str, item: T) -> T:
        """Register an item under `key`."""

        if key in self._items:
            raise KeyError(f"{self.name} registry already contains key {key!r}.")
        self._items[key] = item
        return item

    def decorator(self, key: str) -> Callable[[T], T]:
        """Return a decorator that registers an item."""

        def _register(item: T) -> T:
            return self.register(key, item)

        return _register

    def get(self, key: str) -> T:
        """Return a registered item."""

        try:
            return self._items[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._items))
            raise KeyError(f"Unknown {self.name} key {key!r}. Available: {available}") from exc
