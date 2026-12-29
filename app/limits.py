import time
from collections import OrderedDict
from typing import Generic, TypeVar

T = TypeVar("T")


class TTLCache(Generic[T]):
    """Small in-process LRU cache with per-entry expiry."""

    def __init__(self, max_entries: int, ttl_seconds: float) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, T]] = OrderedDict()

    def get(self, key: str) -> T | None:
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if expires_at <= time.monotonic():
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return value

    def set(self, key: str, value: T) -> None:
        if key in self._items:
            del self._items[key]
        self._items[key] = (time.monotonic() + self.ttl_seconds, value)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class RateLimiter:
    """In-process fixed-window limiter, keyed per client/user."""

    def __init__(self, limit: int, window_seconds: float = 60.0, max_keys: int = 100_000) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def hit(self, key: str) -> float | None:
        """Return None when allowed, otherwise seconds until the window resets."""
        now = time.monotonic()
        window_start = now - (now % self.window_seconds)
        entry = self._buckets.get(key)

        if entry is None or entry[0] != window_start:
            self._buckets[key] = (window_start, 1)
            self._buckets.move_to_end(key)
            self._prune()
            return None

        _, count = entry
        if count >= self.limit:
            return max(self.window_seconds - (now - window_start), 0.001)

        self._buckets[key] = (window_start, count + 1)
        self._buckets.move_to_end(key)
        return None

    def _prune(self) -> None:
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
