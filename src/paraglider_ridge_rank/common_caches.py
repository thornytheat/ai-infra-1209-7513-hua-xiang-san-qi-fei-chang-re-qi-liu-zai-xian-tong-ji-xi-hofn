"""Shared bounded cache primitives used across ranking subsystems.

Peak traffic previously accumulated unbounded dict caches inside the ranker,
reranker and journal services, driving peak memory up while providing no
benefit once the working set exceeded the hot-key range.  The LRU cache here
keeps a fixed upper bound on retained entries and records eviction counters
so memory growth stays flat under replay traffic.
"""

from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Any, Callable, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

DEFAULT_CACHE_CAPACITY = 512


class BoundedLruCache(Generic[K, V]):
    """Thread-safe bounded LRU cache with O(1) get/set and eviction stats."""

    def __init__(self, capacity: int = DEFAULT_CACHE_CAPACITY) -> None:
        if capacity <= 0:
            raise ValueError("cache capacity must be a positive integer")
        self.capacity = int(capacity)
        self._items: OrderedDict[K, V] = OrderedDict()
        self._lock = RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: K) -> V | None:
        with self._lock:
            if key not in self._items:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return self._items[key]

    def set(self, key: K, value: V) -> None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self._items[key] = value
                return
            self._items[key] = value
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)
                self.evictions += 1

    def pop(self, key: K) -> V | None:
        with self._lock:
            return self._items.pop(key, None)

    def clear(self) -> int:
        with self._lock:
            cleared = len(self._items)
            self._items.clear()
            return cleared

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "capacity": self.capacity,
                "size": len(self._items),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 6) if total else 0.0,
            }


def memoized_call(
    cache: BoundedLruCache[str, V],
    key: str,
    producer: Callable[[], V],
) -> tuple[V, bool]:
    """Return a cached value or invoke ``producer`` and store the result.

    Returns ``(value, cache_hit)`` so callers can preserve their existing
    ``cache_hit`` reporting without recomputing the key twice.
    """

    cached = cache.get(key)
    if cached is not None:
        return cached, True
    value = producer()
    cache.set(key, value)
    return value, False
