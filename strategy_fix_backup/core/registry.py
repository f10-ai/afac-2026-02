"""插件注册表：各阶段策略与 trick 的统一注册/查找。"""

from __future__ import annotations

from typing import Any, Callable, Dict, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class Registry:
    """简单名称 -> 可调用对象的注册表。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Callable[..., Any]] = {}

    def register(self, key: str) -> Callable[[F], F]:
        """装饰器：将函数注册为 key 对应的实现。"""

        def decorator(fn: F) -> F:
            if key in self._items:
                raise KeyError(f"{self.name} 已存在注册项: {key}")
            self._items[key] = fn
            fn.__registry_key__ = key  # type: ignore[attr-defined]
            return fn

        return decorator

    def get(self, key: str) -> Callable[..., Any]:
        if key not in self._items:
            available = ", ".join(sorted(self._items)) or "(empty)"
            raise KeyError(f"{self.name} 未找到 '{key}'，可用: {available}")
        return self._items[key]

    def keys(self) -> list[str]:
        return sorted(self._items.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._items


# 各阶段全局注册表
PREPROCESS = Registry("preprocess")
STRUCTURE = Registry("structure")
SPLIT = Registry("split")
MERGE = Registry("merge")
FORMAT = Registry("format")
TRICK = Registry("trick")
