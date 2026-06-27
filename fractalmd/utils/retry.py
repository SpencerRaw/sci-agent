"""Exponential backoff retry decorator."""

import functools
import time
from typing import Callable, TypeVar


T = TypeVar("T")


def retry(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
) -> Callable:
    """Decorator: retry a function with exponential backoff on failure.

    Args:
        max_attempts: Maximum number of attempts before giving up.
        base_delay: Initial delay between retries in seconds.
        backoff: Multiplier for each successive delay.
        exceptions: Tuple of exception types to catch and retry.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            delay = base_delay
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt == max_attempts:
                        raise
                    time.sleep(delay)
                    delay *= backoff
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator
