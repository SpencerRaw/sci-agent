"""Wall-clock timing utilities."""

import contextlib
import time


@contextlib.contextmanager
def timer() -> float:
    """Context manager: yields elapsed wall-clock time in seconds.

    Usage:
        with timer() as elapsed:
            do_work()
        print(elapsed)  # seconds as float
    """
    start = time.perf_counter()
    elapsed = 0.0
    try:
        yield elapsed
    finally:
        elapsed = time.perf_counter() - start  # noqa: F823
