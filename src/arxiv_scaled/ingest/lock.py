import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from arxiv_scaled.core.errors import StorageError

if sys.platform == "win32":
    import msvcrt

    def _lock(descriptor: int) -> None:
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    def _lock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """The operating system frees the lock when the process ends, also after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            _lock(stream.fileno())
        except OSError as error:
            raise StorageError(
                "Another ingestion run is active.", "Wait until it ends, then try again."
            ) from error
        # Closing the file releases the lock.
        yield
