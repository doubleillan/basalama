"""CPU-only reference contract for a future speculative verifier transaction.

This is not connected to any engine, worker, or protocol. A real adapter must
apply accepted rows atomically to its own caches before acknowledging COMMIT.
"""
from dataclasses import dataclass


class WindowError(ValueError):
    """A request violates the transaction contract."""


@dataclass(frozen=True)
class Resolution:
    window_id: int
    start: int
    accepted: tuple[bytes, ...]
    aborted: bool = False


class SpecWindow:
    """One pending window and one replay record per single-owner stream.

    IDs start at zero and advance once per terminal operation. Positions
    advance only by the accepted prefix. Rows are opaque immutable bytes;
    keeping them provisional here never mutates observable committed state.
    """

    def __init__(self, max_rows: int, max_row_bytes: int):
        self._max_rows = self._integer(max_rows, 1, "max_rows")
        self._max_row_bytes = self._integer(max_row_bytes, 1, "max_row_bytes")
        self._position = 0
        self._next_id = 0
        self._expected = 0
        self._rows: list[bytes] = []
        self._last: Resolution | None = None

    @staticmethod
    def _integer(value: int, minimum: int, label: str) -> int:
        if type(value) is not int or value < minimum:
            raise WindowError(f"{label} must be an integer >= {minimum}")
        return value

    @property
    def position(self) -> int:
        return self._position

    @property
    def next_id(self) -> int:
        return self._next_id

    @property
    def pending(self) -> bool:
        return self._expected != 0

    def begin(self, window_id: int, start: int, expected: int) -> None:
        self._integer(window_id, 0, "window_id")
        self._integer(start, 0, "start")
        self._integer(expected, 1, "expected")
        if expected > self._max_rows:
            raise WindowError("too many provisional rows")
        if window_id != self._next_id or start != self._position:
            raise WindowError("unexpected window ID or start position")
        if self.pending:
            raise WindowError("a window is already pending")
        self._expected = expected

    def append(self, window_id: int, index: int, row: bytes) -> None:
        self._require_pending(window_id)
        self._integer(index, 0, "index")
        if type(row) is not bytes or not 0 < len(row) <= self._max_row_bytes:
            raise WindowError("invalid provisional row size or type")
        if index != len(self._rows) or index >= self._expected:
            raise WindowError("unexpected provisional row index")
        self._rows.append(row)

    def commit(self, window_id: int, accepted: int) -> Resolution:
        """Resolve the latest window; identical retry returns the same result."""
        self._integer(window_id, 0, "window_id")
        self._integer(accepted, 0, "accepted")
        previous = self._replay(window_id)
        if previous is not None:
            if previous.aborted or accepted != len(previous.accepted):
                raise WindowError("conflicting terminal replay")
            return previous
        self._require_pending(window_id)
        if len(self._rows) != self._expected or accepted > self._expected:
            raise WindowError("incomplete window or invalid accepted prefix")
        return self._resolve(window_id, accepted, aborted=False)

    def abort(self, window_id: int) -> Resolution:
        """Discard all rows (e.g. timeout or cancellation) without advancing."""
        self._integer(window_id, 0, "window_id")
        previous = self._replay(window_id)
        if previous is not None:
            if not previous.aborted:
                raise WindowError("conflicting terminal replay")
            return previous
        self._require_pending(window_id)
        return self._resolve(window_id, 0, aborted=True)

    def _replay(self, window_id: int) -> Resolution | None:
        return self._last if self._last and self._last.window_id == window_id else None

    def _require_pending(self, window_id: int) -> None:
        self._integer(window_id, 0, "window_id")
        if not self.pending or window_id != self._next_id:
            raise WindowError("no such pending window")

    def _resolve(self, window_id: int, accepted: int, *, aborted: bool) -> Resolution:
        result = Resolution(window_id, self._position, tuple(self._rows[:accepted]), aborted)
        self._position += accepted
        self._next_id += 1
        self._rows.clear()
        self._expected = 0
        self._last = result
        return result
