import pytest

from basalama.spec_window import SpecWindow, WindowError


@pytest.mark.parametrize("accepted", range(5))
def test_every_prefix_and_replay(accepted):
    window = SpecWindow(4, 8)
    rows = (b"a", b"b", b"c", b"d")
    window.begin(0, 0, len(rows))
    for index, row in enumerate(rows):
        window.append(0, index, row)
        assert window.position == 0
    result = window.commit(0, accepted)
    assert result.accepted == rows[:accepted]
    assert window.position == accepted
    assert not window.pending
    window.begin(1, accepted, 1)
    assert window.commit(0, accepted) is result
    assert window.pending
    assert window.position == accepted
    with pytest.raises(WindowError, match="conflicting"):
        window.commit(0, (accepted + 1) % 5)
    with pytest.raises(WindowError, match="conflicting"):
        window.abort(0)
    window.append(1, 0, b"x")
    window.commit(1, 1)
    with pytest.raises(WindowError, match="no such"):
        window.commit(0, accepted)


def test_cancellation_discards_partial_rows_and_fences_old_id():
    window = SpecWindow(2, 8)
    window.begin(0, 0, 2)
    window.append(0, 0, b"discard")
    result = window.abort(0)
    assert result.aborted and result.accepted == ()
    assert window.position == 0
    assert not window.pending
    window.begin(1, 0, 1)
    assert window.abort(0) is result
    with pytest.raises(WindowError, match="no such"):
        window.append(0, 0, b"old")
    with pytest.raises(WindowError, match="conflicting"):
        window.commit(0, 0)
    window.append(1, 0, b"next")
    assert window.commit(1, 1).accepted == (b"next",)


def test_bounds_order_and_incomplete_commit_do_not_mutate_state():
    window = SpecWindow(2, 4)
    for args in ((0, 0, 3), (1, 0, 2), (0, 1, 2), (0, 0, 0), (False, 0, 2)):
        with pytest.raises(WindowError):
            window.begin(*args)
    assert not window.pending
    window.begin(0, 0, 2)
    with pytest.raises(WindowError, match="already pending"):
        window.begin(0, 0, 2)
    for args in ((0, 1, b"a"), (0, 0, b"large"), (0, 0, b""), (0, 0, bytearray(b"a"))):
        with pytest.raises(WindowError):
            window.append(*args)
    window.append(0, 0, b"a")
    with pytest.raises(WindowError, match="incomplete"):
        window.commit(0, 0)
    with pytest.raises(WindowError, match="index"):
        window.append(0, 0, b"dup")
    window.append(0, 1, b"b")
    with pytest.raises(WindowError, match="invalid"):
        window.commit(0, 3)
    assert window.position == 0 and window.next_id == 0
    assert window.commit(0, 2).accepted == (b"a", b"b")
