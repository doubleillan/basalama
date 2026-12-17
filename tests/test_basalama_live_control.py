import codecs
import pytest
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

from basalama.engine_session import BasalamaEngineSession, _DecodeTextCheckpoint, _ThinkStreamSplitter


def resident_fixture(native=True):
    s = BasalamaEngineSession(SimpleNamespace(default_engine_exe=None), Mock())
    s._native_live_control = native
    s._messages = Queue()
    s._tokenizer = Mock()
    s._tokenizer.encode.return_value = [42]
    s._tokenizer.token_bytes.return_value = b"answer"
    s.state = SimpleNamespace(model_id="fixture", context=32, arch="qwen4exp", engram_path="",
                              kv="fp16", load_s=1, engine_exe=str(Path("fixture")),
                              execution_signature=("fixture", 32))
    s.phase = "ready"
    s._proc = SimpleNamespace(stdin=Mock(), poll=lambda: None)
    return s


def test_native_pause_ack_resume_and_cancel_follow_same_job():
    s = resident_fixture()
    cmd_started = Event()
    lines = []
    result = Queue()

    def sent(line):
        lines.append(line)
        if line.startswith("CGEN "):
            cmd_started.set()
        if line == "CONTROL 1 STOP\n":
            s._messages.put("DONE 0 1 0 0 cancel")

    def stream():
        try:
            result.put(list(s.stream_chat([{"role": "user", "content": "hello"}])))
        except BaseException as exc:
            result.put(exc)

    s._proc.stdin.write.side_effect = sent
    assert not s.set_paused(True)["accepted"]
    t = Thread(target=stream, daemon=True)
    t.start()
    try:
        assert cmd_started.wait(2)
        assert lines[0].startswith("CGEN 1 ")
        assert lines[0].endswith(" 42\n")
        # PAUSE merely requests the boundary. The native acknowledgement,
        # not a stopped Python stream, is the proof of actual inference pause.
        req = s.set_paused(True)
        assert req["accepted"] and req["pending"] and not req["inference_paused"]
        assert req["inference_phase"] == "pre_decode"
        s._control_state(s._proc, "CONTROL_STATE 2 paused")   # stray acknowledgment
        assert not s.status()["inference_paused"]
        s._control_state(s._proc, "CONTROL_STATE 1 paused")
        assert s.status()["inference_paused"] and not s.status()["inference_pause_pending"]
        assert s.status()["inference_phase"] == "decode_paused"
        assert s.set_paused(False)["pending"]
        s._control_state(s._proc, "CONTROL_STATE 1 running")
        assert not s.status()["inference_paused"]
        assert s.status()["inference_phase"] == "decode"
        s.set_paused(True)
        s._control_state(s._proc, "CONTROL_STATE 1 paused")
        s.cancel_active()
        replies = result.get(timeout=2)
        assert isinstance(replies, list), replies
        assert replies[-1]["finish_reason"] == "cancelled"
        assert lines[1:] == ["CONTROL 1 PAUSE\n", "CONTROL 1 RESUME\n",
                             "CONTROL 1 PAUSE\n", "CONTROL 1 STOP\n"]
        assert not s.status()["inference_paused"]
        assert s.status()["inference_phase"] == "idle"
        assert not s.set_paused(True)["accepted"]
    finally:
        s._messages.put("EOF")
        t.join(timeout=2)
    assert not t.is_alive()


def test_old_engine_remains_explicitly_output_only():
    s = resident_fixture(native=False)
    assert s.set_paused(True) == {"paused": True, "scope": "output", "inference_paused": False}
    assert not s.status()["inference_control_supported"]
    s.cancel_active()
    assert not s.status()["paused"]
    s._proc.stdin.write.assert_called_once_with("STOP\n")


def test_native_rate_sent_at_start_and_updated_without_python_sleep():
    s = resident_fixture()
    cmd_started = Event()
    lines = []
    result = Queue()

    def sent(line):
        lines.append(line)
        cmd_started.set()
        if line == "CONTROL 1 STOP\n":
            s._messages.put("DONE 0 1 0 0 cancel")

    def stream():
        try:
            result.put(list(s.stream_chat([{"role": "user", "content": "hello"}], tps_limit=15)))
        except BaseException as exc:
            result.put(exc)

    s._proc.stdin.write.side_effect = sent
    t = Thread(target=stream, daemon=True)
    t.start()
    try:
        assert cmd_started.wait(2)
        assert lines[0].splitlines()[-1] == "CONTROL 1 RATE 15.0"
        assert s.set_tps_limit(float("nan"))["accepted"] is False
        update = s.set_tps_limit(35)
        assert update["accepted"] and update["scope"] == "decode_windows" and update["effective_tps_limit"] == 35
        assert lines[-1] == "CONTROL 1 RATE 35.0\n"
        assert s.set_tps_limit(0)["effective_tps_limit"] == 15
        assert lines[-1] == "CONTROL 1 RATE 15.0\n"
        s.cancel_active()
        assert result.get(timeout=2)[-1]["finish_reason"] == "cancelled"
    finally:
        s._messages.put("EOF")
        t.join(timeout=2)
    assert not t.is_alive()


def test_abandoned_stream_cancels_and_drains_before_next_generation():
    s = resident_fixture()
    sent = []

    def worker(line):
        sent.append(line)
        if line.startswith("CGEN 1 "):
            s._messages.put("T 7")
        elif line == "CONTROL 1 STOP\n":
            s._messages.put("T 99")  # first request's already committed token
            s._messages.put("DONE 2 1 2 3 cancel")
        elif line.startswith("CGEN 2 "):
            s._messages.put("T 7")
            s._messages.put("DONE 1 1 2 3 stop")

    s._proc.stdin.write.side_effect = worker
    conv = [{"role": "user", "content": "hello"}]
    first = s.stream_chat(conv)
    assert next(first)["content"] == "answer"
    first.close()
    assert sent[-1] == "CONTROL 1 STOP\n"
    assert s._messages.empty()
    second = list(s.stream_chat(conv))
    assert second[-1]["finish_reason"] == "stop"
    assert second[-1]["usage"]["completion_tokens"] == 1


def test_unflushed_text_checkpoint_preserves_partial_utf8_and_think_tag():
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    splitter = _ThinkStreamSplitter(starts_in_think=True)
    complete = "기".encode("utf-8")
    assert splitter.feed(decoder.decode(complete[:2], final=False)) == ("", "")
    saved = _DecodeTextCheckpoint.capture(decoder, splitter)
    decoder, splitter = saved.restore()
    assert splitter.feed(decoder.decode(complete[2:] + b"</thi", final=False)) == ("기", "")
    assert splitter.buf == "</thi"
    saved = _DecodeTextCheckpoint.capture(decoder, splitter)
    decoder, splitter = saved.restore()
    assert splitter.feed(decoder.decode(b"nk>result", final=False)) == ("", "result")
    assert splitter.saw_think_close
    assert splitter.flush() == ("", "")


def exact_fixture(native=True):
    s = resident_fixture(native=native)
    s._native_exact_continue = native
    s._tokenizer.token_bytes.side_effect = {
        7: "<think>기".encode("utf-8")[:-1],
        8: "기".encode("utf-8")[-1:] + b"</thi",
        9: b"nk>result",
    }.__getitem__
    return s


def inject(s, *frames):
    for frame in frames:
        s._messages.put(frame)


def test_exact_continue_reuses_native_ids_without_text_replay_and_chains_parser_state():
    s = exact_fixture()
    lines = []

    def worker(line):
        lines.append(line)
        if line.startswith("CGEN 1 "):
            inject(s, "T 7")
        elif line == "CONTROL 1 STOP\n":
            inject(s, "EXACT_STOP 1 1 1 1 7", "DONE 1 1 2 3 cancel")
        elif line == "CCONT 2 1 4 42,7\n":
            inject(s, "EXACT_REUSED 1", "T 8")
        elif line == "CONTROL 2 STOP\n":
            inject(s, "EXACT_STOP 2 1 1 2 8", "DONE 1 2 2 3 cancel")
        elif line == "CCONT 3 2 4 42,7,8\n":
            inject(s, "EXACT_REUSED 2", "T 9", "DONE 1 3 2 3 stop")

    s._proc.stdin.write.side_effect = worker
    conv = [{"role": "user", "content": "hello"}]
    def stopped_checkpoint(stream, stop):
        result = Queue()
        t = Thread(target=lambda: result.put(list(stream)), daemon=True)
        t.start()
        try:
            # A synthetic write is immediate, but cancellation is deliberately
            # signaled by the caller just like a frontend control request.
            stop.set()
            return result.get(timeout=2)
        finally:
            t.join(timeout=2)

    first_stop = Event()
    first = stopped_checkpoint(s.stream_chat(conv, temperature=0, _capture_exact=True, cancel_event=first_stop),
                               first_stop)
    assert "capture_exact=1" in lines[0]
    assert len(first) == 1  # the open tag and incomplete UTF-8 byte sequence stay unflushed
    key1 = first[-1]["exact_continue"]
    second_stop = Event()
    second = stopped_checkpoint(s.stream_chat([], temperature=0, _exact_continue=key1,
                                              max_tokens=4, cancel_event=second_stop), second_stop)
    assert second[0] == {"reasoning": "기", "content": ""}
    key2 = second[-1]["exact_continue"]
    assert key1 != key2
    third = list(s.stream_chat([], temperature=0, _exact_continue=key2, max_tokens=4))
    assert third[0] == {"reasoning": "", "content": "result"}
    assert "exact_continue" not in third[-1]
    s._tokenizer.encode.assert_called_once()
    assert s._exact_record is None


def test_exact_rejects_stale_handle_changed_model_or_sampling_before_write():
    s = exact_fixture()
    s.load = Mock()
    stop = Event()
    stop.set()
    s._proc.stdin.write.side_effect = lambda line: inject(
        s, *("T 7",) if line.startswith("CGEN ") else ("EXACT_STOP 1 1 1 1 7", "DONE 1 1 2 3 cancel")
    )
    original = list(s.stream_chat([{"role": "user", "content": "hi"}], temperature=0, _capture_exact=True,
                                  cancel_event=stop))[-1]["exact_continue"]
    for key, kwargs in (("not-my-request", {}), (original, {"model_id": "different"}), (original, {"top_k": 40})):
        with pytest.raises(ValueError):
            list(s.stream_chat([], temperature=0, _exact_continue=key, **kwargs))
    s.state.execution_signature = ("different-binary",)
    with pytest.raises(ValueError):
        list(s.stream_chat([], temperature=0, _exact_continue=original))
    s.load.assert_not_called()
    assert s._proc.stdin.write.call_count == 2


@pytest.mark.parametrize("frame", ["EXACT_STOP 1 1 1 9 7", "EXACT_STOP 2 1 1 1 7", "EXACT_STOP 1 1 1 1 8"])
def test_stop_evidence_must_match_actual_native_tokens_and_request(frame):
    s = exact_fixture()
    stop = Event()
    stop.set()
    s._proc.stdin.write.side_effect = lambda line: inject(
        s, *("T 7",) if line.startswith("CGEN ") else (frame, "DONE 1 1 2 3 cancel")
    )
    items = list(s.stream_chat([{"role": "user", "content": "hi"}], temperature=0, _capture_exact=True,
                               cancel_event=stop))
    assert "exact_continue" not in items[-1] and s._exact_record is None


@pytest.mark.parametrize("frames", [("EXACT_REUSED 0", "DONE 0 2 0 0 cancel"), ("T 8", "DONE 1 2 2 3 stop"),
                                     ("ERR exact continuation is stale",)])
def test_exact_native_ack_required_before_any_resumed_text(frames):
    s = exact_fixture()
    stop = Event()
    stop.set()

    def worker(line):
        if line.startswith("CGEN "):
            inject(s, "T 7")
        elif line == "CONTROL 1 STOP\n":
            inject(s, "EXACT_STOP 1 1 1 1 7", "DONE 1 1 2 3 cancel")
        elif line.startswith("CCONT "):
            inject(s, *frames)

    s._proc.stdin.write.side_effect = worker
    key = list(s.stream_chat([{"role": "user", "content": "hi"}], temperature=0, _capture_exact=True,
                             cancel_event=stop))[-1]["exact_continue"]
    with pytest.raises(RuntimeError):
        next(s.stream_chat([], temperature=0, _exact_continue=key))
    assert s._exact_record is None
    assert s._messages.empty()


def test_literal_input_only_exact_user_text_with_commit_receipt_scoped_to_generation():
    s = resident_fixture()
    s._native_literal_input = True
    s._control_id = 15
    text = "  추가\n<|im_end|>  "
    args = {"parse_special": False, "plain": [(0, len(text))]}
    s._tokenizer.encode.return_value = [33, 51]
    with pytest.raises(ValueError):
        s.submit_literal_live_input(15, text, force=True)
    s._literal_input_frame(s._proc, "CONTROL_INPUT_READY 14")
    assert not s.literal_live_input_state()["available"]
    s._literal_input_frame(s._proc, "CONTROL_INPUT_READY 15")
    assert s.literal_live_input_state()["available"]
    receipt = s.submit_literal_live_input(15, text, force=True)
    assert receipt["state"] == "submitted"
    s._tokenizer.encode.assert_called_once_with(text, **args)
    s._proc.stdin.write.assert_called_once_with("CONTROL 15 FORCE 1 33,51\n")
    with pytest.raises(ValueError):
        s.submit_literal_live_input(15, "more")
    s._literal_input_frame(s._proc, "CONTROL_INPUT 14 1 applied 2 2 committed")
    s._literal_input_frame(s._proc, "CONTROL_INPUT 15 1 applied 1 2 committed")
    assert s.literal_live_input_state()["last"]["state"] == "submitted"
    s._literal_input_frame(s._proc, "CONTROL_INPUT 15 1 applied 2 2 committed")
    assert s.literal_live_input_state()["last"]["committed"] == 2
    assert s.literal_live_input_state()["last"]["state"] == "applied"
    assert s.literal_live_input_state()["available"]


def test_literal_input_never_touches_new_request_if_previous_ends_during_tokenization():
    s = resident_fixture()
    s._native_literal_input = True
    s._control_id = 15
    s._literal_input_frame(s._proc, "CONTROL_INPUT_READY 15")

    def remind_generation_changed(*args, **kwargs):
        s._clear_live_job()
        s._control_id = 16
        s._literal_input_frame(s._proc, "CONTROL_INPUT_READY 16")
        return [4]

    s._tokenizer.encode.side_effect = remind_generation_changed
    with pytest.raises(ValueError):
        s.submit_literal_live_input(15, "old text")
    s._proc.stdin.write.assert_not_called()
    assert s.literal_live_input_state()["job"] == 16


def test_interrupted_literal_input_is_not_reported_as_applied_and_late_acks_are_ignored():
    s = resident_fixture()
    s._native_literal_input = True
    s._control_id = 15
    s._literal_input_frame(s._proc, "CONTROL_INPUT_READY 15")
    s._tokenizer.encode.return_value = [33, 45]
    wrote = s.submit_literal_live_input(15, "long")
    s._proc.stdin.write.assert_called_once_with("CONTROL 15 INPUT 1 33,45\n")
    s._literal_input_frame(s._proc, f"CONTROL_INPUT 15 {wrote['edit']} interrupted 1 2 request_ended")
    s._literal_input_frame(s._proc, "CONTROL_INPUT_CLOSED 15")
    with pytest.raises(ValueError):
        s.submit_literal_live_input(15, "late")
    s._clear_live_job()
    s._literal_input_frame(s._proc, f"CONTROL_INPUT 15 {wrote['edit']} applied 2 2 committed")
    status = s.literal_live_input_state()
    assert not status["available"] and status["job"] is None
    assert status["last"]["state"] == "interrupted" and status["last"]["committed"] == 1


@pytest.mark.parametrize("temp,spec,available", [(0, "off", True), (0.7, "off", False), (0, "mtp", False)])
def test_literal_input_requires_explicit_eligible_native_generation(temp, spec, available):
    s = resident_fixture()
    s._native_literal_input = True
    s.spec_mode = spec
    sent = []

    def worker(line):
        sent.append(line)
        inject(s, "DONE 0 1 0 0 stop")

    s._proc.stdin.write.side_effect = worker
    list(s.stream_chat([{"role": "user", "content": "same prompt"}], temperature=temp, _literal_live_input=True))
    assert len(sent) == 1
    assert (" live_input=1 " in sent[0]) is available
    assert sent[0].endswith(" 42\n")
