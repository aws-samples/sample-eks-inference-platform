"""Per-pod log ring buffer: appended (not replaced) from `kubectl logs
--timestamps` fetches, tqdm progress bars (\\r) collapsed to their last
state, long lines truncated with the full text kept, a `seq` that only
grows, and the load phase parsed from vLLM's lines."""
import os

import pytest

from dash_testlib import FIXTURES
from dashboard import logs


def stamped(lines, start=0):
    """Prefix each line with a kubelet timestamp (RFC3339Nano, trailing zeros trimmed)."""
    return "".join(f"2026-12-07T06:25:{(start + i) // 10:02d}.{(start + i) % 10}1Z {ln}\n"
                   for i, ln in enumerate(lines))


def bench_log_lines():
    with open(os.path.join(FIXTURES, "vllm_load_log.txt.in"), "rb") as f:
        return f.read().decode("utf-8", "replace").split("\n")[:-1]


def test_progress_bars_collapse_to_their_last_state():
    buf = logs.LogBuffer()
    buf.append(stamped(["\rFetching 10 files:   0%|  | 0/10\rFetching 10 files: 100%|##| 10/10\r"]))
    assert buf.snapshot()["lines"] == ["Fetching 10 files: 100%|##| 10/10"]


def test_long_lines_are_truncated_with_the_full_text_kept():
    buf = logs.LogBuffer()
    long = "x" * 4320
    buf.append(stamped([long, "short"]))
    first, second = buf.snapshot()["lines"]
    assert len(first["text"]) == logs.MAX_CHARS + 1 and first["text"].endswith("…") and first["full"] == long
    assert set(first) == {"text", "full"}
    assert second == "short", "a line that was not cut is a plain string"


def test_seq_grows_and_the_ring_keeps_the_last_400_lines():
    buf = logs.LogBuffer()
    buf.append(stamped([f"line {i}" for i in range(450)]))
    snap = buf.snapshot()
    assert len(snap["lines"]) == logs.MAX_LINES and snap["seq"] == 450
    assert snap["lines"][0] == "line 50"


def test_an_overlapping_fetch_appends_only_new_lines():
    buf = logs.LogBuffer()
    first = stamped(["a", "b", "c"])
    buf.append(first)
    assert buf.since_time() == "2026-12-07T06:25:00Z"
    # The next fetch from sinceTime (whole seconds) returns the same second again.
    added = buf.append(first + stamped(["d"], start=3))
    assert added == 1
    assert buf.snapshot()["lines"] == ["a", "b", "c", "d"]
    assert buf.snapshot()["seq"] == 4


def test_blank_lines_are_dropped():
    buf = logs.LogBuffer()
    buf.append(stamped(["", "   ", "\r", "kept"]))
    assert buf.snapshot()["lines"] == ["kept"]


def test_unstamped_text_is_still_appended():
    buf = logs.LogBuffer()
    buf.append("no timestamp here\nsecond\n")
    assert buf.snapshot()["lines"] == ["no timestamp here", "second"]


@pytest.mark.parametrize("upto,phase,progress", [
    (16, None, None),                    # engine starting up, nothing loaded yet
    (17, "weights", None),               # Fetching 10 files
    (37, "weights", 0.6),                # Loading safetensors checkpoint shards: 60% | 3/5
    (43, "weights", 1.0),                # all shards, "Model loading took"
    (47, "compile", None),               # Starting torch.compile
    (55, "cuda-graphs", None),           # Capturing CUDA graphs
    (57, "starting", None),              # Graph capturing finished
    (130, "starting", None),             # never back: the API server fetches its config again later
])
def test_phase_follows_the_real_vllm_load(upto, phase, progress):
    buf = logs.LogBuffer()
    buf.append(stamped(bench_log_lines()[:upto]))
    snap = buf.snapshot()
    assert (snap["phase"], snap["progress"]) == (phase, progress)


def test_the_real_load_log_reads_cleanly():
    buf = logs.LogBuffer()
    buf.append(stamped(bench_log_lines()))
    texts = [logs.line_text(ln) for ln in buf.snapshot()["lines"]]
    assert not any("\r" in t for t in texts)
    assert max(len(t) for t in texts) <= logs.MAX_CHARS + 1
    assert any(t.startswith("Loading safetensors checkpoint shards: 100%") for t in texts)


def test_deploy_tail_is_the_last_lines_text():
    buf = logs.LogBuffer()
    buf.append(stamped([f"l{i}" for i in range(20)]))
    assert logs.tail_text(buf.snapshot(), 14) == [f"l{i}" for i in range(6, 20)]
    assert logs.tail_text(None, 14) == []
