from pathlib import Path

from llm_platform_worker.v2_program import _failure_hint


def test_failure_hint_is_bounded_and_excludes_payload(tmp_path):
    log = tmp_path / "log.txt"
    entry = Path("course.py")
    assert _failure_hint(log, entry) == ""
    log.write_bytes(
        b"x" * 40000 + b"\xff\nTraceback (most recent call last):\r\n"
        b'  File "/private/course.py", line 81, in <module>\r\n'
        b'  File "/private/lib.py", line 12, in read\r\n'
        b"NameError: private payload\r\n"
    )
    assert _failure_hint(log, entry) == " (NameError, entrypoint line 81)"
    assert _failure_hint(log, Path("other.py")) == ""
    log.write_bytes(b"ValueError: private data")
    assert _failure_hint(log, entry) == ""
