import gc
import os
import signal
import threading
import warnings
import weakref
from typing import Any, Callable

import pytest
from pytest_httpx import HTTPXMock

import assemblyai as aai
from tests.unit import factories

pytestmark = pytest.mark.httpx_mock(can_send_already_matched_responses=True)
_needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

# How long a forked child may take. A background call in it takes milliseconds,
# unless it waits for a worker that does not exist, which is forever.
_CHILD_TIME_LIMIT = 5

_REFUSED = "RuntimeError: cannot schedule new futures after shutdown"


@pytest.fixture(autouse=True)
def api(httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch) -> HTTPXMock:
    """Answers every request with a body that suits all four classes."""

    transcript = factories.generate_dict_factory(
        factories.TranscriptCompletedResponseFactory
    )()
    httpx_mock.add_response(
        json={
            **transcript,
            "text": "Hello.",
            "words": [],
            "confidence": 0.9,
            "audio_duration_ms": 100,
            "session_id": "session",
            "upload_url": "https://example.org/audio",
        }
    )
    # On macOS, looking up the system's proxies crashes a forked child.
    monkeypatch.setenv("no_proxy", "*")
    return httpx_mock


@pytest.fixture
def client() -> aai.Client:
    return aai.Client(settings=aai.Settings(api_key="test"))


def _in_a_forked_child(call: Callable[[], Any]) -> str:
    """Runs `call` in a forked child, and returns its result or its error as text."""

    reader, writer = os.pipe()
    with warnings.catch_warnings():
        # Python 3.12 warns about forking a process that has threads.
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(_CHILD_TIME_LIMIT)  # ends the child, whatever it waits for
            try:
                outcome = str(call())
            except Exception as error:
                outcome = f"{type(error).__name__}: {error}"
            os.write(writer, outcome.encode())
        finally:
            os._exit(0)
    os.close(writer)
    with os.fdopen(reader, "rb") as pipe:
        outcome = pipe.read().decode()
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGALRM:
        return f"no result after {_CHILD_TIME_LIMIT} seconds"
    return outcome


def _upload(transcriber: aai.Transcriber) -> str:
    return transcriber.upload_file_async(b"audio").result()


def _transcribe_sync(transcriber: aai.SyncTranscriber) -> str:
    return transcriber.transcribe_async(b"audio").result().text


def _dictate(transcriber: aai.DictationTranscriber) -> str:
    with transcriber.open_live() as session:
        session.write(b"audio")
    return session.result().text


def _wait_for_group(group: aai.TranscriptGroup) -> str:
    group.wait_for_completion_async().result()
    return group.status.value


@_needs_fork
@pytest.mark.parametrize(
    "build, call, expected",
    [
        (
            lambda client: aai.Transcriber(client=client, max_workers=1),
            _upload,
            "https://example.org/audio",
        ),
        (
            lambda client: aai.SyncTranscriber(client=client, max_workers=1),
            _transcribe_sync,
            "Hello.",
        ),
        (
            lambda client: aai.DictationTranscriber(client=client, max_workers=1),
            _dictate,
            "Hello.",
        ),
        (
            lambda client: aai.TranscriptGroup(["id"], client=client),
            _wait_for_group,
            "completed",
        ),
    ],
    ids=["Transcriber", "SyncTranscriber", "DictationTranscriber", "TranscriptGroup"],
)
def test_a_background_call_finishes_in_a_forked_child(
    client: aai.Client, build: Any, call: Any, expected: str
):
    # Given: a background call before the fork, which starts a worker thread
    # that the child does not get
    owner = build(client)
    assert call(owner) == expected

    # When: a forked child makes a background call
    outcome = _in_a_forked_child(lambda: call(owner))

    # Then: it finishes there, and still does in the parent
    assert outcome == expected
    assert call(owner) == expected


@_needs_fork
def test_a_background_call_finishes_in_the_child_of_a_forked_child(client: aai.Client):
    # Given: a transcriber used in the parent
    transcriber = aai.SyncTranscriber(client=client, max_workers=1)
    _transcribe_sync(transcriber)

    # When: a forked child uses it too, and then forks a child of its own
    def use_and_fork_again() -> str:
        _transcribe_sync(transcriber)
        return _in_a_forked_child(lambda: _transcribe_sync(transcriber))

    # Then: a background call finishes in the second child
    assert _in_a_forked_child(use_and_fork_again) == "Hello."


@_needs_fork
def test_a_forked_child_does_not_repeat_the_jobs_waiting_in_the_parent(
    client: aai.Client, api: HTTPXMock
):
    def uploads() -> Any:
        return [request.read() for request in api.get_requests()]

    # Given: a parent whose only worker is busy, with two uploads waiting
    transcriber = aai.Transcriber(client=client, max_workers=1)
    release = threading.Event()
    transcriber._executor.submit(release.wait, 60)
    waiting = [transcriber.upload_file_async(data) for data in (b"one", b"two")]

    # When: a forked child uploads a file of its own
    def upload_in_the_child() -> Any:
        transcriber.upload_file_async(b"child").result()
        return uploads()

    outcome = _in_a_forked_child(upload_in_the_child)
    release.set()
    for upload in waiting:
        upload.result(timeout=10)

    # Then: the child sent its own file only, and the parent sent the other two
    assert outcome == str([b"child"])
    assert uploads() == [b"one", b"two"]


@_needs_fork
@pytest.mark.parametrize(
    "transcriber_class, call",
    [(aai.SyncTranscriber, _transcribe_sync), (aai.DictationTranscriber, _dictate)],
    ids=["SyncTranscriber", "DictationTranscriber"],
)
def test_a_transcriber_closed_before_the_fork_stays_closed_in_the_child(
    client: aai.Client, transcriber_class: Any, call: Any
):
    # Given: a transcriber closed after a background call
    transcriber = transcriber_class(client=client)
    call(transcriber)
    transcriber.close()

    # When: a forked child makes a background call with it
    outcome = _in_a_forked_child(lambda: call(transcriber))

    # Then: it is refused, as in the parent
    assert outcome == _REFUSED


@_needs_fork
@pytest.mark.parametrize("closed, expected", [(False, "Hello."), (True, _REFUSED)])
def test_a_fork_during_another_threads_call_does_not_block_the_child(
    client: aai.Client, closed: bool, expected: str
):
    # Given: a transcriber, open or closed
    transcriber = aai.SyncTranscriber(client=client)
    _transcribe_sync(transcriber)
    if closed:
        transcriber.close()

    # When: the process forks while another thread is submitting a job, which
    # holds the pool's lock
    with transcriber._executor._shutdown_lock:
        outcome = _in_a_forked_child(lambda: _transcribe_sync(transcriber))

    # Then: the child does not wait for that lock
    assert outcome == expected


@_needs_fork
def test_a_forked_child_keeps_max_workers_and_the_parent_its_worker(
    client: aai.Client,
):
    # Given: a transcriber with a worker thread
    transcriber = aai.Transcriber(client=client, max_workers=3)
    _upload(transcriber)
    worker = transcriber._executor.submit(threading.get_ident).result()

    # When: the process forks
    outcome = _in_a_forked_child(lambda: transcriber._executor._max_workers)

    # Then: the child's limit is the one that was asked for
    assert outcome == "3"
    # and the parent goes on with the worker it had
    assert transcriber._executor.submit(threading.get_ident).result() == worker


def test_a_dropped_transcriber_does_not_leave_its_worker_behind(client: aai.Client):
    # Given: a transcriber with a worker thread
    transcriber = aai.Transcriber(client=client)
    _upload(transcriber)
    worker = transcriber._executor.submit(threading.current_thread).result()
    pool = weakref.ref(transcriber._executor)

    # When: it goes out of use
    del transcriber
    gc.collect()

    # Then: its pool goes with it, which ends the thread
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert pool() is None
