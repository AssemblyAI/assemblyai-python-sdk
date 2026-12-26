import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

_ROOT = Path(__file__).resolve().parents[2]

# A user's program: it opens a session, then ends in one of several ways.
_PROGRAM = """
import signal, sys, threading, time
from assemblyai.streaming.v3 import (
    RealTimeEvents, RealTimeParameters, RealTimeTranscriber, RealTimeTranscriberOptions
)
from assemblyai.streaming.v3 import client as client_module

client_module._UNUSED_AFTER_SECONDS = 0.6  # a shorter wait than for users

# A test run started in the background would pass on an ignored SIGINT.
signal.signal(signal.SIGINT, signal.default_int_handler)
client = RealTimeTranscriber(
    RealTimeTranscriberOptions(
        api_key="offline-test", api_host=sys.argv[1], connect_timeout=5, terminate_timeout=2
    )
)
begun = threading.Event()
client.on(RealTimeEvents.Begin, lambda c, e: begun.set())
client.on(RealTimeEvents.Turn, lambda c, e: print(e.transcript, flush=True))
client.connect(RealTimeParameters(sample_rate=16000))
assert begun.wait(5)
print("begun", flush=True)
"""


@pytest.fixture
def server():
    """A real local server that answers every audio message with a turn.
    ``ended`` is set once the client's session is over, and ``terminated`` if
    the client asked for that with a Terminate."""
    ended = threading.Event()
    terminated = threading.Event()

    def turn(order):
        return json.dumps(
            {
                "type": "Turn",
                "turn_order": order,
                "turn_is_formatted": True,
                "end_of_turn": True,
                "end_of_turn_confidence": 1.0,
                "transcript": f"turn-{order}",
                "words": [],
            }
        )

    def session(websocket):
        turns = 0
        websocket.send(
            json.dumps(
                {"type": "Begin", "id": "s", "expires_at": "2030-01-01T00:00:00Z"}
            )
        )
        try:
            while True:
                message = websocket.recv()
                if isinstance(message, bytes):
                    if message == b"mute":
                        websocket.recv()  # the Terminate, left unanswered
                        websocket.recv()  # raises once the client closes
                    time.sleep(2.5 if message == b"slow" else 0.1)
                    websocket.send(turn(turns))
                    turns += 1
                elif "Terminate" in message:
                    terminated.set()
                    websocket.send(json.dumps({"type": "Termination"}))
                    break
        except ConnectionClosed:
            pass
        ended.set()

    with serve(session, "127.0.0.1", 0) as running:
        thread = threading.Thread(target=running.serve_forever, daemon=True)
        thread.start()
        yield f"ws://127.0.0.1:{running.socket.getsockname()[1]}", ended, terminated
        running.shutdown()


def _run(url, ending, interrupt=False):
    """Run the program and return its exit code and what it printed."""
    program = subprocess.Popen(
        [sys.executable, "-c", _PROGRAM + ending, url],
        cwd=_ROOT,
        env={**os.environ, "PYTHONPATH": str(_ROOT)},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert program.stdout.readline() == "begun\n"
        if interrupt:
            program.send_signal(signal.SIGINT)
        try:
            code = program.wait(timeout=10)
        except subprocess.TimeoutExpired:
            code = "still running"
            program.kill()
        return code, program.stdout.read().split()
    finally:
        program.kill()
        program.wait()
        program.stdout.close()


@pytest.mark.parametrize(
    ("ending", "exit_code"),
    [
        pytest.param("raise ValueError('user bug')", 1, id="crash"),
        pytest.param("", 0, id="end-of-program"),
        pytest.param("client.disconnect(terminate=True)", 0, id="disconnected"),
    ],
)
def test_program_exits_and_ends_the_session(server, ending, exit_code):
    # Given: a program that sends audio, then ends
    url, ended, terminated = server
    audio = "client.stream([bytes(3200)] * 3)\n"

    # When: it runs
    code, printed = _run(url, audio + ending)

    # Then: it got every turn, exited, and told the server the session is over
    assert (code, printed) == (exit_code, ["turn-0", "turn-1", "turn-2"])
    assert ended.wait(2)
    assert terminated.is_set()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_interrupted_program_exits_and_ends_the_session(server):
    url, ended, _ = server
    code, _ = _run(url, "threading.Event().wait()", interrupt=True)
    assert code in (130, -signal.SIGINT)
    assert ended.wait(2)


def test_program_exits_when_the_server_does_not_answer(server):
    url, ended, _ = server
    code, _ = _run(url, "client.stream(b'mute')")
    assert code == 0
    assert ended.wait(2)


def test_program_with_two_sessions_exits(server):
    url, _, _ = server
    code, _ = _run(
        url,
        """
other = RealTimeTranscriber(client._options)
other.connect(RealTimeParameters(sample_rate=16000))
""",
    )
    assert code == 0


def test_session_outlives_the_main_thread_while_another_thread_uses_it(server):
    # Given: a program whose main code ends while a worker still streams
    url, ended, _ = server
    worker = """
def work():
    for _ in range(2):
        time.sleep(1.8)
        client.stream(bytes(3200))
    client.disconnect(terminate=True)

threading.Thread(target=work).start()
"""
    # When: it runs
    code, printed = _run(url, worker)

    # Then: the worker's session wasn't cut short
    assert (code, printed) == (0, ["turn-0", "turn-1"])
    assert ended.wait(2)


def test_session_continues_while_a_daemon_thread_streams(server):
    # Given: a microphone callback, on a daemon thread, that outlives the main code
    url, ended, terminated = server
    microphone = """
def capture():
    for _ in range(8):
        client.stream(bytes(3200))
        time.sleep(0.25)

threading.Thread(target=capture, daemon=True).start()
"""
    # When: it runs
    code, printed = _run(url, microphone)

    # Then: the session ends only after the audio does
    assert (code, printed) == (0, [f"turn-{n}" for n in range(8)])
    assert ended.wait(2)
    assert terminated.is_set()


def test_turns_that_take_longer_than_the_timeout_are_delivered(server):
    # Given: a program that ends with turns to come: the first after more than
    # a second, and all of them together after more than the 2 s timeout
    url, ended, _ = server
    backlog = """
client.on(RealTimeEvents.Turn, lambda c, e: time.sleep(0.3))
client.stream([b"slow"] + [bytes(3200)] * 7)
"""
    # When: it runs
    code, printed = _run(url, backlog)

    # Then: none of them is lost
    assert (code, printed) == (0, [f"turn-{n}" for n in range(8)])
    assert ended.wait(2)


def test_program_exits_after_sys_exit_in_a_handler(server):
    url, ended, _ = server
    code, _ = _run(
        url,
        """
client.on(RealTimeEvents.Turn, lambda c, e: sys.exit(1))
client.stream(bytes(3200))
""",
    )
    assert code == 0  # Python ignores SystemExit outside the main thread
    assert ended.wait(2)


def test_program_has_not_ended_when_only_the_importing_thread_has():
    # Given: a host whose first Python thread, now finished, imported `threading`
    # (before Python 3.13, `main_thread()` is then that dead thread)
    host = f"""
import _thread, sys, time
assert "threading" not in sys.modules
sys.path = {[str(_ROOT), *sys.path]!r}
_thread.start_new_thread(__import__, ("threading",))
time.sleep(0.5)
from assemblyai.streaming.v3 import client
print(client._program_ended())
"""
    # When: it asks whether the program has ended
    result = subprocess.run(
        [sys.executable, "-S", "-c", host],
        stdout=subprocess.PIPE,
        text=True,
        timeout=20,
    )

    # Then: it hasn't
    assert result.stdout == "False\n"
