import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from serve.admission import Admission, QueueCancelled, QueueWaitExpired, inference_turn, try_acquire
from serve.protocol import StopMatcher


class EngineStartupTest(unittest.TestCase):
    def test_timeout_is_per_engine_and_survives_lazy_start(self):
        from serve.native_engine import ENGINE_READY_S, EngineStartup, HEROEngine, engine_ready_timeout

        startup = EngineStartup(engine_ready_timeout({"engine_ready_s": 7}), True)
        first = HEROEngine("hero", [], lazy=True, startup=startup)
        other = HEROEngine("hero", [], lazy=True)
        self.assertEqual(first.spawn[-1], EngineStartup(7, True))
        self.assertEqual(other.spawn[-1], EngineStartup(ENGINE_READY_S, False))
        self.assertEqual(engine_ready_timeout({}), ENGINE_READY_S)
        for invalid in (False, 0, -1, "7"):
            with self.assertRaises(ValueError):
                engine_ready_timeout({"engine_ready_s": invalid})


class AdmissionTest(unittest.TestCase):
    def test_drain_blocks_new_work_and_waits_for_last_release(self):
        gate = Admission(threading.Lock())
        self.assertTrue(gate.reserve(None))
        self.assertTrue(gate.reserve(2))
        self.assertIs(gate.reserve(2), False)
        self.assertEqual(gate.begin_drain(), 2)
        self.assertIsNone(gate.reserve(None))
        self.assertEqual(gate.rejected, 1)
        gate.release()
        self.assertEqual(gate.wait_for_drain(0), 1)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(gate.wait_for_drain, 2)
            gate.release()
            self.assertEqual(pending.result(timeout=1), 0)
        with self.assertRaises(RuntimeError):
            gate.release()
        self.assertIsNone(gate.reserve(2))

    def test_cancel_while_client_waits_without_deadline(self):
        fifo = threading.Lock()
        cancel = threading.Event()
        started = threading.Event()

        def wait():
            started.set()
            with inference_turn(fifo, None, cancel):
                self.fail("cancelled client admitted")

        with ThreadPoolExecutor(1) as pool:
            with fifo:
                pending = pool.submit(wait)
                self.assertTrue(started.wait(1))
                cancel.set()
                with self.assertRaises(QueueCancelled):
                    pending.result(timeout=1)

    def test_expired_wait_and_exception_release(self):
        fifo = threading.Lock()
        cancel = threading.Event()
        with self.assertRaises(QueueWaitExpired):
            try_acquire(fifo, time.monotonic(), cancel, 0.1)
        with self.assertRaises(ValueError):
            with inference_turn(fifo, None, cancel):
                self.assertTrue(fifo.locked())
                raise ValueError
        self.assertFalse(fifo.locked())

    def test_disconnected_during_acquire(self):
        cancel = threading.Event()

        class DisconnectOnAcquire:
            def __init__(self):
                self.lock = threading.Lock()

            def acquire(self, timeout):
                cancel.set()
                return self.lock.acquire(timeout=timeout)

            def release(self):
                self.lock.release()

        fifo = DisconnectOnAcquire()
        with self.assertRaises(QueueCancelled):
            try_acquire(fifo, None, cancel, 0.1)
        self.assertFalse(fifo.lock.locked())

    def test_stop_across_chunks(self):
        matcher = StopMatcher(["end", "ending"])
        self.assertEqual(matcher.push("ok e"), "ok ")
        self.assertEqual(matcher.push("nd!"), "")
        self.assertEqual(matcher.hit, "end")
        self.assertEqual(matcher.push("later"), "")
        self.assertEqual(matcher.flush(), "")


class AdmissionHttpTest(unittest.TestCase):
    def test_failed_request_releases_reservation_and_drain_wins_over_queue_limit(self):
        import json
        from http.client import HTTPConnection
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve

        tokenizer = ByteTokenizer()
        template = ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja")
        svc = Service(MockEngine(tokenizer, "hello"), tokenizer, template)
        svc.max_queue = 0
        server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def post(path, body):
            conn = HTTPConnection(*server.server_address, timeout=3)
            try:
                conn.request("POST", path, body, {"Content-Type": "application/json"})
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        self.assertEqual(post("/v1/chat/completions", "[]")[0], 400)
        self.assertEqual(svc.admission.wait_for_drain(1), 0)
        self.assertTrue(svc.admission.reserve(1))
        self.assertEqual(post("/v1/messages", "{}")[0], 429)
        self.assertEqual(svc.admission.begin_drain(), 1)
        self.assertEqual(post("/v1/responses", "{}")[0], 503)
        svc.admission.release()
        self.assertEqual(svc.admission.rejected, 1)
        self.assertEqual(svc.admission.reserved, 0)
