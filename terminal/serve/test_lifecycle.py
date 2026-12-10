"""Model discovery, on-demand loading and safe unloading over the actual HTTP API."""
import json
import io
import os
import subprocess
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, EngineStuck, MockEngine, Service, StrataEngine, serve


class ResidentEngine(StrataEngine):
    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.loaded, self.starts, self.closes = False, 0, 0
        self.unloaded = True
        self.progress = None

    def alive(self):
        return self.loaded

    def exit_code(self):
        return None

    def restart(self):
        self.loaded = True
        self.starts += 1
        self.unloaded = False

    def close(self):
        self.loaded = False
        self.closes += 1

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class Lifecycle(unittest.TestCase):
    def test_close_cleans_up_after_a_broken_stdin_pipe(self):
        for running in (False, True):
            with self.subTest(running=running):
                engine = StrataEngine("missing-executable", [], lazy=True)
                read_fd, write_fd = os.pipe()
                stdin = os.fdopen(write_fd, "w")
                self.addCleanup(stdin.close)
                os.close(read_fd)                       # the engine's end of the pipe is already gone
                stdin.write("pending")                  # buffered: flush() and close() will hit the broken pipe
                proc = mock.Mock(stdin=stdin, stdout=io.StringIO())
                self.addCleanup(proc.stdout.close)
                proc.poll.side_effect = [None if running else 0, 0]
                engine.proc, engine.pump, engine.log = proc, mock.Mock(), io.StringIO()
                self.addCleanup(engine.log.close)
                engine.ended, engine.progress, engine.last = False, (1, 2), {"generated": 1}

                engine.close()

                self.assertTrue(stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(engine.log.closed)
                engine.pump.join.assert_called_once_with(timeout=2)
                self.assertIsNone(engine.proc)
                self.assertTrue(engine.ended)
                self.assertIsNone(engine.progress)
                self.assertEqual(engine.last, {})
                if running:
                    proc.terminate.assert_called_once()
                    proc.wait.assert_called_once_with(timeout=5)
                else:
                    proc.terminate.assert_not_called()
                    proc.wait.assert_not_called()
                proc.kill.assert_not_called()
                engine.close()                          # repeated cleanup is harmless

    def test_close_sends_eof_before_waiting_for_windows_reader(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = lambda **kwargs: self.assertTrue(proc.stdin.closed)
        engine.proc = proc
        engine.close()
        self.assertIsNone(engine.proc)
        proc.kill.assert_not_called()

    def test_close_does_not_forget_a_process_still_exiting(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 2)
        engine.proc = proc
        with self.assertRaisesRegex(EngineStuck, "still releasing"):
            engine.close()
        self.assertIs(engine.proc, proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_close_terminates_before_it_kills(self):
        # an engine that does not end on QUIT is terminated first (as the unload always did); kill is the last resort
        engine = StrataEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 20), 0]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        self.assertIsNone(engine.proc)

    def test_native_lazy_constructor_does_not_start_a_process(self):
        engine = StrataEngine("missing-executable", ["--max-context", "16384"], lazy=True)
        self.assertFalse(engine.alive())
        self.assertEqual(engine.max_context, 16384)
        self.assertIsNone(engine.exit_code())
        engine.close()

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def test_discover_chat_unload_and_stream_reload(self):
        self.assertEqual(self.request("/api/health")[1]["service"], "strata")
        self.assertFalse(self.request("/v1/status")[1]["loaded"])
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["status"]["value"], "unloaded")
        self.assertTrue(self.request("/props")[1]["models_autoload"])
        self.assertEqual(self.engine.starts, 0)
        chat = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        for _ in range(2):
            code, answer = self.request("/v1/chat/completions", chat)
            self.assertEqual(code, 200)
            self.assertEqual(answer["choices"][0]["message"]["content"], "Hello.")
        self.assertEqual(self.engine.starts, 1)
        self.assertFalse(self.request("/v1/unload", {})[1]["loaded"])
        code, stream = self.request("/v1/chat/completions", {**chat, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", stream)
        self.assertEqual(self.engine.starts, 2)

    def test_busy_auth_and_foreign_origin_cannot_unload(self):
        self.engine.loaded = True
        with self.svc.fifo:
            self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.svc.api_key = "local-secret"
        self.assertEqual(self.request("/v1/unload", {})[0], 401)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret",
                                                        "Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.engine.closes, 0)
        self.assertTrue(self.engine.loaded)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret"})[0], 200)

    def test_an_engine_that_died_on_load_is_reported_as_such(self):
        # EngineDied is a RuntimeError: it keeps its own answer ("the next request restarts it")
        def died():
            raise EngineDied("the engine ended while it started")
        self.engine.restart = died
        code, body = self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(code, 503)
        self.assertIn("the next request restarts it", body["error"]["message"])

    def test_explicit_load_and_model_matching(self):
        self.assertEqual(self.request("/v1/load", {"model": "other-model"})[0], 404)
        self.assertEqual(self.engine.starts, 0)
        before = time.time()
        code, status = self.request("/v1/load", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertTrue(status["loaded"])
        self.assertEqual(self.engine.starts, 1)
        self.assertGreaterEqual(self.svc.last_request_at, before)
        self.svc.status["queued"] = 1
        self.assertEqual(self.request("/v1/load", {})[0], 409)
        self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.assertEqual(self.engine.closes, 0)
        self.assertEqual(self.request("/v1/load", {}, {"Content-Type": "text/plain"})[0], 415)


class ParallelEnsureLoaded(unittest.TestCase):
    def _make_pair(self, base_env=None):
        tok = ByteTokenizer()
        engine = ResidentEngine(tok)
        engine.spawn = ("strata", ["--serve"], None, None, base_env, False, None)

        class FakeVision:
            def __init__(self):
                self.elastic = False
                self._alive = False
                self.restarts = 0
                self.unloads = 0

            def alive(self):
                return self._alive

            def restart(self):
                self.restarts += 1
                self._alive = True

            def unload(self):
                self.unloads += 1
                self._alive = False

        vision = FakeVision()
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"), vision=vision)
        return svc, engine, vision

    def test_parallel_restart_sets_gate_overlaps_and_cleans_up(self):
        base_env = {"KEEP": "1"}
        svc, engine, vision = self._make_pair(base_env=base_env)
        vision_entered = threading.Event()
        engine_entered = threading.Event()
        seen_gate: list[str | None] = []

        def v_restart():
            vision_entered.set()
            self.assertTrue(engine_entered.wait(timeout=3), "vision and engine did not overlap")
            vision.restarts += 1
            vision._alive = True

        def e_restart():
            gate = (engine.spawn[4] or {}).get("STRATA_START_GATE")
            seen_gate.append(gate)
            engine_entered.set()
            self.assertTrue(vision_entered.wait(timeout=3), "engine and vision did not overlap")
            # Wait for the gate file created when vision.restart() finishes
            deadline = time.time() + 3.0
            while gate and not os.path.exists(gate) and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(gate and os.path.exists(gate), "STRATA_START_GATE was not created")
            engine.loaded = True
            engine.starts += 1
            engine.unloaded = False

        vision.restart = v_restart
        engine.restart = e_restart

        with mock.patch.dict(os.environ, {"STRATA_VISION_PARALLEL": "1"}):
            with svc.fifo:
                svc.ensure_loaded()

        self.assertTrue(engine.loaded)
        self.assertTrue(vision.alive())
        self.assertEqual(len(seen_gate), 1)
        self.assertIsNotNone(seen_gate[0])
        self.assertFalse(os.path.exists(seen_gate[0]))
        self.assertFalse(os.path.exists(os.path.dirname(seen_gate[0])))
        self.assertIs(engine.spawn[4], base_env)
        self.assertNotIn("STRATA_START_GATE", base_env)

    def test_engine_failure_unloads_started_vision_and_cleans_gate(self):
        base_env = {"KEEP": "1"}
        svc, engine, vision = self._make_pair(base_env=base_env)
        seen_gate: list[str | None] = []

        def e_fail():
            seen_gate.append((engine.spawn[4] or {}).get("STRATA_START_GATE"))
            raise OSError("missing binary")

        engine.restart = e_fail
        with mock.patch.dict(os.environ, {"STRATA_VISION_PARALLEL": "1"}):
            with svc.fifo, self.assertRaisesRegex(EngineDied, "could not be started"):
                svc.ensure_loaded()

        self.assertEqual(vision.restarts, 1)
        self.assertEqual(vision.unloads, 1)
        self.assertFalse(vision.alive())
        self.assertIs(engine.spawn[4], base_env)
        self.assertFalse(os.path.exists(seen_gate[0]))

    def test_vision_failure_unloads_started_engine_and_raises_engine_died(self):
        svc, engine, vision = self._make_pair(base_env={"KEEP": "1"})
        seen_gate: list[str | None] = []

        def v_fail():
            raise RuntimeError("mmproj corrupt")

        def e_ok():
            gate = (engine.spawn[4] or {}).get("STRATA_START_GATE")
            seen_gate.append(gate)
            deadline = time.time() + 3.0
            while gate and not os.path.exists(gate) and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(gate and os.path.exists(gate), "gate must still be touched when vision fails")
            engine.loaded = True
            engine.starts += 1
            engine.unloaded = False

        vision.restart = v_fail
        engine.restart = e_ok

        with mock.patch.dict(os.environ, {"STRATA_VISION_PARALLEL": "1"}):
            with svc.fifo, self.assertRaisesRegex(EngineDied, "vision encoder failed to start: mmproj corrupt"):
                svc.ensure_loaded()

        self.assertFalse(engine.loaded)
        self.assertTrue(engine.unloaded)
        self.assertEqual(engine.closes, 1)
        self.assertFalse(os.path.exists(seen_gate[0]))

    def test_disable_switches_fall_back_to_serial(self):
        for env_val, attr_val in (("0", True), ("1", False)):
            with self.subTest(env=env_val, vision_parallel=attr_val):
                svc, engine, vision = self._make_pair(base_env={"KEEP": "1"})
                svc.vision_parallel = attr_val
                order: list[str] = []

                def v_restart():
                    order.append("vision_start")
                    vision._alive = True
                    order.append("vision_done")

                def e_restart():
                    order.append("engine_start")
                    self.assertNotIn("STRATA_START_GATE", engine.spawn[4] or {})
                    engine.loaded = True
                    engine.unloaded = False

                vision.restart = v_restart
                engine.restart = e_restart

                with mock.patch.dict(os.environ, {"STRATA_VISION_PARALLEL": env_val}):
                    with svc.fifo:
                        svc.ensure_loaded()

                self.assertEqual(order, ["vision_start", "vision_done", "engine_start"])


class ElasticStatusTests(unittest.TestCase):
    def test_elastic_status_states(self):
        tok = ByteTokenizer()
        engine = ResidentEngine(tok)
        engine.loaded = False
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertEqual(svc.elastic_status()["status"], "not loaded")
        self.assertFalse(svc.elastic_status()["loaded"])

        engine.loaded = True
        engine.info = {"vram_elastic": 1}
        self.assertEqual(svc.elastic_status()["status"], "unsupported")
        self.assertTrue(svc.elastic_status()["loaded"])

        engine.info = {"vram_elastic": 1, "elastic_vram_keep_mib": 4096, "elastic_sysram_keep_mib": 8192}
        engine.elastic_status = lambda timeout=5.0: {
            "vram_keep_mib": 4096, "vram_free_mib": 4200, "at_vram_floor": 0,
            "sysram_keep_mib": 8192, "ram_avail_mib": 9000, "at_ram_floor": 0,
        }
        with svc.fifo:
            self.assertEqual(svc.elastic_status()["status"], "busy")
        res = svc.elastic_status()
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["loaded"])
        self.assertEqual(res["vram_keep_mib"], 4096)
        self.assertEqual(res["sysram_keep_mib"], 8192)

    def test_extreme_pressure_early_unload_triggers_and_resets(self):
        tok = ByteTokenizer()
        engine = ResidentEngine(tok)
        engine.loaded = True
        engine.info = {"vram_elastic": 1, "elastic_vram_keep_mib": 4096, "elastic_sysram_keep_mib": 8192}
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc.elastic_pressure_unload_s = 10.0
        svc.last_request_at = time.time() - 60.0

        state = {"vram_keep_mib": 4096, "vram_free_mib": 1500, "at_vram_floor": 1,
                 "sysram_keep_mib": 8192, "ram_avail_mib": 12000, "at_ram_floor": 0}
        engine.elastic_status = lambda timeout=5.0: dict(state)

        # Starts counting at t=100, does not unload yet at t=105
        self.assertEqual(svc.check_extreme_pressure_once(now=100.0), "pressure")
        self.assertTrue(engine.loaded)
        self.assertEqual(svc.check_extreme_pressure_once(now=105.0), "pressure")
        self.assertTrue(engine.loaded)

        # Pressure clears at t=108 -> timer resets
        state["vram_free_mib"] = 4100
        self.assertEqual(svc.check_extreme_pressure_once(now=108.0), "ok")
        self.assertIsNone(svc._extreme_pressure_since)

        # Sustained SysRAM floor pressure from t=200 to t=211 -> triggers early unload
        state["at_vram_floor"] = 0
        state["at_ram_floor"] = 1
        state["ram_avail_mib"] = 3000
        self.assertEqual(svc.check_extreme_pressure_once(now=200.0), "pressure")
        self.assertEqual(svc.check_extreme_pressure_once(now=211.0), "unloaded")
        self.assertFalse(engine.loaded)
        self.assertEqual(svc._extreme_pressure_unloads, 1)


if __name__ == "__main__":
    unittest.main()
