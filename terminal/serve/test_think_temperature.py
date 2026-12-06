"""sasasin: phase-aware sampling ("thinking_temperature").  The thinking block samples at its own temperature and the answer at
"temperature"; the engine switches at </think> itself (GEN think_temperature=F think_end=ID, READY ... thinktemp).  The server
sends the two keys on each pass that starts inside the thinking block, and only to an engine that says thinktemp.

    python -m unittest serve.test_think_temperature -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import THINK_KEY, StrataEngine  # noqa: E402
from serve.test_thinking_hold import HoldCase, WindowEngine  # noqa: E402


class ThinkTempEngine(WindowEngine):
    def __init__(self, tok, can_think_temp=True, **kw):
        super().__init__(tok, **kw)
        self.can_think_temp = can_think_temp
        self.seen = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen.append({"think": (sampling or {}).get(THINK_KEY), "temperature": (sampling or {}).get("temperature")})
        return super().generate(ids, max_new, sampling, cancel, embeddings)



class ThinkTemperature(HoldCase):
    def start(self, can_think_temp=True, **kw):
        super().start(**kw)
        self.engine = ThinkTempEngine(self.tok, can_think_temp=can_think_temp, **kw)
        self.svc.engine = self.engine

    def think_end(self):
        return self.tok.encode("</think>", parse_special=True)[0]

    def test_no_thinking_temperature_no_key(self):
        self.start()
        self.assertEqual(self.chat(temperature=0.6), (WindowEngine.THOUGHT, WindowEngine.ANSWER))
        self.assertEqual(len(self.engine.passes), 1)
        self.assertIsNone(self.engine.seen[0]["think"])

    def test_the_thinking_pass_carries_the_thinking_temperature(self):
        self.start()
        self.assertEqual(self.chat(temperature=0.6, thinking_temperature=0.9), (WindowEngine.THOUGHT, WindowEngine.ANSWER))
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(self.engine.seen[0]["think"], (0.9, self.think_end()))
        self.assertEqual(self.engine.seen[0]["temperature"], 0.6)   # the answer's

    def test_an_engine_without_thinktemp_gets_no_key(self):
        self.start(can_think_temp=False)
        self.assertEqual(self.chat(temperature=0.6, thinking_temperature=0.9), (WindowEngine.THOUGHT, WindowEngine.ANSWER))
        self.assertIsNone(self.engine.seen[0]["think"])

    def test_the_pass_after_the_budget_wrap_up_is_the_answer(self):
        """The budget's wrap-up closes the thinking: the pass after it starts in the answer and carries no key."""
        self.start()
        got = self.chat(temperature=0.6, thinking_temperature=0.9, reasoning_budget_tokens=20)
        self.assertEqual(got, self.expected(20))
        seen = self.engine.seen
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0]["think"], (0.9, self.think_end()))
        self.assertIsNone(seen[1]["think"])

    def test_without_thinking_no_key(self):
        self.start()
        self.chat(temperature=0.6, thinking_temperature=0.9, chat_template_kwargs={"enable_thinking": False})
        self.assertTrue(all(p["think"] is None for p in self.engine.seen))

    def test_a_client_cannot_send_the_private_key(self):
        self.start(can_think_temp=False)
        self.chat(temperature=0.6, **{THINK_KEY: [0.1, 5]})
        self.assertIsNone(self.engine.seen[0]["think"])

    def test_a_bad_value_is_a_400(self):
        self.start()
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat(thinking_temperature="hot")
        self.assertEqual(cm.exception.code, 400)

    def test_gen_keys(self):
        keys = StrataEngine.sampling_keys({"temperature": 0.6, THINK_KEY: (0.9, 248069)})
        self.assertIn(" temperature=0.6", keys)
        self.assertIn(" think_temperature=0.9 think_end=248069", keys)
        self.assertNotIn("think", StrataEngine.sampling_keys({"temperature": 0.6, "thinking_temperature": 0.9}))
        self.assertNotIn("think", StrataEngine.sampling_keys({THINK_KEY: (0.9, 248069)}, q4s=True))


if __name__ == "__main__":
    unittest.main()
