import pathlib
import unittest

DOC = pathlib.Path(__file__).parents[1] / "NEXT_PROTOCOL_IMPLEMENTATION.md"

class ProtocolHandoffTests(unittest.TestCase):
    def test_handoff_declares_boundaries_and_gates(self):
        text = DOC.read_text(encoding="utf-8")
        for phrase in ("2^3", "full_read", "dynamic_q", "action_window", "context_window", "BLOCKED", "PARTIAL", "same-case joint error", "persistent-personality"):
            self.assertIn(phrase, text)

if __name__ == "__main__":
    unittest.main()
