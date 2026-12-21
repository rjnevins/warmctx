import unittest
from array import array

from warmctx.prompt import (
    derive_session,
    is_multimodal,
    lcp_len,
    pack_tokens,
    probe_payload,
    unpack_tokens,
)
from warmctx.util import sha256_hex


class PromptTests(unittest.TestCase):
    def test_explicit_session_header_priority(self):
        headers = {
            "X-Session-ID": "harness-session",
            "X-WarmCtx-Session": "ours-123",
            "X-Conversation-ID": "other",
        }
        sid, key, source = derive_session(headers, {"messages": []})
        self.assertEqual(sid, "ours-123")
        self.assertEqual(source, "header")
        self.assertEqual(key, sha256_hex("sid:ours-123")[:32])
        self.assertEqual(len(key), 32)

    def test_unsafe_session_id_is_hashed(self):
        sid, _, source = derive_session(
            {"X-WarmCtx-Session": "hello world\nnewline"}, {"messages": []}
        )
        self.assertEqual(source, "header")
        self.assertTrue(sid.startswith("sid-"))
        self.assertNotIn(" ", sid)
        self.assertNotIn("\n", sid)

    def test_auto_session_is_stable_across_turns(self):
        system = {"role": "system", "content": "system prompt v1"}
        first = {"role": "user", "content": "fix the flaky test"}
        payload1 = {"messages": [system, first]}
        payload2 = {
            "messages": [
                {"role": "system", "content": "system prompt v2 (volatile)"},
                first,
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "continue"},
            ]
        }
        sid1, key1, source1 = derive_session({}, payload1)
        sid2, key2, source2 = derive_session({}, payload2)
        self.assertEqual(source1, "auto")
        self.assertEqual(sid1, sid2)
        self.assertEqual(key1, key2)
        self.assertTrue(sid1.startswith("auto-"))

    def test_lcp_array_and_chunks(self):
        a = array("I", range(5000))
        b = array("I", range(4990)) + array("I", [99999] * 10)
        self.assertEqual(lcp_len(a, b), 4990)
        self.assertEqual(lcp_len(a, a), 5000)
        self.assertEqual(lcp_len([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(lcp_len([], [1]), 0)
        self.assertEqual(lcp_len([1], [2]), 0)

    def test_pack_roundtrip(self):
        tokens = array("I", [0, 1, 151644, 4294967295, 42])
        blob = pack_tokens(tokens)
        self.assertEqual(unpack_tokens(blob), tokens)

    def test_probe_payload_only_includes_prompt_affecting_fields(self):
        payload = {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function"}],
            "tool_choice": "auto",
            "temperature": 0.7,
            "max_tokens": 100,
            "id_slot": 3,
        }
        probe = probe_payload(payload)
        self.assertEqual(probe["messages"], payload["messages"])
        self.assertEqual(probe["tools"], payload["tools"])
        self.assertEqual(probe["add_generation_prompt"], True)
        self.assertNotIn("temperature", probe)
        self.assertNotIn("max_tokens", probe)
        self.assertNotIn("id_slot", probe)

    def test_multimodal_detection(self):
        self.assertFalse(
            is_multimodal(
                {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
            )
        )
        self.assertTrue(
            is_multimodal(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image_url", "image_url": {"url": "data:..."}},
                            ],
                        }
                    ]
                }
            )
        )
        self.assertFalse(is_multimodal({"messages": [{"role": "user", "content": "plain"}]}))


if __name__ == "__main__":
    unittest.main()
