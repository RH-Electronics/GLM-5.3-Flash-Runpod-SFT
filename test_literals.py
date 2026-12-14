"""Run with the pinned audit environment and tokenizer, without model weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare as p


def dialogue(body):
    return {
        "messages": [
            {"role": "system", "content": "Answer in Russian."},
            {"role": "user", "content": "Расскажи про токены."},
            {"role": "assistant", "content": body},
        ]
    }


class LiteralTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = p.Encoder(p.BASE)

    def test_labels(self):
        enc = self.enc
        bodies = [
            "Примеры 💋 `<tool_call>`, `<|python|>`, `<tool_response>`.",
            "Еще [MASK] и <|system|>.",
            "EOS <|endoftext|> посередине и в конце <|endoftext|>",
        ]
        row = dialogue(bodies[0])
        for body in bodies[1:]:
            row["messages"].extend(dialogue(body)["messages"][1:])
        with self.assertRaisesRegex(ValueError, "GLM control token"):
            enc.encode(row)
        row[p.LITERAL_KEY] = True
        ids, labels, runs = enc.encode(row)
        self.assertEqual(runs, 3)
        self.assertEqual(ids.count(enc.eos), 1)
        self.assertEqual(ids[-1], enc.eos)
        self.assertEqual(labels[-1], enc.eos)
        self.assertEqual(
            enc.t.decode(list(ids[:-1]), skip_special_tokens=False),
            enc.template.render(messages=row["messages"], add_generation_prompt=False),
        )
        active = [x for x in labels[:-1] if x != -100]
        self.assertTrue(enc.added_ids.isdisjoint(active))
        self.assertEqual(
            enc.t.decode(active, skip_special_tokens=False), "".join(bodies)
        )
        for marker in (
            "<tool_call>",
            "<tool_response>",
            "[MASK]",
            "<|system|>",
            "<|endoftext|>",
        ):
            self.assertEqual(len(enc.t.encode(marker, add_special_tokens=False).ids), 1)
            self.assertGreater(len(enc.literal_ids(marker)), 1)

    def test_still_strict(self):
        for field, index, value in [
            ("content", 0, "<|user|>"),
            ("content", 1, "<|system|>"),
            ("tool_calls", 2, [{}]),
            ("reasoning_content", 2, "secret"),
            ("content", 2, "<think>reasoning</think>answer"),
            ("content", 2, "plain"),
        ]:
            row = dialogue("[MASK]")
            row[p.LITERAL_KEY] = True
            row["messages"][index][field] = value
            with self.assertRaises(ValueError):
                self.enc.encode(row)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "WORK", Path(tmp)):
            src, dst = p.WORK / "src.jsonl", p.WORK / "dst.jsonl"
            lines = [
                json.dumps(dialogue(s), ensure_ascii=False)
                for s in [
                    "okay",
                    "<tool_call> и <tool_response>",
                    "[MASK]",
                    "<tool_call>",
                    "<|system|>",
                    "<|endoftext|>",
                ]
            ]
            original = "\r\n".join(lines).encode()
            src.write_bytes(original)
            selected = range(2, 7)
            for selection, limit in [([2], 8320), ([1], 8320), ([8], 8320)]:
                with self.assertRaises(p.Rejected):
                    p.export_literals(src, dst, selection, limit)
                self.assertFalse(dst.exists())
            p.export_literals(src, dst, selected, 8320)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(
                dst.read_bytes().replace(b'"_glm_literal_assistant_v1":true,', b""),
                original,
            )
            with self.assertRaises(p.Rejected):
                p.export_literals(src, dst, selected, 8320)
            rep = json.loads((p.WORK / "audit.json").read_text())
            rows, stats = p.audit(dst)
            self.assertEqual(stats["sha256"], rep["sha256"])
            self.assertEqual(stats["kept"], 6)
            self.assertEqual(stats["literal_dialogues"], 5)
            self.assertEqual(stats["invalid"], 0)
            self.assertEqual(rows[0], self.enc.encode(json.loads(lines[0]))[:2])
            self.assertEqual(
                rep["literal_rows"][0]["messages"][0]["markers"],
                {"<tool_call>": 1, "<tool_response>": 1},
            )
            src.write_text(json.dumps(dialogue("[MASK]" * 100)))
            with self.assertRaises(p.Rejected):
                p.export_literals(src, p.WORK / "long", [1], 32)
            self.assertFalse((p.WORK / "long").exists())


if __name__ == "__main__":
    unittest.main()
