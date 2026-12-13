from __future__ import annotations

import json
import unittest

from graft.chunker import Chunk, build_chunk_index, chunk_file, retrieve_scored_chunks
from graft.extract import (
    ExtractionOption,
    ExtractionResult,
    FieldExtraction,
    FieldSpec,
    compute_term_coverage,
    find_answer_sentence,
    format_highlighted_excerpt,
    parse_value,
    schema_from_raw,
    strip_citations,
)


class TestExtractParsers(unittest.TestCase):
    def test_strip_citations(self) -> None:
        raw = "[README.md:289-294] 120 requests per second"
        self.assertEqual(strip_citations(raw, ("[README.md:289-294]",)), "120 requests per second")

    def test_not_found_and_no_citations(self) -> None:
        self.assertEqual(parse_value("Not found in the provided files.", (), "str"), (None, "not_found"))
        self.assertEqual(parse_value("[a.py:1] Not found in the provided files.", ("[a.py:1]",), "int", default=-1), (-1, "not_found"))
        self.assertEqual(parse_value("120", (), "int"), (None, "not_found"))

    def test_int_parsing(self) -> None:
        c = ("[README.md:1]",)
        self.assertEqual(parse_value("[README.md:1] 120", c, "int"), (120, "ok"))
        self.assertEqual(parse_value("[README.md:1] 3 per second", c, "int"), (3, "ok"))
        self.assertEqual(parse_value("[README.md:1] 1,200 req/s", c, "int"), (1200, "ok"))
        self.assertEqual(parse_value("[README.md:1] 120/s", c, "int"), (120, "ok"))
        self.assertEqual(parse_value("[README.md:1] 30s", c, "int"), (30, "ok"))
        self.assertEqual(parse_value("[README.md:1] 100ms", c, "int"), (100, "ok"))
        self.assertEqual(parse_value("[README.md:1] -5", c, "int"), (-5, "ok"))
        # Refuse silent float truncation or identifier digit extraction
        self.assertEqual(parse_value("[README.md:1] 3.5 seconds", c, "int"), (None, "parse_error"))
        self.assertEqual(parse_value("[README.md:1] step-2b", c, "int"), (None, "parse_error"))
        self.assertEqual(parse_value("[README.md:1] v2", c, "int"), (None, "parse_error"))

    def test_float_parsing(self) -> None:
        c = ("[cfg.py:1]",)
        self.assertEqual(parse_value("[cfg.py:1] 3.5 seconds", c, "float"), (3.5, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] 1,024.25MB", c, "float"), (1024.25, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] none", c, "float"), (None, "parse_error"))

    def test_bool_parsing(self) -> None:
        c = ("[cfg.py:1]",)
        self.assertEqual(parse_value("[cfg.py:1] true", c, "bool"), (True, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] enabled", c, "bool"), (True, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] on", c, "bool"), (True, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] False", c, "bool"), (False, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] disabled", c, "bool"), (False, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] off", c, "bool"), (False, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] No pool on property", c, "bool"), (False, "ok"))
        self.assertEqual(parse_value("[cfg.py:1] enabled or disabled", c, "bool"), (None, "parse_error"))

    def test_list_parsing(self) -> None:
        c = ("[a.py:1-5]",)
        self.assertEqual(
            parse_value("[a.py:1-5] `alpha`, `beta`, and `alpha`.", c, "list[str]"),
            (["alpha", "beta"], "ok"),
        )

    def test_schema_and_result(self) -> None:
        schema = schema_from_raw(
            {
                "fields": [
                    {"name": "rate_limit", "query": "stripe rate limit", "type": "int", "required": True},
                    {"name": "optional_note", "query": "note", "type": "str", "default": "n/a"},
                ]
            }
        )
        self.assertEqual(len(schema), 2)
        with self.assertRaises(ValueError):
            FieldSpec(name="bad", query="q", type="dict")  # type: ignore[arg-type]

        res = ExtractionResult(
            fields=(
                FieldExtraction("rate_limit", 120, "[README.md:1] 120", ("[README.md:1]",), "ok", 8.2, 1.0, 4.1, 310.0, 22),
                FieldExtraction("optional_note", "n/a", "", (), "not_found", 0.0, 0.0, 1.0, 0.0, 0),
            ),
            corpus_files=10,
            corpus_bytes=4096,
        )
        self.assertEqual(res.failures(schema), ())
        parsed = json.loads(res.to_json(include_provenance=True))
        self.assertEqual(parsed["data"], {"rate_limit": 120, "optional_note": "n/a"})
        self.assertEqual(parsed["provenance"]["rate_limit"]["citations"], ["[README.md:1]"])

        conflict_res = ExtractionResult(
            fields=(
                FieldExtraction(
                    "rate_limit",
                    None,
                    "[README.md:1] 120 vs [stripe.py:4] 80 (conflicting sources)",
                    ("[README.md:1]", "[stripe.py:4]"),
                    "conflict",
                    10.0,
                    1.0,
                    2.0,
                    180.0,
                    150,
                    confidence=0.91,
                    conflict_prob=0.91,
                    options=(
                        ExtractionOption(120, "120", "[README.md:1]", "ok", 0.54, 0.99, 0.98),
                        ExtractionOption(80, "80", "[stripe.py:4]", "ok", 0.43, 0.98, 0.97),
                    ),
                    reason="README says 120/s while stripe.py sets 80/s.",
                ),
            )
        )
        self.assertEqual(len(conflict_res.failures(schema[:1])), 1)
        cp = json.loads(conflict_res.to_json())["provenance"]["rate_limit"]
        self.assertEqual(cp["status"], "conflict")
        self.assertEqual(cp["conflict_prob"], 0.91)
        self.assertEqual([o["value"] for o in cp["options"]], [120, 80])

    def test_scored_retrieval(self) -> None:
        idx = build_chunk_index(
            [
                Chunk("README.md", 1, 2, "Stripe rate limit is 120 per second"),
                Chunk("other.py", 1, 2, "def unrelated(): pass"),
            ]
        )
        hits = retrieve_scored_chunks(idx, "stripe rate limit", k=2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].file, "README.md")
        self.assertGreater(hits[0][1], 0.0)
        self.assertEqual(retrieve_scored_chunks(idx, "zzzz_nonexistent_token", k=2), ())

    def test_term_coverage(self) -> None:
        slots = (Chunk("README.md", 1, 2, "Stripe rate limit is 120 per second"),)
        self.assertEqual(compute_term_coverage("What is the stripe rate limit?", slots), 1.0)
        self.assertAlmostEqual(compute_term_coverage("What is the mars colony tax rate?", slots), 0.25)
        self.assertEqual(compute_term_coverage("Who is sexy?", slots), 0.0)

    def test_html_chunking_preserves_lines_and_strips_noise(self) -> None:
        html = """<!doctype html>
<html>
<head>
  <style>.price { color: red; }</style>
  <script>window.__DATA__ = {"fake_price": 999999};</script>
</head>
<body>
  <div class="price-card"><span>Price:</span> <span>$485,000</span></div>
  <table>
    <tr><th>Year Built</th><td>1998</td></tr>
    <tr><th>HOA Fee</th><td>$245/mo</td></tr>
  </table>
</body>
</html>"""
        chunks = chunk_file("house.html", html, lines_per_chunk=4, stride=4)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].line_start, 8)
        self.assertEqual(chunks[0].line_end, 11)
        self.assertNotIn("999999", chunks[0].text)
        self.assertNotIn("color: red", chunks[0].text)
        self.assertIn("$485,000", chunks[0].text)
        self.assertIn("Year Built : 1998", chunks[0].text)
        self.assertEqual(parse_value("[house.html:8] $485,000", ("[house.html:8]",), "int"), (485000, "ok"))
        self.assertEqual(parse_value("[house.html:11] $245/mo", ("[house.html:11]",), "int"), (245, "ok"))
        self.assertEqual(parse_value("[house.html:9] 4-bedroom", ("[house.html:9]",), "int"), (4, "ok"))

    def test_structural_scope_breadcrumbs(self) -> None:
        html = "<html><head><title>Site</title></head><body><h1>742 Maple Crest Dr</h1><p>Price: $685,000</p></body></html>"
        h_chunks = chunk_file("austin.html", html, lines_per_chunk=1, stride=1)
        self.assertTrue(all(c.context == "742 Maple Crest Dr" for c in h_chunks))

        md = "# Billing\n\n## Stripe Limits\n\nRate limit is 120/s.\n"
        m_chunks = chunk_file("README.md", md, lines_per_chunk=2, stride=2)
        self.assertEqual(m_chunks[-1].context, "Billing > Stripe Limits")

        py = "class LimitingStateMachine:\n    def check(self):\n        return True\n"
        p_chunks = chunk_file("state.py", py, lines_per_chunk=2, stride=2)
        self.assertEqual(p_chunks[-1].context, "class LimitingStateMachine")

    def test_deterministic_sentence_highlight(self) -> None:
        excerpt = (
            "Barcelona is a city on the northeastern coast of Spain. "
            "It has a population of 1.6 million within city limits. "
            "Its municipal area is 102.2 square kilometers."
        )
        self.assertEqual(
            find_answer_sentence(excerpt, "102.2"),
            "Its municipal area is 102.2 square kilometers.",
        )
        rendered = format_highlighted_excerpt(excerpt, "102.2", ansi=False)
        self.assertIn(">>> Its municipal area is [102.2] square kilometers. <<<", rendered)

    def test_v6_default_cross_layers_and_adapter_discovery(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from graft import default_cross_layers
        from graft.cli import discover_adapter

        self.assertEqual(default_cross_layers("Qwen/Qwen2.5-1.5B-Instruct", 2), (3, 8, 13, 18, 23, 27))
        self.assertEqual(default_cross_layers("Qwen/Qwen2.5-1.5B-Instruct", 10), (10, 13, 16, 19, 22, 25))
        self.assertEqual(default_cross_layers("Qwen/Qwen2.5-0.5B-Instruct", 8), (8, 11, 13, 16, 18, 21))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "qwen_pointer_v4_adapter.safetensors"
            b = root / "qwen_pointer_v6_1_5b_s10_adapter.safetensors"
            a.write_bytes(b"old")
            b.write_bytes(b"new")
            import os

            os.utime(a, (1000, 1000))
            os.utime(b, (2000, 2000))
            self.assertEqual(discover_adapter(search_dirs=(root,)), b)

    def test_repl_also_cited_and_corroboration(self) -> None:
        from graft.extract import ExtractionOption, format_repl_answer

        opts = (
            ExtractionOption(99.99, "99.99%", "[02_SOW.md:5-10]", "ok", 0.4, 0.99, 0.95, "Minimum monthly uptime is 99.99%."),
            ExtractionOption(99.95, "99.95%", "[01_MSA.md:1-6]", "ok", 0.2, 0.98, 0.94, "Minimum monthly uptime is 99.95%."),
            ExtractionOption(99.99, "99.99%", "[03_Summary.md:1-3]", "ok", 0.1, 0.95, 0.90, "Uptime is 99.99%."),
        )
        f = FieldExtraction(
            "sla", 99.99, "[02_SOW.md:5-10] 99.99%", ("[02_SOW.md:5-10]",), "ok",
            12.0, 1.0, 1.0, 200.0, 300, confidence=0.99, conflict_prob=0.27, options=opts,
        )
        out = format_repl_answer(f, compact=True, ansi=False)
        self.assertIn("Corroborated by [03_Summary.md:1-3]", out)
        self.assertIn("[ALSO CITED · conflict 27%] [01_MSA.md:1-6] → 99.95%", out)


if __name__ == "__main__":
    unittest.main()
