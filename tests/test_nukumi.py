import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import optiDataset
import test_search
import train_st
import web_app


class TestOptiDataset(unittest.TestCase):
    def test_clean_pdf_text_dedups_faux_bold_and_rejoins_hyphens(self):
        raw = "FFiigguurree 4: CCoonnffiigg→→DDrriivveerrss\nConnect the cli-\nent module."
        cleaned = optiDataset.clean_pdf_text(raw)
        self.assertIn("Figure 4: Config→Drivers", cleaned)
        self.assertIn("client module.", cleaned)

    def test_split_markdown_splits_oversized_first_block_after_heading(self):
        heading = "## Wiring Instructions"
        sentence = "Connect terminal BO-1 to the 24VAC damper actuator common terminal carefully. "
        huge_block = sentence * 40  # ~3040 chars, well over max_chars=1600
        md = f"{heading}\n\n{huge_block}"
        chunks = optiDataset.split_markdown_into_chunks(md, min_chars=100, max_chars=1600, overlap_chars=200)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 1600)
            self.assertTrue(chunk.startswith(heading))

    def test_split_markdown_table_repeats_headers(self):
        rows = ["| Point | Type | Description |", "| --- | --- | --- |"]
        for i in range(60):
            rows.append(f"| AV-{i} | Analog Value | Zone temperature setpoint number {i} for controller |")
        md = "## BACnet Points\n\n" + "\n".join(rows)
        chunks = optiDataset.split_markdown_into_chunks(md, min_chars=50, max_chars=800)
        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertIn("| Point | Type | Description |", chunk)
            self.assertLessEqual(len(chunk), 800)

    def test_rel_path_disambiguation_and_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "Honeywell"))
            os.makedirs(os.path.join(tmp, "Trane"))
            os.makedirs(os.path.join(tmp, "exclude_Old"))

            hw_pdf = os.path.join(tmp, "Honeywell", "QuickStart.pdf")
            tr_pdf = os.path.join(tmp, "Trane", "QuickStart.pdf")
            hw_docx = os.path.join(tmp, "Honeywell", "Points.docx")
            ex_pdf = os.path.join(tmp, "exclude_Old", "Secret.pdf")

            for p in (hw_pdf, tr_pdf, hw_docx, ex_pdf):
                with open(p, "wb") as f:
                    f.write(b"%PDF-1.4\n")

            # Multi-format manual discovery includes .docx and excludes exclude_Old
            manuals = optiDataset.iter_active_manual_files(tmp)
            rel_paths = {os.path.relpath(p, tmp).replace("\\", "/") for _, p in manuals}
            self.assertEqual(rel_paths, {"Honeywell/QuickStart.pdf", "Trane/QuickStart.pdf", "Honeywell/Points.docx"})

            # Exact rel_path lookup disambiguates identically named PDFs
            self.assertEqual(optiDataset.find_active_pdf_path(tmp, "Honeywell/QuickStart.pdf"), os.path.realpath(hw_pdf))
            self.assertEqual(optiDataset.find_active_pdf_path(tmp, "Trane/QuickStart.pdf"), os.path.realpath(tr_pdf))

            # Excluded and traversal paths must be rejected
            self.assertIsNone(optiDataset.find_active_pdf_path(tmp, "exclude_Old/Secret.pdf"))
            self.assertIsNone(optiDataset.find_active_pdf_path(tmp, "Secret.pdf"))
            self.assertIsNone(optiDataset.find_active_pdf_path(tmp, "../etc/passwd.pdf"))
            self.assertIsNone(optiDataset.find_active_pdf_path(tmp, "Honeywell/../../QuickStart.pdf"))


class TestHybridSearchHelpers(unittest.TestCase):
    def test_bm25_tokenizer_preserves_part_numbers(self):
        tokens = test_search.tokenize_for_bm25("How do I wire the WEB-RL6N and AV-123?")
        self.assertIn("web-rl6n", tokens)
        self.assertIn("web", tokens)
        self.assertIn("rl6n", tokens)
        self.assertIn("av-123", tokens)
        self.assertIn("123", tokens)
        self.assertNotIn("how", tokens)
        self.assertNotIn("the", tokens)

    def test_bm25_ranks_exact_model_first(self):
        corpus = [
            "General thermostat installation instructions for commercial spaces.",
            "Set DIP switch SW1 on the CIPer Model 30 (31-00206) to ON for BACnet MS/TP.",
            "Default login credentials for Niagara station web interface.",
        ]
        idx = test_search.BM25Index(corpus, file_names=["gen.pdf", "31-00206.pdf", "niagara.pdf"])
        hits = idx.search("31-00206 CIPer Model 30 DIP switch", top_k=3)
        self.assertEqual(hits[0]["corpus_id"], 1)

    def test_filter_active_corpus_respects_rel_path_and_docx(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "Honeywell"))
            os.makedirs(os.path.join(tmp, "exclude_Legacy"))
            with open(os.path.join(tmp, "Honeywell", "Guide.pdf"), "wb") as f:
                f.write(b"pdf")
            with open(os.path.join(tmp, "Honeywell", "Spec.docx"), "wb") as f:
                f.write(b"docx")
            with open(os.path.join(tmp, "exclude_Legacy", "Guide.pdf"), "wb") as f:
                f.write(b"old")

            paragraphs = ["active pdf chunk", "active docx chunk", "excluded pdf chunk"]
            file_names = ["Guide.pdf", "Spec.docx", "Guide.pdf"]
            rel_paths = ["Honeywell/Guide.pdf", "Honeywell/Spec.docx", "exclude_Legacy/Guide.pdf"]
            pages = [1, 1, 1]
            embeddings = torch.randn(3, 4)

            with mock.patch.object(test_search, "pdf_dir", tmp):
                fp, ff, fpg, femb, fcat, frel = test_search.filter_active_corpus(
                    paragraphs, file_names, pages, embeddings, rel_paths=rel_paths
                )

            self.assertEqual(fp, ["active pdf chunk", "active docx chunk"])
            self.assertEqual(frel, ["Honeywell/Guide.pdf", "Honeywell/Spec.docx"])
            self.assertEqual(femb.shape, (2, 4))


class TestWebAppSecurityAndStreaming(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.pdf_dir = os.path.join(self.tmp_dir.name, "pdfFiles")
        os.makedirs(os.path.join(self.pdf_dir, "Honeywell"))
        os.makedirs(os.path.join(self.pdf_dir, "exclude_Hidden"))

        self.sample_pdf_bytes = b"%PDF-1.4\n" + (b"0123456789ABCDEF" * 5000)  # ~80KB (> 64KB chunk)
        with open(os.path.join(self.pdf_dir, "Honeywell", "Manual.pdf"), "wb") as f:
            f.write(self.sample_pdf_bytes)
        with open(os.path.join(self.pdf_dir, "exclude_Hidden", "Secret.pdf"), "wb") as f:
            f.write(b"%PDF-1.4\nsecret")

        self.pdf_patch = mock.patch.object(web_app, "pdf_dir", self.pdf_dir)
        self.pdf_patch.start()
        web_app.AUTH_FAILURES.clear()

        bm25 = test_search.BM25Index(["dummy paragraph"], file_names=["Manual.pdf"])
        self.server = web_app.FieldSupportHTTPServer(
            ("127.0.0.1", 0),
            web_app.FieldSupportHandler,
            retriever=None,  # Not called in auth/pdf/manifest tests
            paragraphs=["dummy paragraph"],
            file_names=["Manual.pdf"],
            rel_paths=["Honeywell/Manual.pdf"],
            pages=[1],
            categories=["Honeywell"],
            paragraph_embeddings=torch.zeros(1, 4),
            bm25_index=bm25,
            manual_count=1,
            access_pin="123456",
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.pdf_patch.stop()
        self.tmp_dir.cleanup()

    def _request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        req_headers = headers or {}
        if body is not None and isinstance(body, dict):
            body = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = resp.getheaders()
        status = resp.status
        conn.close()
        return status, resp_headers, data

    def test_auth_login_secure_cookie_and_lockout(self):
        # Unauthenticated status check returns 401
        status, _, _ = self._request("GET", "/api/status")
        self.assertEqual(status, 401)

        # Failed logins trigger lockout after MAX_FAILURES
        for _ in range(web_app.MAX_FAILURES):
            status, _, _ = self._request("POST", "/api/login", {"pin": "000000"}, {"X-Forwarded-For": "10.0.0.9"})
            self.assertEqual(status, 401)
        status, _, _ = self._request("POST", "/api/login", {"pin": "123456"}, {"X-Forwarded-For": "10.0.0.9"})
        self.assertEqual(status, 429)

        # Valid login from another IP succeeds and sets Secure cookie when X-Forwarded-Proto=https
        status, headers, _ = self._request(
            "POST",
            "/api/login",
            {"pin": "123456"},
            {"X-Forwarded-For": "10.0.0.10", "X-Forwarded-Proto": "https"},
        )
        self.assertEqual(status, 200)
        cookies = [v for k, v in headers if k.lower() == "set-cookie"]
        self.assertTrue(any("nukumi_auth=" in c and "Secure" in c for c in cookies))

    def test_pdf_rel_path_streaming_range_and_traversal_blocking(self):
        auth_cookie = f"nukumi_auth={self.server.expected_token}"

        # Full PDF streamed across multiple 64KB chunks matches exact bytes
        status, _, data = self._request("GET", "/pdf/Honeywell/Manual.pdf", headers={"Cookie": auth_cookie})
        self.assertEqual(status, 200)
        self.assertEqual(data, self.sample_pdf_bytes)

        # HTTP Range request returns 206 Partial Content
        status, _, data = self._request(
            "GET",
            "/pdf/Honeywell/Manual.pdf",
            headers={"Cookie": auth_cookie, "Range": "bytes=0-99"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(data, self.sample_pdf_bytes[:100])

        # Traversal and excluded folders are blocked
        status, _, _ = self._request("GET", "/pdf/exclude_Hidden/Secret.pdf", headers={"Cookie": auth_cookie})
        self.assertEqual(status, 400)
        status, _, _ = self._request("GET", "/pdf/Honeywell/../../etc/passwd.pdf", headers={"Cookie": auth_cookie})
        self.assertEqual(status, 400)

    def test_manifest_uses_domain_config(self):
        status, _, data = self._request("GET", "/manifest.json")
        self.assertEqual(status, 200)
        manifest = json.loads(data.decode("utf-8"))
        self.assertIn("short_name", manifest)
        self.assertEqual(manifest["short_name"], "Nukumi")


class TestTrainStLoRAAndQLoRA(unittest.TestCase):
    def test_resolve_training_mode(self):
        with mock.patch.object(train_st, "_pkg_available", side_effect=lambda name: name == "peft"):
            self.assertEqual(train_st.resolve_training_mode("auto", cuda_available=True), "lora")
            self.assertEqual(train_st.resolve_training_mode("full", cuda_available=True), "full")
            with self.assertRaises(RuntimeError):
                train_st.resolve_training_mode("qlora", cuda_available=True)

        with mock.patch.object(train_st, "_pkg_available", return_value=False):
            self.assertEqual(train_st.resolve_training_mode("auto", cuda_available=True), "full")
            with self.assertRaises(RuntimeError):
                train_st.resolve_training_mode("lora", cuda_available=True)

        with mock.patch.object(train_st, "_pkg_available", return_value=True):
            self.assertEqual(train_st.resolve_training_mode("qlora", cuda_available=True), "qlora")
            with self.assertRaises(RuntimeError):
                train_st.resolve_training_mode("qlora", cuda_available=False)

    def test_select_precision(self):
        self.assertEqual(train_st.select_precision(cuda_available=False), (False, False))
        # Turing (RTX 2070, SM 7.5) uses fp16 rather than emulated bf16
        self.assertEqual(train_st.select_precision(cuda_available=True, major_cc=7), (True, False))

    def test_lora_and_qlora_configs(self):
        lora_cfg = train_st.build_lora_config(lora_r=8, lora_alpha=16)
        self.assertEqual(lora_cfg.r, 8)
        self.assertEqual(lora_cfg.lora_alpha, 16)
        self.assertEqual(lora_cfg.target_modules, "all-linear")

        bnb_cfg = train_st.build_qlora_bnb_config(use_bf16=False)
        self.assertTrue(bnb_cfg.load_in_4bit)
        self.assertEqual(bnb_cfg.bnb_4bit_quant_type, "nf4")
        self.assertEqual(bnb_cfg.bnb_4bit_compute_dtype, torch.float16)

    def test_load_training_pairs_weights_feedback_2x_and_skips_formula(self):
        with tempfile.TemporaryDirectory() as tmp:
            syn_csv = os.path.join(tmp, "synthetic.csv")
            fb_csv = os.path.join(tmp, "feedback.csv")
            with open(syn_csv, "w", encoding="utf-8", newline="") as f:
                f.write("query,paragraph,file_name,category\n")
                f.write("How to set baud rate?,Set DIP switch 1 ON.,31-00206.pdf,Honeywell\n")
            with open(fb_csv, "w", encoding="utf-8", newline="") as f:
                f.write("timestamp,rating,user_query,search_query,active_device,file_name,page,paragraph,note\n")
                f.write("2026-12-01,up,Default IP?,Default IP?,,31-00584.pdf,10,Default IP is 192.168.1.160.,\n")
                f.write("2026-12-01,up,277V amps?,277V amps?,,Standard Engineering Formula,,,\n")
                f.write("2026-12-01,down,Wrong hit,Wrong hit,,31-00584.pdf,11,Unrelated,missed\n")

            ds, syn_cnt, up_cnt, down_cnt = train_st.load_training_pairs(
                synthetic_csv=syn_csv,
                feedback_csv=fb_csv,
                manuals_dir=os.path.join(tmp, "missing_pdfs"),
            )
            self.assertEqual(syn_cnt, 1)
            self.assertEqual(up_cnt, 1)
            self.assertEqual(down_cnt, 1)
            # 1 synthetic + 2x (1 valid 👍 feedback) = 3 total pairs
            self.assertEqual(len(ds), 3)
            self.assertIn("[Honeywell | 31-00206]", ds[0]["positive"])


if __name__ == "__main__":
    unittest.main()
