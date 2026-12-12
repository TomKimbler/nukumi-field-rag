"""
Technical Manual Corpus Extraction and Cleaning Pipeline.

Extracts clean chunks with source filename, subfolder category, and page metadata from pdfFiles/
(including subfolders, while skipping any subfolder or file starting with `ignore_` or `exclude_`)
and saves them to search_corpus_dataset/ for Hybrid Search (ModernBERT + BM25) and RAG.

Supports two extraction backends:
- `docling` (optional, MIT): layout-aware Markdown with preserved wiring/DIP/point tables
  plus native `.docx`/`.xlsx`/`.pptx` support.
- `pypdf` (built-in fallback, BSD): fast, zero-ML-overhead PDF text extractor.

Includes an incremental per-file cache (`.parse_cache.json`) so newly added manuals are
parsed in seconds without re-parsing unchanged files.
"""

import argparse
import json
import os
import re
from datasets import Dataset
from pypdf import PdfReader

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

pdf_dir = os.path.join(project_root, "pdfFiles")
corpus_output_dir = os.path.join(project_root, "search_corpus_dataset")
parse_cache_path = os.path.join(project_root, ".parse_cache.json")

EXCLUDED_PREFIXES = ("ignore_", "exclude_", ".")
GENERIC_FOLDER_NAMES = {"misc", "unsorted", "other", "general", "temp", "tmp", "pdfs", "manuals"}
DOCLING_SUPPORTED_EXTS = (".pdf", ".docx", ".xlsx", ".pptx")


def is_excluded_name(name: str) -> bool:
    """Return True if a directory or filename starts with 'ignore_', 'exclude_', or '.'."""
    return name.lower().startswith(EXCLUDED_PREFIXES)


def format_category_from_path(pdf_directory: str, full_path: str) -> str:
    """
    Derive a clean, domain-agnostic category breadcrumb from a file's relative subfolder path.
    Example: `pdfFiles/Honeywell/Optimizer_Advanced/31-00584.pdf` -> `Honeywell > Optimizer Advanced`
    """
    rel_dir = os.path.relpath(os.path.dirname(full_path), pdf_directory)
    if rel_dir in ("", "."):
        return ""
    parts: list[str] = []
    for raw_part in rel_dir.replace("\\", "/").split("/"):
        if not raw_part or raw_part in (".", ".."):
            continue
        cleaned = re.sub(r"[_\s]+", " ", raw_part).strip()
        if not cleaned or cleaned.lower() in GENERIC_FOLDER_NAMES:
            continue
        parts.append(cleaned)
    return " > ".join(parts)


def build_active_rel_path_category_map(pdf_directory: str) -> dict[str, str]:
    """Map active manual relative paths (e.g. 'Honeywell/31-00584.pdf') to clean category breadcrumbs."""
    result: dict[str, str] = {}
    for _fname, full_path in iter_active_manual_files(pdf_directory):
        rel_path = os.path.relpath(full_path, pdf_directory).replace("\\", "/")
        result[rel_path] = format_category_from_path(pdf_directory, full_path)
    return result


def build_active_pdf_category_map(pdf_directory: str) -> dict[str, str]:
    """Map active manual filenames to their clean subfolder category breadcrumb."""
    return {
        fname: format_category_from_path(pdf_directory, fpath)
        for fname, fpath in iter_active_manual_files(pdf_directory)
    }


def format_context_text(paragraph: str, file_name: str = "", category: str = "") -> str:
    """
    Prepend lightweight category & manual-title context to a paragraph for dense embedding
    and contrastive training so similar text from different vendors/trades stays distinct.
    """
    manual_title = os.path.splitext(os.path.basename(file_name))[0].strip() if file_name else ""
    header_parts = [p for p in (category.strip(), manual_title) if p]
    if header_parts:
        return f"[{' | '.join(header_parts)}] {paragraph}"
    return paragraph


def iter_active_pdf_files(pdf_directory: str) -> list[tuple[str, str]]:
    """
    Recursively walk `pdf_directory` and return a sorted list of `(filename, full_path)`
    for all active PDFs, pruning any subfolder or file starting with `ignore_` or `exclude_`.
    """
    return iter_active_source_files(pdf_directory, extensions=(".pdf",))


def iter_active_manual_files(pdf_directory: str) -> list[tuple[str, str]]:
    """
    Recursively walk `pdf_directory` and return a sorted list of `(filename, full_path)`
    for all active manuals across all supported formats (PDF and Docling office formats),
    pruning any subfolder or file starting with `ignore_`, `exclude_`, or `.`.
    """
    return iter_active_source_files(pdf_directory, extensions=DOCLING_SUPPORTED_EXTS)


def iter_active_source_files(
    pdf_directory: str,
    extensions: tuple[str, ...] = (".pdf",),
) -> list[tuple[str, str]]:
    """
    Recursively walk `pdf_directory` and return a sorted list of `(filename, full_path)`
    for all active files matching `extensions`, pruning `ignore_`/`exclude_`/`.` entries.
    """
    if not os.path.exists(pdf_directory):
        return []

    exts = tuple(e.lower() for e in extensions)
    active_files: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(pdf_directory):
        dirs[:] = sorted(d for d in dirs if not is_excluded_name(d))
        for filename in sorted(files):
            if is_excluded_name(filename):
                continue
            if filename.lower().endswith(exts):
                active_files.append((filename, os.path.join(root, filename)))

    return active_files


def find_active_pdf_path(pdf_directory: str, target_path: str) -> str | None:
    """
    Locate `target_path` (either a relative path like `Honeywell/foo.pdf` or a bare filename
    like `foo.pdf`) inside `pdf_directory` or any of its active (non-excluded) subfolders.
    Returns None if not found, invalid/traversal, or inside an `ignore_`/`exclude_` folder.
    """
    if not target_path:
        return None

    normalized = target_path.replace("\\", "/").lstrip("/")
    parts = [p for p in normalized.split("/") if p]
    if not parts or any(p in (".", "..") or is_excluded_name(p) for p in parts):
        return None

    # Exact relative-path match first (disambiguates duplicate filenames across subfolders)
    if len(parts) > 1:
        base_real = os.path.realpath(pdf_directory)
        candidate = os.path.realpath(os.path.join(base_real, *parts))
        if (
            candidate.startswith(base_real + os.sep)
            and os.path.isfile(candidate)
            and candidate.lower().endswith(".pdf")
        ):
            return candidate
        return None

    safe_target = parts[0]
    for filename, full_path in iter_active_pdf_files(pdf_directory):
        if filename == safe_target:
            return full_path
    return None


def clean_pdf_text(text: str) -> str:
    """
    Clean common PDF extraction artifacts from technical manuals:
    - Collapse faux-bold duplicated characters (e.g., 'FFiigguurree 44' -> 'Figure 4',
      'CCoonnffiigg→→DDrriivveerrss' -> 'Config→Drivers') produced by overlapping PDF glyphs.
    - Fix broken hyphenated line wraps.
    """
    if not text:
        return ""

    def _dedup_match(match: re.Match) -> str:
        s = match.group(0)
        return s[::2]

    # Match sequences of 3+ doubled character pairs (6+ chars total, e.g., FFiigg...)
    text = re.sub(r"(?:([^\W\d_])\1){3,}", _dedup_match, text)
    # Also collapse doubled arrows or punctuation around faux-bold headers
    text = re.sub(r"([→•–—])\1+", r"\1", text)
    # Rejoin words hyphenated across line breaks (e.g. "cli-\nent" -> "client")
    text = re.sub(r"([a-zA-Z])-\s*\n\s*([a-z])", r"\1\2", text)
    return text


def _chunk_long_block(text: str, max_chars: int = 1600, overlap_chars: int = 250) -> list[str]:
    """
    Split an oversized paragraph/page into overlapping word-boundary chunks that stay
    comfortably within ModernBERT's 512-token window (~1600 chars) so dense tables
    and bottom-of-page specs are never silently truncated.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            split_at = text.rfind(". ", start + max_chars // 2, end)
            if split_at != -1:
                end = split_at + 1
            else:
                space_at = text.rfind(" ", start + max_chars // 2, end)
                if space_at != -1:
                    end = space_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        next_start = max(end - overlap_chars, start + 1)
        if next_start < text_len and text[next_start - 1] != " ":
            next_space = text.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        start = next_start
    return chunks


def split_into_paragraphs(
    text: str,
    min_chars: int = 120,
    max_chars: int = 1600,
    overlap_chars: int = 250,
) -> list[str]:
    """
    Split cleaned plain page text (from pypdf) into token-bounded technical chunks.
    Preserves numeric/wiring/DIP-switch tables (up to 55% digits) and splits oversized pages
    into overlapping ~1600-char windows to avoid 512-token truncation.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    valid_paragraphs: list[str] = []

    for p in paragraphs:
        p = p.strip()
        if len(p) < min_chars:
            continue
        if re.search(r"\.{5,}", p):
            continue
        numbers = sum(c.isdigit() for c in p)
        if numbers / len(p) > 0.55:
            continue

        p = re.sub(r"\s+", " ", p)
        for chunk in _chunk_long_block(p, max_chars=max_chars, overlap_chars=overlap_chars):
            if len(chunk) >= min_chars:
                valid_paragraphs.append(chunk)

    return valid_paragraphs


def _compact_markdown(md_text: str) -> str:
    """
    Strip Docling's image placeholders and collapse excess alignment spaces inside
    Markdown pipe tables (`|   foo    |` -> `| foo |`, `|------|` -> `|---|`)
    so dense wiring/point tables stay compact and token-efficient.
    """
    if not md_text:
        return ""
    md_text = re.sub(r"<!--\s*image\s*-->", "", md_text)
    cleaned_lines: list[str] = []
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [re.sub(r"\s+", " ", c).strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
                cleaned_lines.append("| " + " | ".join("---" for _ in cells) + " |")
            else:
                cleaned_lines.append("| " + " | ".join(cells) + " |")
        else:
            cleaned_lines.append(re.sub(r"[ \t]+", " ", stripped))
    return "\n".join(cleaned_lines)


def _split_markdown_table(
    table_block: str,
    prefix: str,
    max_chars: int = 1600,
) -> list[str]:
    """
    Split an oversized Markdown pipe table cleanly on row boundaries, repeating the
    section heading/caption (`prefix`) and table header rows on every continuation chunk.
    """
    lines = [ln for ln in table_block.splitlines() if ln.strip()]
    if len(lines) <= 2:
        combined = f"{prefix}\n{table_block}".strip() if prefix else table_block
        return _chunk_long_block(combined, max_chars=max_chars)

    header_lines = lines[:2] if re.match(r"^\|\s*---", lines[1]) else lines[:1]
    body_lines = lines[len(header_lines):]
    header_block = "\n".join(header_lines)
    base_prefix = f"{prefix}\n{header_block}" if prefix else header_block

    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(base_prefix)

    for row in body_lines:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_chars:
            chunks.append(base_prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(base_prefix) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        chunks.append(base_prefix + "\n" + "\n".join(current_rows))
    return chunks


def split_markdown_into_chunks(
    md_text: str,
    min_chars: int = 100,
    max_chars: int = 1600,
    overlap_chars: int = 250,
) -> list[str]:
    """
    Markdown-aware chunker for Docling output:
    - Compacts padded Markdown tables and strips image placeholders.
    - Keeps section headings (`# ...`) and table captions (`Table X.`) attached to the
      following paragraph or table instead of detaching or dropping them.
    - Splits oversized tables on row boundaries while repeating header rows.
    """
    compact = _compact_markdown(clean_pdf_text(md_text))
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", compact) if b.strip()]
    if not raw_blocks:
        return []

    chunks: list[str] = []
    current_heading = ""
    buf = ""

    def _flush():
        nonlocal buf
        text = buf.strip()
        buf = ""
        if len(text) < min_chars:
            return
        if re.search(r"\.{5,}", text):
            return
        chunks.append(text)

    for block in raw_blocks:
        if re.search(r"\.{5,}", block):
            continue

        is_heading = block.startswith("#")
        is_table = block.startswith("|") and "\n|" in block

        if is_heading:
            # Flush previous section if it already has substantial content
            if len(buf) >= min_chars:
                _flush()
            current_heading = block
            buf = block
            continue

        if is_table:
            # Keep pending heading/caption attached to this table
            table_prefix = buf.strip() if buf.strip() else current_heading
            candidate = f"{table_prefix}\n\n{block}".strip() if table_prefix else block
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                # If buf held prose beyond the heading, flush it first
                if buf.strip() and buf.strip() != current_heading and len(buf.strip()) >= min_chars:
                    # Preserve short table captions (e.g. "Table 22. ...") with the table
                    lines = buf.strip().splitlines()
                    if len(lines[-1]) <= 140 and re.match(r"^(Table|Fig\.?|Figure)\s+\d+", lines[-1], re.I):
                        caption = lines[-1]
                        buf = "\n".join(lines[:-1]).strip()
                        _flush()
                        table_prefix = f"{current_heading}\n{caption}".strip() if current_heading else caption
                    else:
                        _flush()
                        table_prefix = current_heading
                else:
                    buf = ""
                for tchunk in _split_markdown_table(block, table_prefix, max_chars=max_chars):
                    if len(tchunk) >= min_chars:
                        chunks.append(tchunk)
                buf = ""
            continue

        # Normal prose or bullet list block
        def _append_or_split_prose(prose_block: str):
            nonlocal buf
            candidate = f"{current_heading}\n\n{prose_block}" if current_heading else prose_block
            if len(candidate) <= max_chars:
                buf = candidate
                return
            heading_overhead = len(current_heading) + 2 if current_heading else 0
            effective_max = max(min_chars, max_chars - heading_overhead)
            for sub in _chunk_long_block(prose_block, max_chars=effective_max, overlap_chars=overlap_chars):
                prefixed = f"{current_heading}\n\n{sub}" if current_heading else sub
                if len(prefixed) >= min_chars:
                    chunks.append(prefixed)
            buf = ""

        if not buf:
            _append_or_split_prose(block)
        elif len(buf) + len(block) + 2 <= max_chars:
            buf = f"{buf}\n\n{block}"
        else:
            _flush()
            _append_or_split_prose(block)

    _flush()
    return chunks


def _docling_available() -> bool:
    try:
        import docling  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_backend(backend: str) -> str:
    b = (backend or "auto").strip().lower()
    if b == "pypdf":
        return "pypdf"
    if b == "docling":
        if not _docling_available():
            raise RuntimeError("Docling backend requested, but `docling` is not installed. Install with: pip install docling")
        return "docling"
    return "docling" if _docling_available() else "pypdf"


def _create_docling_converter(do_ocr: bool = False):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions(do_ocr=do_ocr, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )


def _extract_file_pypdf(file_path: str) -> list[tuple[int, str]]:
    """Return list of `(page_no, chunk_text)` extracted via pypdf."""
    results: list[tuple[int, str]] = []
    reader = PdfReader(file_path)
    for page_idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text()
        if not extracted:
            continue
        cleaned = clean_pdf_text(extracted)
        for para in split_into_paragraphs(cleaned):
            results.append((page_idx, para))
    return results


def _extract_file_docling(file_path: str, converter) -> list[tuple[int, str]]:
    """Return list of `(page_no, chunk_text)` extracted via Docling with Markdown-aware chunking."""
    results: list[tuple[int, str]] = []
    conv_result = converter.convert(file_path)
    doc = conv_result.document
    if getattr(doc, "pages", None):
        for page_no in sorted(doc.pages.keys()):
            md = doc.export_to_markdown(page_no=page_no)
            for chunk in split_markdown_into_chunks(md):
                results.append((int(page_no), chunk))
    else:
        # Non-paginated formats (e.g., .docx, .xlsx)
        md = doc.export_to_markdown()
        for chunk in split_markdown_into_chunks(md):
            results.append((1, chunk))
    return results


def _load_parse_cache(cache_file: str) -> dict:
    if not os.path.exists(cache_file):
        return {}
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_parse_cache(cache_file: str, cache: dict):
    tmp_path = cache_file + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp_path, cache_file)


def generate_corpus_paragraphs(
    pdf_directory: str,
    backend: str = "auto",
    do_ocr: bool = False,
    use_cache: bool = True,
    cache_file: str = parse_cache_path,
):
    """
    Yield clean chunk records with `file_name`, `rel_path`, `category`, `page`, and `paragraph`.
    Uses incremental per-file caching so unchanged files are reused immediately.
    """
    if not os.path.exists(pdf_directory):
        print(f"Error: Directory {pdf_directory} does not exist.")
        return

    resolved_backend = _resolve_backend(backend)
    exts = DOCLING_SUPPORTED_EXTS if resolved_backend == "docling" else (".pdf",)
    active_files = iter_active_source_files(pdf_directory, extensions=exts)
    print(
        f"Found {len(active_files)} active manual(s) in {pdf_directory} "
        f"[backend={resolved_backend}, ocr={do_ocr}, cache={use_cache}]."
    )

    cache = _load_parse_cache(cache_file) if use_cache else {}
    converter = None
    cache_hits = 0
    newly_parsed = 0

    for filename, full_path in active_files:
        rel_path = os.path.relpath(full_path, pdf_directory).replace("\\", "/")
        category = format_category_from_path(pdf_directory, full_path)
        stat = os.stat(full_path)
        file_sig = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "backend": resolved_backend,
            "do_ocr": do_ocr,
        }

        cached_entry = cache.get(rel_path) if use_cache else None
        if (
            isinstance(cached_entry, dict)
            and cached_entry.get("size") == file_sig["size"]
            and cached_entry.get("mtime_ns") == file_sig["mtime_ns"]
            and cached_entry.get("backend") == file_sig["backend"]
            and cached_entry.get("do_ocr") == file_sig["do_ocr"]
        ):
            page_chunks = cached_entry.get("chunks", [])
            cache_hits += 1
        else:
            try:
                if resolved_backend == "docling":
                    if converter is None:
                        converter = _create_docling_converter(do_ocr=do_ocr)
                    page_chunks = _extract_file_docling(full_path, converter)
                else:
                    page_chunks = _extract_file_pypdf(full_path)
            except Exception as e:
                print(f"Error reading {rel_path} ({resolved_backend}): {e}")
                if resolved_backend == "docling" and filename.lower().endswith(".pdf"):
                    try:
                        print(f"  Falling back to pypdf for {rel_path}...")
                        page_chunks = _extract_file_pypdf(full_path)
                    except Exception as e2:
                        print(f"  pypdf fallback also failed for {rel_path}: {e2}")
                        continue
                else:
                    continue

            newly_parsed += 1
            if use_cache:
                cache[rel_path] = {**file_sig, "chunks": page_chunks}
                # Periodically flush cache so interrupted runs keep all completed files
                if newly_parsed % 10 == 0:
                    _save_parse_cache(cache_file, cache)

        for page_idx, para in page_chunks:
            yield {
                "file_name": filename,
                "rel_path": rel_path,
                "category": category,
                "page": int(page_idx),
                "paragraph": para,
            }

    if use_cache and newly_parsed > 0:
        _save_parse_cache(cache_file, cache)
    print(f"Extraction summary: {cache_hits} cached, {newly_parsed} newly parsed.")


def main():
    parser = argparse.ArgumentParser(
        description="Build Nukumi's search corpus from pdfFiles/ (Docling or pypdf fallback)."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "docling", "pypdf"],
        default="auto",
        help="Extraction backend: 'auto' uses docling if installed else pypdf (default: auto).",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR in Docling for scanned image-only PDFs (slower; off by default).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore .parse_cache.json and re-parse all files from scratch.",
    )
    args = parser.parse_args()

    print(f"Building search corpus from {pdf_dir}...")
    corpus_dataset = Dataset.from_generator(
        generate_corpus_paragraphs,
        gen_kwargs={
            "pdf_directory": pdf_dir,
            "backend": args.backend,
            "do_ocr": args.ocr,
            "use_cache": not args.no_cache,
        },
    )
    corpus_dataset.save_to_disk(corpus_output_dir)
    print(f"Search corpus ({len(corpus_dataset)} chunks) saved to {corpus_output_dir}")


if __name__ == "__main__":
    main()
