#!/usr/bin/env python3
"""Export the Reveal.js slide deck (from triton_presentation.ipynb) to widescreen 16:9 PDF via CDP.

Zero external Python dependencies (uses stdlib + local google-chrome/chromium).
Waits deterministically for Reveal.js (`pdf-ready`) and all images before calling
CDP `Page.printToPDF`, avoiding headless `--virtual-time-budget` race conditions.

Usage:
    python3 scripts/export_pdf.py
    python3 scripts/export_pdf.py --with-notes
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import html
import http.server
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_chrome() -> str:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        path = shutil.which(candidate)
        if path:
            return path
    raise RuntimeError(
        "No Chrome/Chromium binary found on PATH. "
        "Install google-chrome or chromium, or open slides/?print-pdf in a browser."
    )


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class SimpleCDPClient:
    """Minimal RFC-6455 WebSocket client for Chrome DevTools Protocol (stdlib only)."""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        m = re.match(r"^ws://([^:/]+):(\d+)(/.*)$", ws_url)
        if not m:
            raise ValueError(f"Unsupported WebSocket URL: {ws_url}")
        host, port_s, path = m.groups()
        self._sock = socket.create_connection((host, int(port_s)), timeout=timeout)
        self._buf = bytearray()
        self._msg_id = 0

        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port_s}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed")
            resp += chunk
        header, rest = resp.split(b"\r\n\r\n", 1)
        if b"101 " not in header.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket upgrade rejected: {header!r}")
        self._buf.extend(rest)

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise RuntimeError("WebSocket closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> dict:
        chunks = bytearray()
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x8:
                raise RuntimeError("WebSocket closed by Chrome")
            if opcode == 0x9:  # ping -> pong
                continue
            chunks.extend(data)
            if fin:
                return json.loads(chunks.decode("utf-8"))

    def call(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        req_id = self._msg_id
        self._send_text(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_message()
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def render_pdf_cdp(
    chrome: str,
    url: str,
    out_path: Path,
    ready_expr: str,
    timeout_s: float = 30.0,
) -> None:
    """Launch headless Chrome with CDP, wait until ready_expr is truthy, then print to PDF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cdp_port = _find_free_port()

    with tempfile.TemporaryDirectory(prefix="chrome-cdp-", ignore_cleanup_errors=True) as profile_dir:
        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                "--no-first-run",
                f"--user-data-dir={profile_dir}",
                f"--remote-debugging-port={cdp_port}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ws_url = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as r:
                        targets = json.loads(r.read().decode())
                    pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                    if pages:
                        ws_url = pages[0]["webSocketDebuggerUrl"]
                        break
                except Exception:
                    time.sleep(0.15)
            if not ws_url:
                raise RuntimeError("Timed out waiting for Chrome DevTools endpoint")

            cdp = SimpleCDPClient(ws_url, timeout=timeout_s)
            try:
                cdp.call("Page.enable")
                cdp.call("Runtime.enable")
                cdp.call("Page.navigate", {"url": url})

                wait_deadline = time.monotonic() + timeout_s
                ready = False
                while time.monotonic() < wait_deadline:
                    res = cdp.call(
                        "Runtime.evaluate",
                        {"expression": ready_expr, "returnByValue": True},
                    )
                    if res.get("result", {}).get("value") is True:
                        ready = True
                        break
                    time.sleep(0.25)
                if not ready:
                    raise RuntimeError(f"Timed out waiting for page readiness on {url}")

                # Brief settle for fonts/KaTeX layout
                time.sleep(0.6)
                pdf_res = cdp.call(
                    "Page.printToPDF",
                    {
                        "printBackground": True,
                        "preferCSSPageSize": True,
                        "displayHeaderFooter": False,
                        "marginTop": 0,
                        "marginBottom": 0,
                        "marginLeft": 0,
                        "marginRight": 0,
                    },
                )
                out_path.write_bytes(base64.b64decode(pdf_res["data"]))
            finally:
                cdp.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _format_inline_md(text: str) -> str:
    """Format inline markdown (**bold**, *italic*, `code`) safely on escaped HTML text."""
    escaped = html.escape(text)
    code_spans: list[str] = []

    def _save_code(match: re.Match[str]) -> str:
        code_spans.append(f"<code>{match.group(1)}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    escaped = re.sub(r"`([^`]+)`", _save_code, escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    for idx, span in enumerate(code_spans):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", span)
    return escaped


def _notes_md_to_html(notes: str) -> str:
    """Convert speaker note markdown (paragraphs, bullet lists, and indented sub-bullets) into HTML."""
    blocks: list[str] = []
    para_lines: list[str] = []
    list_items: list[tuple[str, list[str]]] = []

    def _flush_para() -> None:
        if para_lines:
            joined = "<br/>".join(_format_inline_md(line) for line in para_lines)
            blocks.append(f"<p>{joined}</p>")
            para_lines.clear()

    def _flush_list() -> None:
        if list_items:
            parts: list[str] = []
            for main_text, sub_items in list_items:
                sub_html = ""
                if sub_items:
                    sub_lis = "".join(f"<li>{_format_inline_md(s)}</li>" for s in sub_items)
                    sub_html = f'<ul class="sub-list">{sub_lis}</ul>'
                parts.append(f"<li>{_format_inline_md(main_text)}{sub_html}</li>")
            blocks.append(f"<ul>{''.join(parts)}</ul>")
            list_items.clear()

    for raw_line in notes.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_para()
            _flush_list()
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        bullet_match = re.match(r"^[-*]\s+(.+)$", line)
        num_match = re.match(r"^\d+\.\s+(.+)$", line)
        if indent >= 2 and bullet_match and list_items:
            list_items[-1][1].append(bullet_match.group(1))
        elif bullet_match:
            _flush_para()
            list_items.append((bullet_match.group(1), []))
        elif num_match:
            _flush_para()
            list_items.append((num_match.group(1), []))
        else:
            _flush_list()
            para_lines.append(line)

    _flush_para()
    _flush_list()
    return "".join(blocks)


def load_notebook_slides(notebook_path: Path) -> list[tuple[str, str]]:
    """Return [(slide_body_md, notes_md), ...] from a Jupyter notebook's slideshow metadata."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    slides: list[dict[str, list[str]]] = []

    for cell in nb.get("cells", []):
        slide_type = cell.get("metadata", {}).get("slideshow", {}).get("slide_type", "")
        if slide_type == "skip":
            continue
        raw_src = cell.get("source", "")
        src = ("".join(raw_src) if isinstance(raw_src, list) else str(raw_src)).strip()
        if not src:
            continue
        if slide_type == "notes":
            if slides:
                slides[-1]["notes"].append(src)
            continue
        if cell.get("cell_type") == "code":
            src = f"```python\n{src}\n```"
        if slide_type in ("slide", "subslide") or not slides:
            slides.append({"body": [src], "notes": []})
        else:
            slides[-1]["body"].append(src)

    return [("\n\n".join(s["body"]), "\n\n".join(s["notes"])) for s in slides]


def build_speaker_notes_html(notebook_path: Path) -> str:
    """Extract slide titles and notes cells from triton_presentation.ipynb into a printable HTML sheet."""
    slides = load_notebook_slides(notebook_path)

    cards = []
    for idx, (body, raw_notes) in enumerate(slides, start=1):
        notes = raw_notes.strip() if raw_notes.strip() else "(No speaker notes for this slide.)"

        title_match = re.search(r"^#{1,3}\s+(.+)$", body, flags=re.MULTILINE)
        title = title_match.group(1).strip() if title_match else f"Slide {idx}"
        title = re.sub(r"`([^`]+)`", r"\1", title)
        title = html.unescape(title)

        notes_html = _notes_md_to_html(notes)
        cards.append(
            f"""
            <article class="card">
              <header><span class="num">Slide {idx:02d}</span><h2>{html.escape(title)}</h2></header>
              <div class="notes">{notes_html}</div>
            </article>
            """
        )

    # Reuse the deck palette so slides and notes share one set of colors.
    css_path = ROOT / "slides" / "custom.css"
    root_match = re.search(
        r":root\s*\{[^}]*\}", css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    )
    deck_tokens = root_match.group(0) if root_match else ""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>OpenAI Triton — Speaker Notes</title>
  <style>
    {deck_tokens}
    @page {{ size: A4; margin: 14mm; }}
    html, body {{ background: var(--deck-bg, #ffffff); }}
    body {{
      font-family: var(--r-main-font, "Inter", "Segoe UI", system-ui, -apple-system, sans-serif);
      color: var(--deck-text, #111827);
      font-size: 10.2pt;
      line-height: 1.45;
      margin: 0;
    }}
    h1 {{ font-size: 18pt; margin: 0 0 4px; color: var(--deck-accent, #1e3a8a); }}
    .sub {{ color: var(--deck-muted, #374151); font-size: 9.5pt; margin-bottom: 16px; }}
    .card {{
      border: 1px solid var(--deck-rule, #d1d5db);
      border-left: 4px solid var(--deck-accent, #1e3a8a);
      border-radius: 6px;
      padding: 10px 14px;
      margin-bottom: 12px;
      break-inside: avoid;
    }}
    .card header {{ display: flex; align-items: baseline; gap: 10px; margin-bottom: 6px; }}
    .num {{
      background: var(--deck-accent-soft, #e8edf7);
      color: var(--deck-accent, #1e3a8a);
      font-weight: 700;
      font-size: 8.5pt;
      padding: 2px 7px;
      border-radius: 4px;
      white-space: nowrap;
    }}
    h2 {{ font-size: 11.2pt; margin: 0; color: var(--deck-text, #111827); }}
    p {{ margin: 0 0 6px; }}
    p:last-child {{ margin-bottom: 0; }}
    ul {{ margin: 2px 0 6px 16px; padding: 0; }}
    ul:last-child {{ margin-bottom: 0; }}
    ul.sub-list {{ margin: 3px 0 3px 16px; list-style-type: circle; }}
    li {{ margin-bottom: 3px; }}
    code {{
      font-family: var(--r-code-font, ui-monospace, monospace);
      color: var(--deck-code-text, #111827);
      background: var(--deck-code-bg, #f3f4f6);
      padding: 1px 4px;
      border-radius: 3px;
      font-size: 8.8pt;
    }}
  </style>
</head>
<body>
  <h1>OpenAI Triton — Speaker Notes</h1>
  <div class="sub">Companion guide to <code>triton_presentation.pdf</code> ({len(slides)} slides)</div>
  {''.join(cards)}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Reveal.js slides to PDF.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "triton_presentation.pdf",
        help="Output PDF path for clean slides (default: triton_presentation.pdf)",
    )
    parser.add_argument(
        "--notes-out",
        type=Path,
        default=ROOT / "triton_speaker_notes.pdf",
        help="Output PDF path when --with-notes is set (default: triton_speaker_notes.pdf)",
    )
    parser.add_argument(
        "--with-notes",
        action="store_true",
        help="Also export a compact companion PDF containing all speaker notes",
    )
    args = parser.parse_args()

    chrome = find_chrome()
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        slides_url = f"http://127.0.0.1:{port}/slides/?print-pdf"
        slides_ready_js = (
            "Boolean("
            "window.Reveal && Reveal.isReady() && "
            "document.querySelectorAll('.pdf-page').length >= 5 && "
            "Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)"
            ")"
        )
        print(f"Rendering clean slides -> {args.out}")
        render_pdf_cdp(chrome, slides_url, args.out.resolve(), slides_ready_js)
        print(f"  Saved {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")

        if args.with_notes:
            notes_html = build_speaker_notes_html(ROOT / "triton_presentation.ipynb")
            with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
                tmp.write(notes_html)
                tmp_path = Path(tmp.name)
            try:
                print(f"Rendering speaker notes -> {args.notes_out}")
                render_pdf_cdp(
                    chrome,
                    tmp_path.as_uri(),
                    args.notes_out.resolve(),
                    "document.readyState === 'complete' && document.querySelectorAll('.card').length >= 5",
                )
                print(f"  Saved {args.notes_out} ({args.notes_out.stat().st_size / 1024:.1f} KB)")
            finally:
                tmp_path.unlink(missing_ok=True)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
