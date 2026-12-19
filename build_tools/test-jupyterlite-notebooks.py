"""Run all notebooks in a built JupyterLite site using headless Chromium.

Each notebook is opened in JupyterLite, "Run All Cells" is triggered and the
run is considered:

- passed when every code cell has executed without an error output,
- failed on a cell error, an uncaught page error, a runner exception, or a
  timeout (in which case the executing cell and the kernel status are reported).

Kernel warnings (stderr outputs) and browser console warnings/errors are
collected and printed in the logs without failing the run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import traceback
from urllib.parse import urlsplit

from playwright.sync_api import Page, sync_playwright

MAX_SOURCE_CHARS = 400
MAX_OUTPUT_CHARS = 400


class _QuietHandler(SimpleHTTPRequestHandler):
    """HTTP handler serving the built JupyterLite site and optional extra notebooks."""

    extra_notebooks: dict[str, Path] = {}

    def log_message(self, format, *args):
        """Suppress per-request HTTP access logs."""
        pass

    def do_GET(self):
        """Serve extra notebooks and their contents index entries in memory."""
        path = urlsplit(self.path).path
        if self.extra_notebooks and path == "/api/contents/notebooks/all.json":
            self._serve_augmented_contents_index()
            return
        if self.extra_notebooks and path.startswith("/files/notebooks/"):
            name = path.removeprefix("/files/notebooks/")
            if name in self.extra_notebooks:
                self._serve_bytes(
                    self.extra_notebooks[name].read_bytes(),
                    "application/json",
                )
                return
        super().do_GET()

    def _serve_augmented_contents_index(self):
        """Return notebooks/all.json with entries appended for extra notebooks."""
        index_path = (
            Path(self.directory)
            / "api"
            / "contents"
            / "notebooks"
            / "all.json"
        )
        data = json.loads(index_path.read_text(encoding="utf-8"))
        existing = {entry["name"] for entry in data.get("content", [])}
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        for name, nb_path in sorted(self.extra_notebooks.items()):
            if name in existing:
                continue
            data["content"].append(
                {
                    "content": None,
                    "created": now,
                    "format": None,
                    "hash": None,
                    "hash_algorithm": None,
                    "last_modified": now,
                    "mimetype": None,
                    "name": name,
                    "path": f"notebooks/{name}",
                    "size": nb_path.stat().st_size,
                    "type": "notebook",
                    "writable": True,
                }
            )
        payload = json.dumps(data).encode("utf-8")
        self._serve_bytes(payload, "application/json")

    def _serve_bytes(self, payload: bytes, content_type: str):
        """Send an HTTP 200 response with the given raw payload and MIME type."""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@dataclass
class NotebookResult:
    """Execution outcome and collected diagnostics for a single notebook."""

    name: str
    ok: bool = False
    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    browser_messages: list[str] = field(default_factory=list)


def _start_server(
    output_dir: Path, extra_notebooks: dict[str, Path] | None = None
) -> tuple[ThreadingHTTPServer, int]:
    """Start a background HTTP server on an ephemeral localhost port."""

    class _Handler(_QuietHandler):
        pass

    _Handler.extra_notebooks = extra_notebooks or {}
    handler = partial(_Handler, directory=str(output_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# Inspects the notebook DOM. Returns whether the run is finished, the
# kernel-reported errors and warnings, and the cells that are still executing
# or queued (used for timeout diagnostics).
#
# Note: JupyterLab 4 virtualizes off-screen CodeMirror editors (`.cm-content`),
# so we do NOT filter cells by `.cm-content` presence. Instead we pass the
# expected count of non-empty code cells read from the `.ipynb` file on disk
# and check execution prompts across all `.jp-CodeCell` elements plus the
# kernel idle status.
_CHECK_CELLS_JS = r"""(expectedCells) => {
    const root = document.querySelector('.jp-Notebook') || document;
    const allCells = Array.from(root.querySelectorAll('.jp-Cell'));

    const isTraceback = (text) =>
        /^-{10,}\n/.test(text) ||
        /Traceback \(most recent call last\)/.test(text) ||
        /^\s*Cell In\[\d+\], line \d+/m.test(text);

    const errors = Array.from(
        document.querySelectorAll('[data-mime-type="application/vnd.jupyter.error"]')
    ).map(el => el.innerText.trim()).filter(Boolean);

    // JupyterLab 4 renders both stderr warnings and Python error tracebacks
    // with data-mime-type="application/vnd.jupyter.stderr", so classify
    // traceback outputs as errors rather than warnings.
    const warnings = [];
    document.querySelectorAll('[data-mime-type="application/vnd.jupyter.stderr"]').forEach(el => {
        const text = el.innerText.trim();
        if (!text) {
            return;
        }
        if (isTraceback(text)) {
            errors.push(text);
        } else {
            warnings.push(text);
        }
    });

    let codeCells = 0;
    let executed = 0;
    const running = [];
    allCells.forEach((cell, index) => {
        if (!cell.classList.contains('jp-CodeCell')) {
            return;
        }
        codeCells += 1;
        const prompt = (cell.querySelector('.jp-InputArea-prompt')?.textContent || '').trim();
        const source = (cell.querySelector('.cm-content')?.innerText || '').trim();
        const output = (cell.querySelector('.jp-OutputArea')?.innerText || '').trim();
        if (prompt === '[*]:') {
            running.push({
                index,
                source: source || '(editor not rendered in viewport)',
                output,
            });
        }
        if (/^\[\d+\]:$/.test(prompt)) {
            executed += 1;
        }
    });

    const kernelStatus =
        document.querySelector('[data-status]')?.getAttribute('data-status') ?? null;
    const total = expectedCells > 0 ? expectedCells : codeCells;

    // An error output stops Jupyter from executing the following cells.
    // Otherwise require all expected code cells to have executed AND the
    // kernel to be back to idle.
    const done = codeCells > 0 && running.length === 0 && (
        errors.length > 0 ||
        (total > 0 && executed >= total && kernelStatus === 'idle')
    );

    return {
        done,
        errors,
        warnings,
        total,
        executed,
        running,
        kernelStatus,
    };
}"""


def _count_non_empty_code_cells(notebook_path: Path) -> int:
    """Return the number of non-empty code cells in an ``.ipynb`` file."""
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    count = 0
    for cell in data.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if source.strip():
            count += 1
    return count


def _truncate(text: str, limit: int) -> str:
    """Strip whitespace and truncate text to at most ``limit`` characters."""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + " [...]"


def _indent(text: str, prefix: str = "    ") -> str:
    """Prefix every line of ``text`` with ``prefix``."""
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def _collect_browser_messages(page: Page, result: NotebookResult) -> None:
    """Record browser console warnings/errors and uncaught page exceptions.

    These are only displayed in the error summary when a notebook fails or
    times out, so unrelated frontend noise does not clutter passing runs.
    """

    def on_console(msg):
        if msg.type in ("warning", "error"):
            result.browser_messages.append(
                f"[browser console {msg.type}] {msg.text}"
            )

    def on_page_error(exc):
        result.browser_messages.append(f"[uncaught page error] {exc}")

    page.on("console", on_console)
    page.on("pageerror", on_page_error)


def _format_timeout(timeout: float, state: dict | None) -> str:
    """Format a diagnostic message showing the executing and queued cells on timeout."""
    lines = [f"Timed out after {timeout:.0f}s."]
    if state is None:
        return lines[0]

    lines.append(f"Kernel status: {state['kernelStatus']}")
    lines.append(f"Code cells executed: {state['executed']}/{state['total']}")

    running = state["running"]
    if running:
        current, queued = running[0], running[1:]
        lines.append(f"Executing cell (notebook index {current['index']}):")
        lines.append(_indent(_truncate(current["source"], MAX_SOURCE_CHARS)))
        if current["output"]:
            lines.append("Output so far:")
            lines.append(
                _indent(_truncate(current["output"], MAX_OUTPUT_CHARS))
            )
        if queued:
            indices = ", ".join(str(cell["index"]) for cell in queued)
            lines.append(f"Queued cells (notebook indices): {indices}")
    return "\n".join(lines)


def _run_notebook(
    port: int, notebook_name: str, expected_cells: int, timeout: float
) -> NotebookResult:
    """Open ``notebook_name`` in headless Chromium, run all cells, and collect results."""
    start = time.monotonic()
    result = NotebookResult(name=notebook_name)
    url = f"http://127.0.0.1:{port}/notebooks/index.html?path=notebooks/{notebook_name}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_context().new_page()
                page.set_default_timeout(timeout * 1000)
                _collect_browser_messages(page, result)

                page.goto(url, wait_until="domcontentloaded")
                # Wait for the notebook cells to render
                page.wait_for_selector(".jp-CodeCell", timeout=timeout * 1000)
                # Wait for the Run menu to be ready and trigger Run All Cells
                run_menu = page.locator(
                    ".lm-MenuBar-itemLabel", has_text="Run"
                ).first
                run_menu.wait_for(state="visible", timeout=timeout * 1000)

                # Wait for the kernel to finish initializing, then let the
                # JupyterLite session/WebSocket settle briefly before running.
                page.wait_for_function(
                    """() => document.querySelector('[data-status="idle"]') !== null""",
                    timeout=timeout * 1000,
                )
                time.sleep(1.0)

                run_menu.click()
                page.locator(
                    ".lm-Menu-itemLabel", has_text="Run All Cells"
                ).first.click()

                # Poll until all non-empty code cells have finished or an error appears
                deadline = start + timeout
                state = None
                while time.monotonic() < deadline:
                    state = page.evaluate(_CHECK_CELLS_JS, expected_cells)
                    if state["done"]:
                        break
                    time.sleep(0.5)
                else:
                    result.errors.append(_format_timeout(timeout, state))
                    state = None

                if state is not None:
                    result.warnings.extend(state["warnings"])
                    result.errors.extend(state["errors"])
                    result.ok = not result.errors
            finally:
                browser.close()
    except Exception:
        result.errors.append(
            f"[runner exception]\n{_indent(traceback.format_exc())}"
        )
    finally:
        result.elapsed = time.monotonic() - start
    return result


def _run_notebook_with_retries(
    port: int,
    notebook_name: str,
    expected_cells: int,
    timeout: float,
    retries: int,
) -> NotebookResult:
    """Run ``notebook_name``, retrying up to ``retries`` times on failure."""
    total_attempts = retries + 1
    for attempt in range(1, total_attempts + 1):
        result = _run_notebook(port, notebook_name, expected_cells, timeout)
        if result.ok or attempt == total_attempts:
            return result
        print(
            f"[RETRY] {notebook_name} failed on attempt "
            f"{attempt}/{total_attempts} ({result.elapsed:.1f}s), retrying...",
            flush=True,
        )
    return result


def _print_result(result: NotebookResult) -> None:
    """Print the PASS/FAIL status line and any kernel warnings for a notebook."""
    status = "PASS" if result.ok else "FAIL"
    warn_suffix = (
        f" ({len(result.warnings)} warning(s))" if result.warnings else ""
    )
    print(
        f"[{status}] {result.name} ({result.elapsed:.1f}s){warn_suffix}",
        flush=True,
    )
    for warning in result.warnings:
        print(
            f"  [WARN] {result.name}:\n{_indent(warning, '    ')}", flush=True
        )


def main() -> int:
    """Parse CLI arguments, execute selected notebooks in parallel, and report results."""
    parser = argparse.ArgumentParser(
        description="Execute JupyterLite notebooks in headless Chromium."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("jupyterlite/_output"),
        help="Path to the built JupyterLite _output directory.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-notebook timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel headless browser workers (default: 2).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Number of retries per notebook on failure or timeout (default: 1).",
    )
    parser.add_argument(
        "--extra-notebooks-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory of additional .ipynb files (e.g. wrap-up quiz "
            "solutions) to serve alongside the built JupyterLite site without "
            "modifying --output-dir."
        ),
    )
    parser.add_argument(
        "--only-extra",
        action="store_true",
        help="Only run notebooks from --extra-notebooks-dir.",
    )
    parser.add_argument(
        "notebooks",
        nargs="*",
        help=(
            "Optional notebook filenames (or stems) to test. Defaults to all "
            "notebooks except exercise (_ex_) notebooks."
        ),
    )
    args = parser.parse_args()

    notebooks_dir = args.output_dir / "files" / "notebooks"
    if not notebooks_dir.is_dir():
        print(
            f"Error: {notebooks_dir} does not exist. Run 'make jupyterlite' first.",
            file=sys.stderr,
        )
        return 1

    extra_notebooks: dict[str, Path] = {}
    if args.extra_notebooks_dir is not None:
        if not args.extra_notebooks_dir.is_dir():
            print(
                f"Error: {args.extra_notebooks_dir} does not exist.",
                file=sys.stderr,
            )
            return 1
        extra_notebooks = {
            p.name: p for p in sorted(args.extra_notebooks_dir.glob("*.ipynb"))
        }

    if args.only_extra:
        all_notebooks = sorted(extra_notebooks)
    else:
        all_notebooks = sorted(
            {p.name for p in notebooks_dir.glob("*.ipynb")}
            | set(extra_notebooks)
        )

    if args.notebooks:
        requested = {
            n if n.endswith(".ipynb") else f"{n}.ipynb" for n in args.notebooks
        }
        notebooks = [n for n in all_notebooks if n in requested]
        missing = requested - set(notebooks)
        if missing:
            print(
                f"Error: notebooks not found: {', '.join(sorted(missing))}",
                file=sys.stderr,
            )
            return 1
    else:
        notebooks = [n for n in all_notebooks if "_ex_" not in n]

    if not notebooks:
        print("No notebooks to test.")
        return 0

    server, port = _start_server(
        args.output_dir, extra_notebooks=extra_notebooks
    )
    print(
        f"Testing {len(notebooks)} notebook(s) on http://127.0.0.1:{port} "
        f"with {args.workers} worker(s)..."
    )

    notebook_paths = {
        nb: extra_notebooks.get(nb, notebooks_dir / nb) for nb in notebooks
    }
    expected_cells = {
        nb: _count_non_empty_code_cells(path)
        for nb, path in notebook_paths.items()
    }

    failures: list[NotebookResult] = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    _run_notebook_with_retries,
                    port,
                    nb,
                    expected_cells[nb],
                    args.timeout,
                    args.retries,
                )
                for nb in notebooks
            ]
            for future in as_completed(futures):
                result = future.result()
                _print_result(result)
                if not result.ok:
                    failures.append(result)
    finally:
        server.shutdown()

    if failures:
        print(
            f"\n{len(failures)}/{len(notebooks)} notebook(s) failed:",
            file=sys.stderr,
        )
        for result in sorted(failures, key=lambda r: r.name):
            sections = list(result.errors)
            if result.browser_messages:
                unique_msgs = list(dict.fromkeys(result.browser_messages))
                sections.append(
                    "Browser console / page errors:\n"
                    + _indent("\n".join(unique_msgs))
                )
            error_text = "\n---\n".join(sections)
            print(
                f"\n=== {result.name} ({result.elapsed:.1f}s) ===\n{error_text}",
                file=sys.stderr,
            )
        return 1

    print(f"\nAll {len(notebooks)} notebook(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
