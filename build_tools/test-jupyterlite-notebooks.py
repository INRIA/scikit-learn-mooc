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
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time
import traceback

from playwright.sync_api import Page, sync_playwright

MAX_SOURCE_CHARS = 400
MAX_OUTPUT_CHARS = 400


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


@dataclass
class NotebookResult:
    name: str
    ok: bool = False
    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    browser_messages: list[str] = field(default_factory=list)


def _start_server(output_dir: Path) -> tuple[ThreadingHTTPServer, int]:
    handler = partial(_QuietHandler, directory=str(output_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# Inspects the notebook DOM. Returns whether the run is finished, the
# kernel-reported errors and warnings, and the cells that are still executing
# or queued (used for timeout diagnostics).
_CHECK_CELLS_JS = r"""() => {
    const root = document.querySelector('.jp-Notebook') || document;
    const allCells = Array.from(root.querySelectorAll('.jp-Cell'));

    const errors = Array.from(
        document.querySelectorAll('[data-mime-type="application/vnd.jupyter.error"]')
    ).map(el => el.innerText.trim()).filter(Boolean);

    const warnings = Array.from(
        document.querySelectorAll('[data-mime-type="application/vnd.jupyter.stderr"]')
    ).map(el => el.innerText.trim()).filter(Boolean);

    let codeCells = 0;
    let nonEmpty = 0;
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
            running.push({ index, source, output });
        }
        if (source.length > 0) {
            nonEmpty += 1;
            if (/^\[\d+\]:$/.test(prompt)) {
                executed += 1;
            }
        }
    });

    // An error output stops Jupyter from executing the following cells.
    const done = codeCells > 0 && running.length === 0 &&
        (errors.length > 0 || (nonEmpty > 0 && executed >= nonEmpty));

    return {
        done,
        errors,
        warnings,
        total: nonEmpty,
        executed,
        running,
        kernelStatus: document.querySelector('[data-status]')?.getAttribute('data-status') ?? null,
    };
}"""


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + " [...]"


def _indent(text: str, prefix: str = "    ") -> str:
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
    port: int, notebook_name: str, timeout: float
) -> NotebookResult:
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

                # Wait for the kernel to finish initializing
                page.wait_for_function(
                    """() => document.querySelector('[data-status="idle"]') !== null""",
                    timeout=timeout * 1000,
                )

                run_menu.click()
                page.locator(
                    ".lm-Menu-itemLabel", has_text="Run All Cells"
                ).first.click()

                # Poll until all non-empty code cells have finished or an error appears
                deadline = start + timeout
                state = None
                while time.monotonic() < deadline:
                    state = page.evaluate(_CHECK_CELLS_JS)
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


def _print_result(result: NotebookResult) -> None:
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
        default=4,
        help="Number of parallel headless browser workers (default: 4).",
    )
    parser.add_argument(
        "notebooks",
        nargs="*",
        help="Optional notebook filenames (or stems) to test. Defaults to all notebooks.",
    )
    args = parser.parse_args()

    notebooks_dir = args.output_dir / "files" / "notebooks"
    if not notebooks_dir.is_dir():
        print(
            f"Error: {notebooks_dir} does not exist. Run 'make jupyterlite' first.",
            file=sys.stderr,
        )
        return 1

    all_notebooks = sorted(p.name for p in notebooks_dir.glob("*.ipynb"))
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
        notebooks = all_notebooks

    server, port = _start_server(args.output_dir)
    print(
        f"Testing {len(notebooks)} notebook(s) on http://127.0.0.1:{port} "
        f"with {args.workers} worker(s)..."
    )

    failures: list[NotebookResult] = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_run_notebook, port, nb, args.timeout)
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
