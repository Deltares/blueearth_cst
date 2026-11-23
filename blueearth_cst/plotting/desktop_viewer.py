"""Open catalogue tables with the desktop's registered file application."""

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urldefrag

from playwright.sync_api import Browser, BrowserType, Error, Page, sync_playwright

from blueearth_cst.plotting.viewer_io import confined


def _open_file(path: Path) -> None:
    """Pass an existing file to the operating system using its file association."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(
            ["open" if sys.platform == "darwin" else "xdg-open", str(path)]
        )


def _bind_tables(page: Page, output: Path, project: Path, sections: dict) -> None:
    """Grant this catalogue's main frame access to its own published tables."""
    catalogue = output.resolve().as_uri()
    tables = {}

    def collect(groups: list[dict]) -> None:
        for group in groups:
            for item in group.get("products", []):
                if item["kind"] == "table" and (href := item.get("href")):
                    path = confined(output.parent / unquote(href), project)
                    if path.suffix.lower() in {".csv", ".tsv"}:
                        tables[href] = path
            collect(group.get("groups", []))
            collect(group.get("runs", []))

    for groups in sections.values():
        collect(groups)

    def open_table(source: dict, href: str) -> None:
        if source["frame"] != page.main_frame or urldefrag(page.url).url != catalogue:
            raise ValueError("Open tables from the project catalogue.")
        path = tables.get(href)
        if path is None or path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("The selected table is unavailable.")
        _open_file(path)

    page.expose_binding("openCatalogueTable", open_table)


def _launch_browser(chromium: BrowserType) -> Browser:
    channels = ["msedge", "chrome"] if sys.platform == "win32" else ["chrome", "msedge"]
    for channel in [*channels, None]:
        try:
            return chromium.launch(
                channel=channel, headless=False, chromium_sandbox=True
            )
        except Error as error:
            last_error = error
    raise OSError(
        "Could not start a desktop browser. Open the saved HTML, or install Chrome, Edge or Playwright Chromium."
    ) from last_error


def open_catalogue(output: Path, project: Path, sections: dict) -> None:
    """Browse the local HTML and process table clicks until its window closes."""
    with sync_playwright() as runtime:
        browser = _launch_browser(runtime.chromium)
        page = None
        try:
            page = browser.new_page(no_viewport=True)
            _bind_tables(page, output, project, sections)
            page.goto(output.resolve().as_uri())
            page.wait_for_event("close", timeout=0)
        except Error as error:
            if page is None or (browser.is_connected() and not page.is_closed()):
                raise OSError(
                    "The catalogue browser could not display the page."
                ) from error
        finally:
            browser.close()
