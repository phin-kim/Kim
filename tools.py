import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pygetwindow as gw
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from dotenv import load_dotenv
from send2trash import send2trash

HOME = Path.home()  # grabs windows user folder
KIMBOT_DIR = Path(__file__).parent.resolve()
# maps friendly spoken aliases to the full resolved paths
ALLOWED_ROOTS: dict[str, Path] = {
    "desktop": (HOME / "Desktop").resolve(),
    "documents": (HOME / "Documents").resolve(),
    "downloads": (HOME / "Downloads").resolve(),
}
# whitelist of plain text extensions kim can read and write
ALLOWED_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".log",
    ".ini",
    ".yaml",
    ".yml",
}
# caps tool output length so a giant folder or file doesn't overflow ollama's window
# MAX_LIST_ITEMS = 40

# A tuple is an ordered, immutable sequence wrapped in parentheses—e.g. ("Visual Studio Code", "VS Code"). Once created, you cannot append, remove, or overwrite items by index

MAX_READ_CHARS = 4000
_START_APPS_CACHE: list[tuple[str, str]] | None = None  # caches start aps once per run
# safely convert string booleans "false,"true" emitted by small llms


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", 1, "yes"}


def _resolve_safe_path(raw_path: str) -> Path:
    cleaned = raw_path.strip().strip("\"'")

    if not cleaned:
        raise ValueError("Path cannot be empty")

    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]

    if parts and parts[0].lower() in ALLOWED_ROOTS:
        root = ALLOWED_ROOTS[parts[0].lower()]
        candidate = root.joinpath(*parts[1:]).resolve()

    else:
        path = Path(cleaned).expanduser()
        # replaces a leading ~ (or ~user) with the user's real home directory—so ~/Downloads/a.txt becomes C:\Users\User\Downloads\a.txt instead of looking for a literal folder named ~
        if not path.is_absolute():
            path = ALLOWED_ROOTS["downloads"] / path

        candidate = path.resolve()

    if not any(candidate.is_relative_to(root) for root in ALLOWED_ROOTS.values()):
        allowed_names = ", ".join(name.title() for name in ALLOWED_ROOTS)

        raise ValueError(f"Access denied.Allowed folders are :{allowed_names}")
    return candidate


def _check_text_file(path: Path) -> None:
    if path.name.lower().startswith(".env"):
        raise ValueError("Access to .env files is blocked for safety ")
    if path.suffix.lower() not in ALLOWED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported text file type: {path.suffix or '(none)'}."
        )  # ✅


# list installed desktop and microsoft store apps once
def _get_start_apps() -> list[tuple[str, str]]:
    global _START_APPS_CACHE
    if _START_APPS_CACHE is not None:
        return _START_APPS_CACHE
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                    "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"
                ),
            ],
            capture_output=True,
            encoding="utf-8-sig",
            errors="replace",
            timeout=25,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            print(
                f"[tools] Get-StartApps failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
            return []
        # A classic PowerShell quirk: if only 1 app matches, ConvertTo-Json outputs a single object {...} instead of a 1-item array [{...}], which is why we normalize it with entries = [raw] if isinstance(raw, dict) else...
        raw = json.loads(proc.stdout)
        entries = (
            [raw] if isinstance(raw, dict) else raw if isinstance(raw, list) else []
        )
        parsed: list[tuple[str, str]] = []
        for entry in entries:
            if isinstance(entry, dict):
                name = str(entry.get("Name", "")).strip()

                app_id = str(entry.get("AppID", "")).strip()

                if name and app_id:
                    parsed.append(name, app_id)

        _START_APPS_CACHE = parsed
        return parsed
    except Exception:
        return []


# find matching appId from cached GetStartApps entries(exact mach first)
def _find_start_app_id(targets: tuple[str, ...]) -> str | None:
    apps = _get_start_apps()
    normalized = tuple(t.lower() for t in targets)
    for name, app_id in apps:
        if name.lower() in normalized:
            return app_id
    for name, app_id in apps:
        low = name.lower()
        if any(low.startswith(f"{t} ") or low.startswith(f"{t}-") for t in normalized):
            return app_id
    return None


# return the first path candidate that exists as an actual file
def _first_existing_file(candidates: list[Path | str | None]) -> str | None:
    for item in candidates:
        if not item:
            continue
        path = Path(item)
        if path.is_file():
            return str(path)
    return None


# launcehs via direct .exe file path first then falls back to shell:appFolder or appid
# So exe_candidates always beats fallback_app_id, and fallback_app_id always beats PowerShell Get-StartApps.
def _launch_exe_or_start_app(
    label: str,
    exe_candidates: list[Path | str | None],
    start_app_names: tuple[str, ...],
    fallback_app_id: str | None = None,
) -> str:
    exe = _first_existing_file(exe_candidates)
    if exe:
        subprocess.Popen([exe], shell=False)
        return f"Opened {label}"
    if fallback_app_id:
        subprocess.Popen(
            ["explorer.exe", f"shell:appsFolder\\{fallback_app_id}"], shell=False
        )
        return f"Opened {label}."
    app_id = _find_start_app_id(start_app_names)
    if app_id:
        subprocess.Popen(["explorer.exe", f"shell:appsFolder\\{app_id}"], shell=False)
        return f"Opened {label}"
    return f"Could not find {label} installed on this PC"


def _find_app_command(app_name: str) -> list[str] | None:
    key = app_name.strip().lower().removesuffix(".exe")
    if key in {"notepad", "note"}:
        return ["notepad.exe"]
    if key in {"calculator", "calc"}:
        return ["calc.exe"]
    if key in {"explorer", "file explorer", "files"}:
        return ["explorer.exe"]
    if key in {"vscode", "vs code", "code"}:
        exe = shutil.which("code")
        return [exe] if exe else None
    if key in {"chrome", "google chrome"}:
        candidates = [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
            HOME / r"AppData\Local\Google\Chrome\Application\chrome.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return [str(candidate)]
    return None


def list_folder(path: str = "desktop") -> str:
    target = _resolve_safe_path(path)
    if not target.exists():
        return f"Folder not found: {target}"
    if not target.is_dir():
        return f"Not a folder: {target}"

    entries = list(target.iterdir())
    if not entries:
        return f"{target} is empty."

    dirs = sorted((p.name for p in entries if p.is_dir()), key=str.lower)
    files = sorted((p.name for p in entries if not p.is_dir()), key=str.lower)

    preview_limit = 10
    dir_list = ", ".join(dirs[:preview_limit]) or "none"
    file_list = ", ".join(files[:preview_limit]) or "none"
    extra_dirs = (
        f" (and {len(dirs) - preview_limit} more)" if len(dirs) > preview_limit else ""
    )
    extra_files = (
        f" (and {len(files) - preview_limit} more)"
        if len(files) > preview_limit
        else ""
    )

    return (
        f"{target} has {len(dirs)} folders and {len(files)} files ({len(entries)} total). "
        f"Folders: {dir_list}{extra_dirs}. "
        f"Files: {file_list}{extra_files}."
    )


def create_folder(path: str) -> str:
    target = _resolve_safe_path(path)
    target.mkdir(parents=True, exist_ok=True)
    return f"Folder ready: {target}"


def create_text_file(path: str, content: str = "", overwrite: bool = False) -> str:
    target = _resolve_safe_path(path)
    _check_text_file(target)

    if target.exists() and not _to_bool(overwrite):
        return f"File already exists: {target}.Ask Before overwriting"

    target.parent.mkdir(parents=True, exist_ok=True)

    target.write_text(content, encoding="utf-8")

    return f"Saved text file :{target}"


def read_text_file(path: str) -> str:
    target = _resolve_safe_path(path)
    _check_text_file(target)
    if not target.exists() or not target.is_file():
        return f"File not found :{target}"
    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + "\n...[truncated]"
    return text or f"{target.name} is empty"


def move_or_rename(source: str, destination: str) -> str:
    src = _resolve_safe_path(source)
    dst = _resolve_safe_path(destination)
    if not src.exists():
        return f"Source not found:{src}"
    if src in ALLOWED_ROOTS.values():
        return "Cannot move or rename a root user folder"
    if src.is_relative_to(KIMBOT_DIR) or KIMBOT_DIR.is_relative_to(src):
        return "Refused to move or rename kimbot project files"
    if dst.exists() and dst.is_dir():
        dst = dst / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return f"Destination already exists:{dst}"
    shutil.move(str(src), str(dst))
    return f"Moved {src.name} to {dst}"


# Always sends to recycle bin require confirm=True for folder or desktop/Documents
def trash_item(path: str, confirm: bool = False) -> str:
    target = _resolve_safe_path(path)
    if not target.exists():
        return f"Item not found:{target}"

    if target.name.lower().startswith(".env"):
        return "Refused to delete .env files"

    if target in ALLOWED_ROOTS.values():
        return "Refused to delete a root user folder"

    if target.is_relative_to(KIMBOT_DIR) or KIMBOT_DIR.is_relative_to(target):
        return "Refused to delete Kim bot project files"
    # if file is in downloads delete directly otherwise pass by master
    in_downloads = target.is_relative_to(ALLOWED_ROOTS["downloads"])
    if (target.is_dir() or not in_downloads) and not _to_bool(confirm):
        kind = "folder" if target.is_dir() else "item"
        return (
            f"Confirmation required before moving {kind} '{target.name}' "
            f"in {target.parent.name} to the Recycle Bin. Ask Phin to confirm, "
            "then call trash_item again with confirm=true."
        )

    send2trash(str(target))
    return f"Moved to recycle bin: {target}"


def open_app(app_name: str) -> str:
    key = " ".join(app_name.strip().lower().removesuffix(".exe").split())

    if key in {"notepad", "note"}:
        subprocess.Popen(["notepad.exe"], shell=False)
        return "Opened Notepad."

    if key in {"calculator", "calc"}:
        subprocess.Popen(["calc.exe"], shell=False)
        return "Opened Calculator."

    if key in {"explorer", "file explorer", "files"}:
        subprocess.Popen(["explorer.exe"], shell=False)
        return "Opened File Explorer."

    if key in {"vscode", "vs code", "code", "visual studio code"}:
        return _launch_exe_or_start_app(
            "VS Code",
            [
                shutil.which("code"),
                HOME / r"AppData\Local\Programs\Microsoft VS Code\Code.exe",
                Path(r"C:\Program Files\Microsoft VS Code\Code.exe"),
            ],
            ("Visual Studio Code", "VS Code"),
            fallback_app_id="Microsoft.VisualStudioCode",
        )

    if key in {"chrome", "google chrome"}:
        return _launch_exe_or_start_app(
            "Google Chrome",
            [
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
                HOME / r"AppData\Local\Google\Chrome\Application\chrome.exe",
            ],
            ("Google Chrome", "Chrome"),
        )

    # [NEW] Brave browser
    if key in {"brave", "brave browser"}:
        return _launch_exe_or_start_app(
            "Brave",
            [
                Path(
                    r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"
                ),
                Path(
                    r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"
                ),
                HOME
                / r"AppData\Local\BraveSoftware\Brave-Browser\Application\brave.exe",
            ],
            ("Brave", "Brave Browser"),
            fallback_app_id="Brave.2FPA7JFVDIYHTRZXDMLYE5OPHY",
        )

    # [NEW] Microsoft Word
    if key in {"word", "microsoft word", "ms word", "winword"}:
        return _launch_exe_or_start_app(
            "Microsoft Word",
            [
                shutil.which("winword"),
                Path(r"C:\Program Files\Microsoft Office\Office16\WINWORD.EXE"),
                Path(r"C:\Program Files (x86)\Microsoft Office\Office16\WINWORD.EXE"),
                Path(r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE"),
                Path(
                    r"C:\Program Files (x86)\Microsoft Office\root\Office16\WINWORD.EXE"
                ),
            ],
            ("Word 2016", "Word", "Microsoft Word"),
        )

    if key in {"excel", "microsoft excel", "ms excel"}:
        return _launch_exe_or_start_app(
            "Microsoft Excel",
            [
                shutil.which("excel"),
                Path(r"C:\Program Files\Microsoft Office\Office16\EXCEL.EXE"),
                Path(r"C:\Program Files (x86)\Microsoft Office\Office16\EXCEL.EXE"),
                Path(r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE"),
                Path(
                    r"C:\Program Files (x86)\Microsoft Office\root\Office16\EXCEL.EXE"
                ),
            ],
            ("Excel 2016", "Excel", "Microsoft Excel"),
        )
    # [NEW] GitHub Desktop
    if key in {"github desktop", "github"}:
        return _launch_exe_or_start_app(
            "GitHub Desktop",
            [HOME / r"AppData\Local\GitHubDesktop\GitHubDesktop.exe"],
            ("GitHub Desktop",),
            fallback_app_id="com.squirrel.GitHubDesktop.GitHubDesktop",
        )

    # [UPDATED] Netflix launched strictly as a standalone installed Windows app (no URL fallback)
    if key == "netflix":
        existing = [
            w for w in gw.getAllWindows() if w.title.strip().lower() == "netflix"
        ]
        if existing:
            win = existing[0]
            try:
                if win.isMinimized:
                    win.restore()
                win.activate()
                return "Focused Netflix."
            except Exception:
                pass
        return _launch_exe_or_start_app(
            "Netflix",
            [],
            ("Netflix",),
            fallback_app_id="4DF9E0F8.Netflix_mcm4njqhnhss8!Netflix.App",
        )

    if key in {"loggy 3", "loggy3", "loggy", "logi 3", "logi3", "logy 3"}:
        env_exe = os.getenv("LOGGY3_PATH", "").strip().strip('"')
        return _launch_exe_or_start_app(
            "Loggy3",
            [
                env_exe or None,
                HOME / r"AppData\Local\Loggy3\loggy3-gui.exe",
                shutil.which("loggy3-gui"),
            ],
            ("Loggy3", "Loggy 3", "Loggy"),
            fallback_app_id="com.loggy3.recorder",
        )
    return (
        f"App '{app_name}' isn't allowlisted. Supported apps: notepad, calculator, "
        "explorer, vscode, chrome, brave, word, excel, github desktop, netflix, loggy3."
    )


def control_window(title_query: str, action: str) -> str:
    matches = [w for w in gw.getWindowsWithTitle(title_query) if w.title.strip()]
    if not matches:
        return f"No open window matched '{title_query}'."

    win = matches[0]
    verb = action.strip().lower()
    try:
        if verb == "focus":
            if win.isMinimized:
                win.restore()
            win.activate()
        elif verb == "minimize":
            win.minimize()
        elif verb == "maximize":
            win.maximize()
        elif verb == "restore":
            win.restore()
        elif verb == "close":
            win.close()
        else:
            return "Invalid action. Use: focus, minimize, maximize, restore, or close."
    except Exception as exc:
        return f"Could not {verb} '{win.title}': {exc}"
    return f"Window '{win.title}': {verb} done."


def web_search(query: str, max_results: int = 3) -> str:
    clean_query = query.strip()
    if not clean_query:
        return "Search error: query cannot be empty."

    limit = max(1, min(int(max_results), 5))
    results: list[dict[str, str]] = []
    last_error = ""

    for backend in ("duckduckgo", "bing", "yahoo", "wikipedia"):
        try:
            candidate = DDGS(timeout=10).text(
                clean_query,
                max_results=limit,
                backend=backend,
            )
            if candidate:
                results = candidate
                break
        except RatelimitException:
            last_error = "rate-limited"
        except TimeoutException:
            last_error = "timed out"
        except DDGSException as exc:
            last_error = str(exc)

    if not results:
        if last_error:
            return f"Search failed: {last_error}"
        return f"No web results found for '{clean_query}'."

    lines: list[str] = []
    for idx, item in enumerate(results[:limit], start=1):
        title = str(item.get("title", "")).strip()
        body = " ".join(str(item.get("body", "")).split())[:300]
        if not body:
            continue
        lines.append(f"{idx}. {title} - {body}")
    return "\n".join(lines)


TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "list_folder": list_folder,
    "create_folder": create_folder,
    "create_text_file": create_text_file,
    "read_text_file": read_text_file,
    "move_or_rename": move_or_rename,
    "trash_item": trash_item,
    "open_app": open_app,
    "control_window": control_window,
    "web_search": web_search,
}

TOOL_SCHEMAS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "list_folder",
            "description": "List files and folders inside Desktop, Documents, Downloads, or a subfolder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Shortcut like 'downloads', 'desktop', 'documents', or 'downloads/invoices'.",  # [UPDATED]
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_folder",
            "description": "Create a new folder inside Desktop, Documents, or Downloads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Folder path such as 'downloads/sorted' or 'desktop/projects'.",  # [UPDATED]
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_text_file",
            "description": "Create a text file (.txt, .md, .csv, .json, .py, etc.) inside Desktop, Documents, or Downloads.",  # [UPDATED]
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path like 'desktop/todo.txt'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Set true only if explicitly asked to replace an existing file.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for recent events, sports results, news, "
                "prices, weather, or facts you are unsure about."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (  # [UPDATED] stops 2B model from injecting today's month/day
                            "Short keyword query (3-6 words). Only include the month/day if asked "
                            "about today's news; e.g. '2026 F1 Drivers Championship winner'."
                        ),
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results (1-5, default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "Read a text file inside Desktop, Documents, or Downloads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path like 'documents/notes.txt'.",  # [UPDATED]
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_or_rename",
            "description": "Move or rename a file or folder inside Desktop, Documents, or Downloads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Existing file or folder path.",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Target path or new name.",
                    },
                },
                "required": ["source", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trash_item",
            # [UPDATED] documents Recycle Bin-only + confirm=true rule
            "description": (
                "Move a file or folder inside Desktop, Documents, or Downloads to the "
                "Windows Recycle Bin (never deletes permanently). Single files in Downloads "
                "trash directly; folders or items in Desktop/Documents require confirm=true "
                "after Phin confirms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File or folder path to move to Recycle Bin.",
                    },
                    # [NEW] confirmation parameter
                    "confirm": {
                        "type": "boolean",
                        "description": "Set true only after Phin explicitly confirms trashing a folder or Desktop/Documents item.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            # [UPDATED] lists all 11 allowlisted Windows apps
            "description": (
                "Launch an allowlisted Windows app: notepad, calculator, explorer, "
                "vscode, chrome, brave, word, excel, github desktop, netflix, or loggy3."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name of the app to open.",
                    },
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_window",
            "description": "Focus, minimize, maximize, restore, or close an open Windows window by title.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title_query": {
                        "type": "string",
                        "description": "Part of the window title, e.g. 'Loggy3', 'Netflix', or 'Chrome'.",  # [UPDATED]
                    },
                    "action": {
                        "type": "string",
                        "enum": ["focus", "minimize", "maximize", "restore", "close"],
                    },
                },
                "required": ["title_query", "action"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, object]) -> str:
    fn = TOOL_REGISTRY.get(name)
    if not fn:
        return f"Unknown tool: {name}"
    try:
        return fn(**arguments)
    except Exception as exc:
        return f"Tool '{name}' failed: {exc}"
