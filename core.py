"""Shared by the agent tools (tools.py) and the Desktop backend (dashboard/plugin_api.py).

Three jobs:

- run the ``monid`` CLI for calls that cost nothing (balance, runs, inspect, and runs of tools
  Monid publishes at $0: see ``run_free``). A paid run is never started from here: a paid
  ``monid run`` stays in the agent's turn, after the person said yes;
- turn an endpoint's price and the exact input into an estimate the person can read;
- keep price quotes on disk so a card in the chat and the tool that made it see the same numbers.

The CLI holds the API key in its own config. This module never reads, stores or prints it.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

CLI_TIMEOUT = 25
QUOTE_TTL_SECONDS = 30 * 60        # a quote older than this can no longer be confirmed
QUOTE_KEEP_SECONDS = 7 * 24 * 3600
QUOTE_KEEP_MAX = 300
TERMINAL = ("COMPLETED", "FAILED", "BLOCKED", "STOPPED", "TIMED_OUT")

_PROVIDER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENDPOINT = re.compile(r"^/[^\s\x00-\x1f]{0,299}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{7,63}$")
_QUOTE_ID = re.compile(r"^q_[a-f0-9]{12}$")
_PLAN_ID = re.compile(r"^p_[a-f0-9]{12}$")
PLAN_MAX_STEPS = 6

# Input fields that usually cap how many results an endpoint returns, most specific first.
_LIMIT_KEYS = ("maxItems", "max_items", "maxResults", "max_results", "resultsLimit", "results_limit",
               "maxPosts", "max_posts", "limit", "count", "num", "top_k", "topK")


class MonidError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _search_path() -> str:
    home = Path.home()
    extra = ["/opt/homebrew/bin", "/usr/local/bin", str(home / ".local" / "bin"),
             str(home / ".npm-global" / "bin"), str(home / ".volta" / "bin"), str(home / ".bun" / "bin")]
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    return os.pathsep.join(parts + [p for p in extra if p not in parts])


# What the CLI is given from this process's environment. Hermes holds the person's provider keys
# in its environment, and the monid CLI is a vendor package this plugin does not own, so it gets
# only what it needs to start and to find its own key (under ~/.config/monid or XDG_CONFIG_HOME).
_CLI_ENV_KEYS = ("HOME", "LANG", "XDG_CONFIG_HOME")
_CLI_ENV_KEYS_WINDOWS = ("USERPROFILE", "APPDATA", "SYSTEMROOT")


def _cli_env() -> dict[str, str]:
    keys = _CLI_ENV_KEYS + (_CLI_ENV_KEYS_WINDOWS if os.name == "nt" else ())
    env = {key: os.environ[key] for key in keys if os.environ.get(key)}
    env["PATH"] = _search_path()
    env["NO_COLOR"] = "1"
    return env


def cli_path() -> str | None:
    override = os.environ.get("MONID_CLI")
    if override and Path(override).is_file():
        return override
    return shutil.which("monid", path=_search_path())


def _npm_entry(exe: str) -> str | None:
    """The package's JS entry when ``exe`` is an npm shim.

    npm puts a ``monid.cmd`` wrapper next to the package. That wrapper runs ``title`` and then
    ``node``; in a process with no console attached — the Hermes gateway and the Desktop app
    both are — cmd.exe answers "Access is denied." before node ever starts. Spawning node on the
    entry script skips the wrapper, so one code path works from the agent and the Desktop backend.

    The extension is the whole test, not ``os.name``: a ``.cmd`` path only appears where npm wrote
    one, and a POSIX install has no such file to find.
    """
    if not str(exe).lower().endswith((".cmd", ".bat")):
        return None
    root = Path(exe).resolve().parent / "node_modules" / "@monid-ai" / "cli"
    try:
        meta = json.loads((root / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    bin_field = meta.get("bin")
    entry = bin_field.get("monid") if isinstance(bin_field, dict) else bin_field
    if not isinstance(entry, str) or not entry:
        return None
    script = (root / entry).resolve()
    return str(script) if script.is_file() else None


def _node() -> str | None:
    """A runnable ``node``: never the copy packaged under WindowsApps.

    ``shutil.which("node")`` can resolve to ``C:\\Program Files\\WindowsApps\\…`` — the runtime
    Hermes ships inside its MSIX package. A process without that package's identity cannot start
    it (WinError 5, "Access is denied"), which reads exactly like the npm-shim failure above while
    having nothing to do with it. Prefer any node outside those directories.
    """
    found = shutil.which("node", path=_search_path())
    if found and "windowsapps" not in str(found).lower():
        return found
    entries = [p for p in _search_path().split(os.pathsep) if p and "windowsapps" not in p.lower()]
    return shutil.which("node", path=os.pathsep.join(entries)) or found


def cli_argv(args: list[str]) -> list[str]:
    """The full command line for one CLI call: shim-free where a shim cannot be spawned."""
    exe = cli_path()
    if not exe:
        raise MonidError("CLI_MISSING", "The monid CLI is not installed.")
    entry = _npm_entry(exe)
    if entry:
        node = _node()
        if node:
            return [node, entry, *args]
    return [str(exe), *args]


def cli(*args: str, timeout: int = CLI_TIMEOUT):
    """Run ``monid <args> --json`` and return the parsed output."""
    env = _cli_env()
    try:
        done = subprocess.run(cli_argv([*args, "--json"]), capture_output=True, text=True, timeout=timeout,
                              env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise MonidError("TIMEOUT", "Monid did not answer in time.") from None
    except OSError as exc:
        raise MonidError("CLI_FAILED", f"Could not start the monid CLI: {exc}") from None

    text = (done.stdout or "").strip()
    data = None
    if text:
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        raise MonidError(str(err.get("code") or "ERROR"), str(err.get("message") or "Monid returned an error."))
    if done.returncode != 0 or data is None:
        detail = (done.stderr or text or "").strip().splitlines()
        message = detail[-1][:300] if detail else "The monid CLI failed."
        lowered = message.lower()
        code = "NO_KEY" if "api key" in lowered or "unauthorized" in lowered or "401" in lowered else "CLI_FAILED"
        raise MonidError(code, message)
    return data


_cache: dict[str, tuple[float, object]] = {}
_cache_lock = threading.Lock()


def _cached(key: str, ttl: float, load):
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = load()
    with _cache_lock:
        _cache[key] = (time.monotonic(), value)
    return value


def cli_version() -> str | None:
    def load():
        try:
            argv = cli_argv(["--version"])
        except MonidError:
            return None
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=10,
                                 env=_cli_env(),
                                 stdin=subprocess.DEVNULL).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        found = re.search(r"\d+\.\d+\.\d+", out or "")
        return found.group(0) if found else None

    return _cached("version", 300, load)


def balance(max_age: float = 4) -> dict:
    return _cached("balance", max_age, lambda: cli("balance"))


def runs(limit: int = 20, max_age: float = 2) -> list[dict]:
    limit = max(1, min(int(limit), 50))
    data = _cached(f"runs:{limit}", max_age, lambda: cli("runs", "list", "-l", str(limit)))
    return list(data.get("items") or [])


def run_detail(run_id: str) -> dict:
    if not _RUN_ID.match(run_id or ""):
        raise MonidError("BAD_INPUT", "That is not a run id.")
    return cli("runs", "get", "-r", run_id)


def stop_run(run_id: str) -> dict:
    if not _RUN_ID.match(run_id or ""):
        raise MonidError("BAD_INPUT", "That is not a run id.")
    return cli("runs", "stop", "-r", run_id)


# Monid's answers sometimes come back without run times for anything, and a moment later with
# them. The last times seen for an endpoint are kept and filled in when an answer has none, so a
# card or a comparison does not lose its timing from one call to the next.
_TIMES_MAX = 600


def _times_file() -> Path:
    return _home().parent / "run-times.json"


def _load_times() -> dict:
    try:
        data = json.loads(_times_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remember_times(items: list[dict]) -> list[dict]:
    """Record the run times these catalog entries carry, and give the ones that carry none the
    last times seen for them."""
    known = None
    changed = False
    for item in items:
        if not isinstance(item, dict) or not item.get("provider") or not item.get("endpoint"):
            continue
        key = f"{item['provider']} {item['endpoint']}"
        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else None
        times = (metrics or {}).get("runTimeMs")
        if known is None:
            known = _load_times()
        if isinstance(times, dict) and isinstance(times.get("p50"), (int, float)):
            if known.get(key) != times:
                known[key] = {"p50": times.get("p50"), "p95": times.get("p95")}
                changed = True
        elif key in known:
            item["metrics"] = {**(metrics or {}), "runTimeMs": known[key]}
    if changed and known is not None:
        if len(known) > _TIMES_MAX:
            known = dict(list(known.items())[-_TIMES_MAX:])
        try:
            _write(_times_file(), known)
        except OSError:
            pass
    return items


def inspect(provider: str, endpoint: str) -> dict:
    if not _PROVIDER.match(provider or ""):
        raise MonidError("BAD_INPUT", "provider must be the provider slug from monid discover.")
    if not _ENDPOINT.match(endpoint or ""):
        raise MonidError("BAD_INPUT", "endpoint must be the path from monid discover, starting with '/'.")
    detail = _cached(f"inspect:{provider}:{endpoint}", 60, lambda: cli("inspect", "-p", provider, "-e", endpoint))
    remember_times([detail])
    return detail


# ---------------------------------------------------------------------------
# Free runs
# ---------------------------------------------------------------------------
# Monid publishes some tools at $0 per call (the "Simple Free Tools" provider, and free tiers of
# other tools). They are the only runs this plugin starts by itself, and only through run_free():
# the endpoint's published price is read from Monid first and must be exactly nothing per call, or
# nothing starts. A run that comes back with a charge anyway pauses free runs until the person has
# looked at it. Everything that costs money still goes through a quote and the person's yes.

FREE_RUN_TIMEOUT = 90
# Monid answers free calls fired side by side with errors, so they go out one at a time: one at a
# time in this process, and across processes too (the Desktop backend and the agent's own tool run
# in different ones) where the system can lock a file.
_free_lock = threading.Lock()


@contextlib.contextmanager
def _free_turn():
    with _free_lock:
        held = None
        try:
            import fcntl

            held = open(_home().parent / "free-runs.lock", "a+")
            fcntl.flock(held, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass  # no file locks here: the lock above still orders this process's own calls
        try:
            yield
        finally:
            if held is not None:
                held.close()


def is_free(price) -> bool:
    """Whether a published price is exactly nothing per call, with nothing added on top."""
    return (isinstance(price, dict) and price.get("type") == "PER_CALL" and _amount(price) == 0.0
            and not price.get("tiers") and not price.get("variants") and not price.get("flatFee"))


def _free_file() -> Path:
    return _home().parent / "free-runs.json"


def free_paused() -> dict | None:
    """Why free runs are paused, or None when they are not."""
    try:
        data = json.loads(_free_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    paused = data.get("paused") if isinstance(data, dict) else None
    return paused if isinstance(paused, dict) else None


def free_resume() -> None:
    try:
        _free_file().unlink()
    except OSError:
        pass


def run_charge(run: dict) -> float | None:
    """What a run was charged, from either place Monid reports it."""
    billing = run.get("billing") if isinstance(run.get("billing"), dict) else {}
    for holder in (run.get("cost"), billing.get("reportedCost")):
        value = holder.get("value") if isinstance(holder, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def free_settle(run: dict) -> None:
    """Called with every free run this plugin started: a charge on one pauses free runs."""
    charge = run_charge(run)
    if charge is not None and charge > 0:
        _write(_free_file(), {"paused": {"at": time.time(), "runId": run.get("runId"), "charge": charge,
                                         "provider": run.get("provider"), "endpoint": run.get("endpoint")}})


def run_free(provider: str, endpoint: str, run_input) -> dict:
    """Start a run that costs nothing, and return the run as Monid reports it.

    The price is read with ``inspect`` (free) right before the call; anything but $0 per call is
    refused here, so this cannot start a paid run whatever it is handed. An endpoint that answers
    at once returns the finished run; a slower one returns a run to poll with ``run_detail``.
    """
    paused = free_paused()
    if paused:
        raise MonidError("FREE_PAUSED", "Free runs are paused: one was charged. Look at it in the Monid pane, "
                                        "then switch free runs back on.")
    detail = inspect(provider, endpoint)
    if not is_free(detail.get("price")):
        raise MonidError("NOT_FREE", f"{provider} {endpoint} is not free any more, so it was not run. "
                                     "Quote it in a chat instead.")
    payload = clean_input(run_input)
    if len(json.dumps(payload, ensure_ascii=False)) > 4000:
        raise MonidError("BAD_INPUT", "That input is too long.")
    args = ["run", "-p", provider, "-e", endpoint]
    for flag, part in (("-i", "body"), ("--query", "queryParams"), ("--path", "pathParams")):
        if payload.get(part):
            args += [flag, json.dumps(payload[part], ensure_ascii=False)]
    command = cli_argv([*args, "--json"])
    with _free_turn():
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=FREE_RUN_TIMEOUT,
                                  env=_cli_env(), stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise MonidError("TIMEOUT", "Monid did not answer in time.") from None
        except OSError as exc:
            raise MonidError("CLI_FAILED", f"Could not start the monid CLI: {exc}") from None
    try:
        run = json.loads((done.stdout or "").strip())
    except ValueError:
        run = None
    # A run the provider answered with an error (nothing matched: 404) still comes back as a run,
    # with a failing exit code. It is a result to read, not a failure of the call.
    if isinstance(run, dict) and run.get("runId") and run.get("status"):
        free_settle(run)
        return run
    if isinstance(run, dict) and isinstance(run.get("error"), dict):
        err = run["error"]
        raise MonidError(str(err.get("code") or "ERROR"), str(err.get("message") or "Monid returned an error."))
    detail_lines = (done.stderr or done.stdout or "").strip().splitlines()
    message = detail_lines[-1][:300] if detail_lines else "The monid CLI failed."
    lowered = message.lower()
    code = "NO_KEY" if "api key" in lowered or "unauthorized" in lowered or "401" in lowered else "CLI_FAILED"
    raise MonidError(code, message)


def recent_tools(limit: int = 50) -> list[dict]:
    """The endpoints this workspace has run, most recent first, from its own run history."""
    tools: dict[tuple, dict] = {}
    for run in runs(limit=limit, max_age=20):
        key = (run.get("provider"), run.get("endpoint"))
        if not key[0] or not key[1]:
            continue
        cost = (run.get("cost") or {}).get("value")
        cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0
        entry = tools.get(key)
        if entry is None:
            # Runs arrive newest first, so the first one seen for an endpoint is its latest.
            entry = tools[key] = {
                "provider": key[0], "providerName": run.get("providerName") or key[0], "endpoint": key[1],
                "runs": 0, "spent": 0.0, "lastRunId": run.get("runId"), "lastAt": run.get("createdAt"),
                "lastCost": cost, "lastStatus": run.get("status")}
        entry["runs"] += 1
        entry["spent"] += cost
    return list(tools.values())


def run_input(run_id: str) -> dict:
    """The input a past run was started with, and nothing else from it."""
    return clean_input(run_detail(run_id).get("input"))


def discover(query: str, limit: int = 24) -> dict:
    """Search the catalog. Free."""
    text = re.sub(r"[\x00-\x1f]+", " ", str(query or "")).strip().lstrip("-").strip()[:200]
    if not text:
        raise MonidError("BAD_INPUT", "Type what you are looking for.")
    limit = max(1, min(int(limit), 50))
    found = _cached(f"discover:{limit}:{text.lower()}", 120, lambda: cli("discover", "-q", text, "-l", str(limit)))
    remember_times([item for item in (found.get("results") or []) if isinstance(item, dict)])
    return found


# ---------------------------------------------------------------------------
# Price estimates
# ---------------------------------------------------------------------------

def _amount(price: dict | None) -> float | None:
    value = ((price or {}).get("amount") or {}).get("value")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _part(run_input: dict, where: str) -> dict:
    key = {"body": "body", "query": "queryParams", "queryParams": "queryParams",
           "path": "pathParams", "pathParams": "pathParams"}.get(where, "body")
    value = run_input.get(key)
    return value if isinstance(value, dict) else {}


def infer_units(run_input: dict) -> int | None:
    """Best guess at the most results this input can return: a limit field times the queries sent.

    Many endpoints apply the limit per query, so three search terms with a limit of 10 can bill 30.
    """
    limit = None
    for part in (_part(run_input, "body"), _part(run_input, "queryParams")):
        for key in _LIMIT_KEYS:
            value = part.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                limit = value
                break
        if limit:
            break
    if not limit:
        return None
    queries = 1
    for part in (_part(run_input, "body"), _part(run_input, "queryParams")):
        for value in part.values():
            if isinstance(value, list) and len(value) > 1 and all(isinstance(v, str) for v in value):
                queries = max(queries, len(value))
    return limit * queries


def _units_from_input(unit: str, run_input: dict) -> float | None:
    """How many of a billed unit this input asks for, when the input says: seconds of video,
    a number of images. Tokens and anything else are only known after the run."""
    body = _part(run_input, "body")
    keys = {"second": ("duration", "seconds", "length"), "image": ("n", "num_images", "count")}.get(unit.rstrip("s"))
    if not keys:
        return None
    for key in keys:
        value = body.get(key)
        if isinstance(value, str) and re.fullmatch(r"\d+(\.\d+)?", value):
            value = float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return 1.0 if unit.rstrip("s") == "image" else None


def _money(value: float) -> str:
    if value == 0:
        return "$0"
    if value >= 1:
        return f"${value:,.2f}"
    text = f"{value:.5f}".rstrip("0")
    if len(text.split(".")[1]) < 2:
        text = f"{value:.2f}"
    return f"${text}"


def estimate(price: dict | None, run_input: dict, max_results: int | None = None) -> dict:
    """What this run should cost, from the endpoint's price and the exact input.

    ``exact`` is true only when the price does not depend on what comes back. ``min``/``max`` are
    None when the endpoint's price cannot be turned into a number.
    """
    price = price or {}
    kind = str(price.get("type") or "")
    base = _amount(price)
    notes = [str(n) for n in (price.get("notes") or []) if isinstance(n, str)][:4]

    def out(low, high, exact, basis, **extra):
        low = round(low, 6) if isinstance(low, float) else low
        high = round(high, 6) if isinstance(high, float) else high
        return {"type": kind, "min": low, "max": high, "exact": bool(exact), "basis": basis,
                "currency": ((price.get("amount") or {}).get("currency") or "USD"), "notes": notes, **extra}

    if kind == "PER_CALL" and base is not None:
        return out(base, base, True, f"{_money(base)} per call")

    if kind == "PER_RESULT" and base is not None:
        units = max_results if isinstance(max_results, int) and max_results > 0 else infer_units(run_input)
        flat = _amount({"amount": price.get("flatFee")}) or 0.0
        each = f"{_money(base)} per result" + (f" plus {_money(flat)} per call" if flat else "")
        if units:
            return out(flat, flat + base * units, False, f"{each}, up to {units} results",
                       unitPrice=base, units=units)
        return out(None, None, False, f"{each}, and this input sets no limit on results", unitPrice=base)

    if kind == "PER_UNIT_MATRIX":
        selectors = [s for s in (price.get("selectors") or []) if isinstance(s, dict) and s.get("key")]
        variants = [v for v in (price.get("variants") or []) if isinstance(v, dict)]
        chosen = {s["key"]: _part(run_input, str(s.get("in") or "body")).get(s["key"]) for s in selectors}
        def fits(key, wanted):
            # Monid writes `false` for "this field is not set": the variant that applies by default.
            return chosen.get(key) is None if wanted is False else chosen.get(key) == wanted

        for variant in variants:
            when = variant.get("when") or {}
            if when and all(fits(k, v) for k, v in when.items()):
                inner = estimate(variant.get("price"), run_input, max_results)
                picked = ", ".join(
                    f"{s.get('label') or s['key']}: {chosen[s['key']] if chosen.get(s['key']) is not None else 'default'}"
                    for s in selectors)
                inner["type"] = kind
                inner["basis"] = f"{inner['basis']} ({picked})"
                inner["notes"] = notes or inner.get("notes") or []
                return inner
        amounts = [a for a in (_amount(v.get("price")) for v in variants) if a is not None]
        labels = ", ".join(str(s.get("label") or s["key"]) for s in selectors) or "the input"
        if amounts:
            listed = f"; listed at {_money(base)}" if base is not None else ""
            return out(min(amounts), max(amounts), False,
                       f"Depends on {labels}, which this input does not set{listed}")
        return out(base, base, False, f"Depends on {labels}")

    if kind == "PER_UNIT" and base is not None:
        per = price.get("per") if isinstance(price.get("per"), (int, float)) and price.get("per") else 1
        unit = str(price.get("unit") or "unit")
        rate = f"{_money(base)} per {unit}" if per == 1 else f"{_money(base)} per {per:,} {unit}s"
        units = _units_from_input(unit, run_input)
        if units is not None:
            cost = base * units / per
            return out(cost, cost, False, f"{rate}, {units:g} {unit}{'' if units == 1 else 's'}", unitPrice=base, units=units)
        return out(None, None, False, f"{rate}, billed on what the run uses", unitPrice=base)

    if kind == "TIERED":
        default = price.get("default") if isinstance(price.get("default"), dict) else None
        body = _part(run_input, "body")
        parts, low, open_ended, fixed = [], 0.0, False, True
        if default:
            first = estimate(default, run_input, max_results)
            fixed = fixed and bool(first.get("exact"))
            parts.append(first["basis"])
            if first["min"] is None:
                open_ended = True
            else:
                low += first["min"]
        elif base:
            parts.append(f"{_money(base)} per call")
            low += base
        counted = False
        for tier in price.get("tiers") or []:
            if not isinstance(tier, dict) or not isinstance(tier.get("price"), dict):
                continue
            when = tier.get("when") if isinstance(tier.get("when"), dict) else None
            if when is not None and not all(body.get(k) == v for k, v in when.items()):
                continue   # a tier for another setting of the input
            label = str(tier.get("label") or (tier.get("selector") or {}).get("label") or "extra")
            inner = estimate(tier["price"], run_input, max_results)
            # A tier chosen by the input (a model, a resolution) is the run's own price, and so is a
            # per-unit tier the input fixes (one image). Tiers read off the result afterwards
            # (crawled pages, input images, long clips, searches) may or may not be charged.
            chosen = when is not None or tier["price"].get("type") == "PER_UNIT"
            if chosen and not counted and inner["min"] is not None and not label.lower().startswith("input"):
                low += inner["min"]
                counted = True
                fixed = fixed and bool(inner.get("exact"))
                parts.append(f"{label}: {inner['basis']}")
            else:
                open_ended = True
                parts.append(f"{label}: {inner['basis'].split(',')[0]}")
        basis = "; ".join(parts[:3]) + ("; and more" if len(parts) > 3 else "")
        if not parts:
            return out(None, None, False, "This endpoint did not report a price")
        if open_ended:
            return out(low if low > 0 else None, None, False, basis)
        return out(low, low, fixed, basis)

    if base is not None:
        return out(base, None, False, f"From {_money(base)}; the final price depends on the run")
    return out(None, None, False, "This endpoint did not report a price")


# ---------------------------------------------------------------------------
# Quotes
# ---------------------------------------------------------------------------

def _hermes_home() -> Path:
    """The home of the profile this call runs for, asked fresh each time: one Hermes process can
    serve several profiles, so the home it was launched with is not always the right one."""
    try:
        from hermes_constants import get_hermes_home
    except ImportError:  # outside Hermes, as in the tests
        return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return Path(get_hermes_home())


def _home() -> Path:
    path = _hermes_home() / "plugin-data" / "hermes-monid" / "quotes"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _quote_file(quote_id: str) -> Path:
    if not _QUOTE_ID.match(quote_id or ""):
        raise MonidError("BAD_INPUT", "That is not a quote id.")
    return _home() / f"{quote_id}.json"


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _prune() -> None:
    files = sorted(_home().glob("q_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    cutoff = time.time() - QUOTE_KEEP_SECONDS
    for index, path in enumerate(files):
        if index >= QUOTE_KEEP_MAX or path.stat().st_mtime < cutoff:
            try:
                path.unlink()
            except OSError:
                pass


def clean_input(run_input) -> dict:
    """Keep only the three parts ``monid run`` takes, each a JSON object."""
    if not isinstance(run_input, dict):
        return {}
    return {key: run_input[key] for key in ("body", "queryParams", "pathParams")
            if isinstance(run_input.get(key), dict) and run_input[key]}


def create_quote(provider: str, endpoint: str, run_input, max_results: int | None = None,
                 session_id: str | None = None, extra: dict | None = None) -> dict:
    detail = inspect(provider, endpoint)
    payload = clean_input(run_input)
    if len(json.dumps(payload, ensure_ascii=False)) > 20_000:
        raise MonidError("BAD_INPUT", "The input is too large to quote. Write it to a file and describe it instead.")
    wallet = None
    try:
        wallet = balance()
    except MonidError:
        pass
    quote = {
        "id": "q_" + secrets.token_hex(6),
        "createdAt": time.time(),
        "provider": detail.get("provider") or provider,
        "providerName": detail.get("providerName") or provider,
        "endpoint": detail.get("endpoint") or endpoint,
        "description": str(detail.get("description") or "")[:300],
        "method": detail.get("method"),
        "docUrl": detail.get("docUrl"),
        "input": payload,
        "price": detail.get("price"),
        "estimate": estimate(detail.get("price"), payload, max_results),
        "metrics": detail.get("metrics"),
        "balanceAtQuote": ((wallet or {}).get("balance") or {}).get("value"),
        "state": "open",
        "runId": None,
        "sessionId": session_id or None,
        **(extra or {}),
    }
    _prune()
    _write(_quote_file(quote["id"]), quote)
    return quote


def load_quote(quote_id: str) -> dict | None:
    path = _quote_file(quote_id)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def set_quote_state(quote_id: str, state: str) -> dict | None:
    if state not in ("confirmed", "dismissed"):
        raise MonidError("BAD_INPUT", "state must be confirmed or dismissed.")
    quote = load_quote(quote_id)
    if not quote:
        return None
    if quote.get("state") == "open":
        quote["state"] = state
        quote["decidedAt"] = time.time()
        _write(_quote_file(quote_id), quote)
    return quote


def _epoch(stamp) -> float | None:
    if not isinstance(stamp, str):
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _claimed_run_ids(except_quote: str) -> set[str]:
    claimed = set()
    for path in _home().glob("q_*.json"):
        if path.stem == except_quote:
            continue
        try:
            run_id = json.loads(path.read_text(encoding="utf-8")).get("runId")
        except (OSError, ValueError):
            continue
        if run_id:
            claimed.add(run_id)
    return claimed


def quote_view(quote_id: str) -> dict | None:
    """A quote as the card shows it: the stored quote, whether it can still be confirmed, and the
    run it led to once that run exists."""
    quote = load_quote(quote_id)
    if not quote:
        return None
    now = time.time()
    quote["expired"] = quote.get("state") == "open" and now - float(quote.get("createdAt") or 0) > QUOTE_TTL_SECONDS
    quote["run"] = None

    # A run let through by Hermes's approval prompt (a typed yes, no click on the card) leaves the
    # quote open; it counts as confirmed from the moment that run shows up.
    approved = quote.get("state") == "open" and bool(quote.get("usedAt"))
    if quote.get("state") == "confirmed" or approved:
        try:
            recent = runs(limit=20)
        except MonidError:
            recent = []
        match = None
        if quote.get("runId"):
            match = next((r for r in recent if r.get("runId") == quote["runId"]), None)
        else:
            taken = _claimed_run_ids(quote_id)
            since = float(quote.get("usedAt") or quote.get("decidedAt") or quote.get("createdAt") or 0) - 5
            candidates = [r for r in recent
                          if r.get("provider") == quote.get("provider") and r.get("endpoint") == quote.get("endpoint")
                          and r.get("runId") not in taken and (_epoch(r.get("createdAt")) or 0) >= since]
            if len(candidates) > 1 and quote.get("input") and not quote.get("inputPending"):
                # Two steps of one plan can call the same endpoint (one prompt, two models). The
                # run that was sent this quote's input is this quote's run.
                for run in sorted(candidates, key=lambda r: _epoch(r.get("createdAt")) or 0)[:6]:
                    try:
                        if clean_input(run_detail(str(run.get("runId"))).get("input")) == quote["input"]:
                            candidates = [run]
                            break
                    except MonidError:
                        continue
            if candidates:
                match = min(candidates, key=lambda r: _epoch(r.get("createdAt")) or 0)
                quote["runId"] = match.get("runId")
                stored = load_quote(quote_id) or {}
                stored["runId"] = quote["runId"]
                if approved:
                    stored["state"] = quote["state"] = "confirmed"
                    stored["decidedAt"] = quote["decidedAt"] = quote.get("usedAt")
                    quote["expired"] = False
                _write(_quote_file(quote_id), stored)
        quote["run"] = match

    try:
        # An open card asks every few seconds, so a balance this fresh is fresh enough.
        quote["balance"] = (balance(max_age=20).get("balance") or {}).get("value")
    except MonidError:
        quote["balance"] = quote.get("balanceAtQuote")
    quote["allowance"] = get_allowance(quote.get("sessionId"))
    quote["canAllow"] = bool(quote.get("sessionId"))
    return quote


# ---------------------------------------------------------------------------
# Plans: several runs quoted and confirmed as one
# ---------------------------------------------------------------------------

def _plan_file(plan_id: str) -> Path:
    if not _PLAN_ID.match(plan_id or ""):
        raise MonidError("BAD_INPUT", "That is not a plan id.")
    return _home() / f"{plan_id}.json"


def create_plan(steps, session_id: str | None = None, layout: str = "steps", title: str | None = None) -> dict:
    """Quote several runs as one plan. Each step is an ordinary quote, so the guard checks each
    run on its own; the plan only groups them and lets the person say yes once."""
    if not isinstance(steps, list) or not 2 <= len(steps) <= PLAN_MAX_STEPS:
        raise MonidError("BAD_INPUT", f"A plan has between 2 and {PLAN_MAX_STEPS} steps.")
    plan_id = "p_" + secrets.token_hex(6)
    quotes = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise MonidError("BAD_INPUT", f"Step {index + 1} is not an object.")
        max_results = step.get("max_results")
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            max_results = None
        label = re.sub(r"[\x00-\x1f]+", " ", str(step.get("label") or "")).strip()[:80]
        quotes.append(create_quote(
            str(step.get("provider") or "").strip(), str(step.get("endpoint") or "").strip(), step.get("input"),
            max_results, session_id=session_id,
            extra={"planId": plan_id, "step": index, "label": label,
                   "inputPending": bool(step.get("input_pending"))}))
    plan = {"id": plan_id, "createdAt": time.time(), "sessionId": session_id or None,
            "layout": "compare" if layout == "compare" else "steps",
            "title": re.sub(r"[\x00-\x1f]+", " ", str(title or "")).strip()[:100],
            "steps": [quote["id"] for quote in quotes]}
    _write(_plan_file(plan_id), plan)
    plan["quotes"] = quotes
    return plan


def load_plan(plan_id: str) -> dict | None:
    try:
        return json.loads(_plan_file(plan_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def plan_total(quotes: list[dict]) -> dict:
    """The plan's price: the sum of its steps, exact only when every step is."""
    lows = [(q.get("estimate") or {}).get("min") for q in quotes]
    highs = [(q.get("estimate") or {}).get("max") for q in quotes]
    return {"min": sum(lows) if all(isinstance(v, (int, float)) for v in lows) else None,
            "max": sum(highs) if all(isinstance(v, (int, float)) for v in highs) else None,
            "exact": all(bool((q.get("estimate") or {}).get("exact")) for q in quotes)}


def set_plan_state(plan_id: str, state: str) -> dict | None:
    plan = load_plan(plan_id)
    if not plan:
        return None
    for quote_id in plan.get("steps") or []:
        set_quote_state(quote_id, state)
    return plan_view(plan_id)


def plan_view(plan_id: str) -> dict | None:
    plan = load_plan(plan_id)
    if not plan:
        return None
    quotes = [view for view in (quote_view(quote_id) for quote_id in plan.get("steps") or []) if view]
    if not quotes:
        return None
    states = {quote.get("state") for quote in quotes}
    plan["quotes"] = quotes
    plan["state"] = "dismissed" if states == {"dismissed"} else "open" if states == {"open"} else "confirmed"
    plan["expired"] = plan["state"] == "open" and all(quote.get("expired") for quote in quotes)
    plan["total"] = plan_total(quotes)
    plan["balance"] = quotes[0].get("balance")
    plan["allowance"] = quotes[0].get("allowance")
    plan["canAllow"] = bool(plan.get("sessionId"))
    return plan


def metrics_by_run() -> dict[str, dict]:
    """Typical and tail run times for runs that came from a quote, keyed by run id."""
    found = {}
    for path in _home().glob("q_*.json"):
        try:
            quote = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if quote.get("runId") and isinstance(quote.get("metrics"), dict):
            found[quote["runId"]] = quote["metrics"]
    return found


# ---------------------------------------------------------------------------
# Allowances: "do not ask me under this much, in this chat"
# ---------------------------------------------------------------------------

ALLOWANCE_MAX = 5.0
ALLOWANCE_TTL_SECONDS = 24 * 3600


def _allowance_file() -> Path:
    return _home().parent / "allowances.json"


def _allowances() -> dict:
    try:
        data = json.loads(_allowance_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    now = time.time()
    return {sid: entry for sid, entry in data.items()
            if isinstance(entry, dict) and now - float(entry.get("setAt") or 0) <= ALLOWANCE_TTL_SECONDS}


def _allowance_view(entry: dict) -> dict:
    limit, spent = float(entry.get("limit") or 0), float(entry.get("spent") or 0)
    return {"limit": limit, "spent": max(0.0, spent), "remaining": max(0.0, limit - spent),
            "setAt": entry.get("setAt"), "runs": int(entry.get("runs") or 0)}


def get_allowance(session_id: str | None) -> dict | None:
    entry = _allowances().get(session_id or "")
    return _allowance_view(entry) if entry else None


def all_allowances() -> dict[str, dict]:
    return {sid: _allowance_view(entry) for sid, entry in _allowances().items()}


def set_allowance(session_id: str, limit) -> dict | None:
    """Set, replace or (with 0) clear the amount a chat may spend without asking."""
    if not session_id:
        raise MonidError("BAD_INPUT", "This quote is not tied to a chat, so it cannot carry an allowance.")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit < 0 or limit > ALLOWANCE_MAX:
        raise MonidError("BAD_INPUT", f"An allowance is an amount between $0 and ${ALLOWANCE_MAX:.0f}.")
    data = _allowances()
    if limit == 0:
        data.pop(session_id, None)
    else:
        data[session_id] = {"limit": float(limit), "spent": 0.0, "setAt": time.time(), "runs": 0}
    _write(_allowance_file(), data)
    return get_allowance(session_id)


def charge_allowance(session_id: str, amount: float, runs: int = 0) -> None:
    data = _allowances()
    entry = data.get(session_id)
    if not entry:
        return
    entry["spent"] = max(0.0, float(entry.get("spent") or 0) + float(amount))
    entry["runs"] = max(0, int(entry.get("runs") or 0) + runs)
    _write(_allowance_file(), data)


def worst_case(quote: dict) -> float | None:
    """The most a quoted run can cost, or None when that has no ceiling."""
    high = (quote.get("estimate") or {}).get("max")
    return float(high) if isinstance(high, (int, float)) and not isinstance(high, bool) else None


# ---------------------------------------------------------------------------
# What was actually charged
# ---------------------------------------------------------------------------

def settle_quotes(recent: list[dict]) -> None:
    """Once a quoted run has finished, record what it was charged. A run let through on an
    allowance had its worst case set aside; this swaps that for the real amount."""
    by_id = {run.get("runId"): run for run in recent}
    for path in _home().glob("q_*.json"):
        try:
            quote = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if quote.get("charged") is not None or not quote.get("runId"):
            continue
        run = by_id.get(quote["runId"])
        if not run or run.get("status") not in TERMINAL:
            continue
        cost = (run.get("cost") or {}).get("value")
        cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0
        quote["charged"] = cost
        if quote.get("usedVia") == "allowance" and quote.get("sessionId") and quote.get("reserved") is not None:
            charge_allowance(quote["sessionId"], cost - float(quote["reserved"]))
        _write(path, quote)


def spend_by_session() -> dict[str, float]:
    totals: dict[str, float] = {}
    for path in _home().glob("q_*.json"):
        try:
            quote = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if quote.get("sessionId") and isinstance(quote.get("charged"), (int, float)):
            totals[quote["sessionId"]] = totals.get(quote["sessionId"], 0.0) + float(quote["charged"])
    return totals


def spend_summary(limit: int = 50, days: int = 14) -> dict:
    """Spend by day and by provider, from the workspace's own recent runs."""
    from datetime import datetime, timedelta, timezone

    today = datetime.now(timezone.utc).date()
    by_day = {(today - timedelta(days=offset)).isoformat(): {"amount": 0.0, "runs": 0} for offset in range(days)}
    by_provider: dict[str, dict] = {}
    total, count = 0.0, 0
    for run in runs(limit=limit, max_age=20):
        cost = (run.get("cost") or {}).get("value")
        cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0
        stamp = _epoch(run.get("createdAt"))
        if stamp is None:
            continue
        day = datetime.fromtimestamp(stamp, timezone.utc).date().isoformat()
        if day in by_day:
            by_day[day]["amount"] += cost
            by_day[day]["runs"] += 1
        name = run.get("providerName") or run.get("provider") or "Unknown"
        entry = by_provider.setdefault(name, {"name": name, "amount": 0.0, "runs": 0})
        entry["amount"] += cost
        entry["runs"] += 1
        total += cost
        count += 1
    return {"days": [{"date": day, **by_day[day]} for day in sorted(by_day)],
            "providers": sorted(by_provider.values(), key=lambda p: (-p["amount"], -p["runs"]))[:8],
            "total": total, "runs": count}


_result_cache: dict[str, dict] = {}


def _run_result(run_id: str, results_module) -> dict:
    """A run as its result card draws it: status, cost and a view of the output. ``results_module``
    is results.py, handed in because this file is loaded both inside and outside the package."""
    if run_id in _result_cache:
        return _result_cache[run_id]
    detail = run_detail(run_id)
    response = detail.get("providerResponse")
    out = {"runId": detail.get("runId"), "provider": detail.get("provider"),
           "providerName": detail.get("providerName") or detail.get("provider"), "endpoint": detail.get("endpoint"),
           "status": detail.get("status"), "cost": detail.get("cost"), "resultCount": detail.get("resultCount"),
           "createdAt": detail.get("createdAt"), "startedAt": detail.get("startedAt"),
           "completedAt": detail.get("completedAt"),
           "httpStatus": response.get("httpStatus") if isinstance(response, dict) else None,
           "view": results_module.view(detail.get("output")) if detail.get("status") == "COMPLETED" else None}
    if out["status"] in TERMINAL:
        if len(_result_cache) > 60:
            _result_cache.clear()
        _result_cache[run_id] = out
    return out


# ---------------------------------------------------------------------------
# Studio: the same prompt on several generation models
# ---------------------------------------------------------------------------

STUDIO_QUERIES = {"image": "image generation from a text prompt", "video": "video generation from a text prompt"}
_PROMPT_KEYS = ("prompt", "text", "text_prompt", "description", "input", "query")


_STUDIO_PREFER = ("1K", "medium", "720p", "1024x1024", "1024*1024")


def _studio_default(spec: dict):
    """A value for a field the studio has to send: the schema's default, a middle option from its
    list, or a square size when the schema only gives the shape of one."""
    if "default" in spec and spec["default"] is not None:
        return spec["default"]
    options = spec.get("enum")
    if isinstance(options, list) and options:
        return next((choice for choice in _STUDIO_PREFER if choice in options), options[0])
    pattern = str(spec.get("pattern") or "")
    if pattern == r"^\d+x\d+$":
        return "1024x1024"
    if pattern == r"^\d+\*\d+$":
        return "1024*1024"
    return None


def _studio_options_for(detail: dict) -> list[dict]:
    """The ways one generation tool can be offered in the studio: one per model it prices
    separately, or one for the tool. A tool that needs more than a prompt is left out."""
    body = ((detail.get("input") or {}).get("body") or {})
    props = body.get("properties") if isinstance(body.get("properties"), dict) else {}
    required = [key for key in (body.get("required") or []) if key in props]
    prompt_key = next((key for key in _PROMPT_KEYS if key in props and (props[key] or {}).get("type") == "string"), None)
    if not prompt_key:
        return []
    fixed = {}
    for key in required:
        if key == prompt_key:
            continue
        value = _studio_default(props.get(key) or {})
        if value is None:
            return []   # needs something the studio cannot guess
        fixed[key] = value
    duration = props.get("duration") or {}
    if "duration" not in fixed and duration:
        value = _studio_default(duration)
        if value is None and isinstance(duration.get("minimum"), (int, float)):
            value = duration["minimum"]
        if value is not None:
            fixed["duration"] = value   # so a per-second price becomes a number
    price = detail.get("price") or {}
    base = {"provider": detail.get("provider"), "providerName": detail.get("providerName") or detail.get("provider"),
            "endpoint": detail.get("endpoint"), "promptKey": prompt_key, "fixed": fixed,
            "metrics": detail.get("metrics"), "description": str(detail.get("description") or "")[:160]}
    selectors = [sel for sel in (price.get("selectors") or []) if isinstance(sel, dict) and sel.get("in", "body") == "body"]
    options = []
    if price.get("type") == "PER_UNIT_MATRIX" and len(selectors) == 1 and selectors[0].get("key") in props:
        key = selectors[0]["key"]
        for variant in price.get("variants") or []:
            value = (variant.get("when") or {}).get(key)
            if not isinstance(value, str):
                continue
            chosen = {**fixed, key: value}
            options.append({**base, "fixed": chosen, "label": value,
                            "estimate": estimate(price, {"body": {**chosen, prompt_key: "x"}})})
    if not options and price.get("type") == "TIERED":
        # Tiers chosen by input fields (a model, sometimes with a size): one option per first
        # field's value, taking the first tier listed for it.
        seen = []
        for tier in price.get("tiers") or []:
            when = tier.get("when") if isinstance(tier, dict) else None
            if not isinstance(when, dict) or not when or not all(key in props for key in when):
                continue
            head = next(iter(when.values()))
            if not isinstance(head, str) or head in seen or len(seen) >= 6:
                continue
            seen.append(head)
            chosen = {**fixed, **when}
            options.append({**base, "fixed": chosen, "label": head,
                            "estimate": estimate(price, {"body": {**chosen, prompt_key: "x"}})})
    if not options:
        name = str(base["endpoint"] or "").rstrip("/").split("/")[-1] or base["providerName"]
        options.append({**base, "label": name, "estimate": estimate(price, {"body": {**fixed, prompt_key: "x"}})})
    for option in options:
        option["id"] = f"{option['provider']}{option['endpoint']}#{option['label']}"
    return options


def studio_options(kind: str = "image", tools: int = 6) -> list[dict]:
    if kind not in STUDIO_QUERIES:
        raise MonidError("BAD_INPUT", "kind is image or video.")

    def load():
        found = discover(STUDIO_QUERIES[kind], 12).get("results") or []
        options, seen = [], set()
        for item in found:
            key = (item.get("provider"), item.get("endpoint"))
            if key in seen or len(seen) >= tools:
                continue
            seen.add(key)
            try:
                options += _studio_options_for(inspect(str(key[0]), str(key[1])))
            except MonidError:
                continue
        return options[:24]

    return _cached(f"studio:{kind}", 600, load)
