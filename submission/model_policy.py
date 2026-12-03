"""Local Ollama or free-tier Gemini trajectory policy; never uses the oracle."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from trajectory_lab import ACTIONS, MAX_STEPS, make_task, verify

DEFAULT_HOST = "http://127.0.0.1:11434"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_FREE_MODELS = {"gemini-3.5-flash-lite"}
DEFAULT_MAX_REQUESTS = 48
DEFAULT_SESSION_REQUESTS = 240
DEFAULT_MIN_REQUEST_INTERVAL_SECONDS = 6.0
REQUEST_TIMEOUT_SECONDS = 30


class RateLimitError(RuntimeError):
    """Provider returned HTTP 429; the run must stop without retrying."""


class RequestLimitError(RuntimeError):
    """The local request budget is exhausted."""


class AuthenticationError(RuntimeError):
    """Provider rejected credentials; stop without retrying."""


class ProviderHTTPError(RuntimeError):
    """Non-retriable provider HTTP error with a sanitized diagnostic summary."""


class RequestBudget:
    def __init__(self, limit: int, min_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS):
        if limit < 1:
            raise ValueError("max_requests must be positive")
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative")
        self.limit = limit
        self.used = 0
        self.min_interval_seconds = min_interval_seconds
        self.last_request_started: float | None = None
        self.last_wait_ms = 0.0
        self.last_api_latency_ms: float | None = None
        self.last_usage_tokens: dict[str, int] | None = None
        self.usage_events: list[tuple[float, int, int]] = []

    def reserve(self) -> None:
        if self.used >= self.limit:
            raise RequestLimitError(f"Request cap reached ({self.limit}); stopped without another call")
        now = time.monotonic()
        wait_seconds = 0.0
        if self.last_request_started is not None:
            wait_seconds = max(0.0, self.min_interval_seconds - (now - self.last_request_started))
            if wait_seconds:
                time.sleep(wait_seconds)
                now = time.monotonic()
        self.last_wait_ms = round(wait_seconds * 1000, 2)
        self.last_request_started = now
        self.used += 1

    def record_token_usage(self, usage: Any) -> dict[str, int] | None:
        if not isinstance(usage, dict):
            self.last_usage_tokens = None
            return None
        input_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount")
        if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
            self.last_usage_tokens = None
            return None
        data = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                "total_tokens": int(usage.get("totalTokenCount", input_tokens + output_tokens))}
        if self.last_request_started is not None:
            self.usage_events.append((self.last_request_started, input_tokens, output_tokens))
        self.last_usage_tokens = data
        return data


def _local_url(host: str, endpoint: str) -> str:
    parsed = urllib.parse.urlparse(host)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Ollama host must be a local HTTP address; remote APIs are disabled")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Ollama host must not contain credentials or query parameters")
    return host.rstrip("/") + endpoint


def _sanitized_provider_error(exc: urllib.error.HTTPError, api_key: str | None = None) -> str:
    """Extract only structured Google error fields; never log headers or request payloads."""
    try:
        payload = json.loads(exc.read().decode("utf-8", errors="replace"))
    except (ValueError, OSError):
        payload = {}
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if not isinstance(error, dict):
        error = {}
    status = error.get("status")
    message = error.get("message")
    parts = [f"HTTP {exc.code}"]
    if isinstance(status, str):
        parts.append(status[:80])
    if isinstance(message, str):
        safe_message = message.replace("\r", " ").replace("\n", " ")[:500]
        if api_key:
            safe_message = safe_message.replace(api_key, "[REDACTED]")
        parts.append(safe_message)
    return ": ".join(parts)


def _request_json(
    url: str, body: dict[str, Any] | None = None, timeout: int = 10,
    headers: dict[str, str] | None = None, budget: RequestBudget | None = None,
) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        url, data=data, headers=request_headers,
        method="GET" if body is None else "POST",
    )
    if budget:
        budget.last_api_latency_ms = None
        budget.last_wait_ms = 0.0
        budget.last_usage_tokens = None
        budget.reserve()
    request_started_at = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RateLimitError("HTTP 429; stopped immediately without retry") from None
        if exc.code in {401, 403}:
            raise AuthenticationError(f"HTTP {exc.code}; stopped without retry") from None
        raise ProviderHTTPError(
            f"{_sanitized_provider_error(exc, (headers or {}).get('x-goog-api-key'))}; stopped without retry"
        ) from None
    finally:
        if budget:
            budget.last_api_latency_ms = round((time.perf_counter() - request_started_at) * 1000, 2)


def preflight(host: str, model: str) -> dict[str, Any]:
    """Check the local Ollama service and exact model tag before any rollout."""
    url = _local_url(host, "/api/tags")
    payload = _request_json(url, timeout=3)
    models = payload.get("models", [])
    found = next((entry for entry in models if entry.get("name") == model), None)
    if found is None:
        raise RuntimeError(f"Model '{model}' is not present in local Ollama; no model was downloaded")
    return {"host": host, "model": model, "model_digest": found.get("digest")}


def observe(task: dict[str, Any], position: tuple[int, int], step: int) -> dict[str, Any]:
    """Return actor-visible state only. No reference path or verifier metadata."""
    walls = {tuple(cell) for cell in task["walls"]}
    x, y = position
    legal = []
    for action, (dx, dy) in ACTIONS.items():
        nxt = (x + dx, y + dy)
        if 0 <= nxt[0] < task["width"] and 0 <= nxt[1] < task["height"] and nxt not in walls:
            legal.append(action)
    return {
        "position": [x, y], "goal": task["goal"],
        "width": task["width"], "height": task["height"],
        "walls": task["walls"], "legal_actions": legal,
        "step": step, "max_steps": task["max_steps"],
    }


def parse_action(response_text: str) -> str | None:
    """Parse exactly one JSON action; malformed output becomes verifier input."""
    try:
        value = json.loads(response_text)
    except (TypeError, json.JSONDecodeError):
        return None
    action = value.get("action") if isinstance(value, dict) else None
    return action if isinstance(action, str) and action in ACTIONS else None


def _ask_ollama(
    host: str, model: str, observation: dict[str, Any], seed: int, budget: RequestBudget,
) -> tuple[str, str | None]:
    prompt = (
        "You control a grid navigation environment. Choose exactly one action for the current step. "
        'Return only JSON in the form {"action":"U"}, using U, D, L, or R. '
        "Use only the observation below. Do not explain.\nOBSERVATION:\n"
        + json.dumps(observation, separators=(",", ":"))
    )
    payload = _request_json(
        _local_url(host, "/api/generate"),
        {"model": model, "prompt": prompt, "stream": False, "format": "json",
         "options": {"temperature": 0.2, "seed": seed}},
        timeout=90, budget=budget,
    )
    raw = payload.get("response")
    if not isinstance(raw, str):
        return json.dumps(payload, ensure_ascii=False), None
    return raw, parse_action(raw)


def _ask_gemini(
    model: str, observation: dict[str, Any], seed: int, api_key: str, budget: RequestBudget,
) -> tuple[str, str | None]:
    if model not in GEMINI_FREE_MODELS:
        raise ValueError(f"Model is not allowlisted as free: {model}")
    prompt = (
        "You control a grid navigation environment. Choose exactly one action for this step. "
        'Return only JSON like {"action":"U"}; action must be U, D, L, or R. '
        "Use only the observation. Do not explain.\nOBSERVATION:\n"
        + json.dumps(observation, separators=(",", ":"))
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "seed": seed,
            "responseMimeType": "application/json",
        },
    }
    response = _request_json(
        GEMINI_API_URL.format(model=model), payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers={"x-goog-api-key": api_key}, budget=budget,
    )
    budget.record_token_usage(response.get("usageMetadata"))
    try:
        raw = response["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        raw = json.dumps(response, ensure_ascii=False)
    return raw, parse_action(raw)


def _ask(
    provider: str, host: str, model: str, observation: dict[str, Any], seed: int,
    api_key: str | None, budget: RequestBudget,
) -> tuple[str, str | None]:
    if provider == "ollama":
        return _ask_ollama(host, model, observation, seed, budget)
    if provider == "gemini":
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY in the environment; never pass the key on the command line")
        return _ask_gemini(model, observation, seed, api_key, budget)
    raise ValueError(f"Unsupported provider: {provider}")


def _rollout(
    task: dict[str, Any], provider: str, host: str, model: str, seed: int,
    api_key: str | None, budget: RequestBudget,
) -> dict[str, Any]:
    position = tuple(task["start"])
    actions: list[Any] = []
    observations: list[dict[str, Any]] = []
    terminal = False
    execution_error = None
    request_start = budget.used
    for step in range(task["max_steps"]):
        obs = observe(task, position, step)
        budget.last_usage_tokens = None
        request_started_at = time.perf_counter()
        try:
            raw_response, action = _ask(provider, host, model, obs, seed + step, api_key, budget)
        except (RateLimitError, RequestLimitError, OSError, urllib.error.URLError,
                TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            latency_ms = budget.last_api_latency_ms
            if latency_ms is None:
                latency_ms = round((time.perf_counter() - request_started_at) * 1000, 2)
            observations.append({"observation": obs, "request_error": f"{type(exc).__name__}: {exc}",
                                 "latency_ms": latency_ms, "throttle_wait_ms": budget.last_wait_ms})
            execution_error = f"{type(exc).__name__}: {exc}"
            break
        latency_ms = budget.last_api_latency_ms
        if latency_ms is None:
            latency_ms = round((time.perf_counter() - request_started_at) * 1000, 2)
        observations.append({"observation": obs, "model_response": raw_response,
                             "proposed_action": action, "latency_ms": latency_ms,
                             "throttle_wait_ms": budget.last_wait_ms,
                             "usage_tokens": budget.last_usage_tokens})
        logged_action: Any = action if action is not None else "<invalid_action>"
        actions.append(logged_action)
        if action is None:
            terminal = True
            break
        dx, dy = ACTIONS[action]
        nxt = (position[0] + dx, position[1] + dy)
        if not (0 <= nxt[0] < task["width"] and 0 <= nxt[1] < task["height"]):
            terminal = True
        elif nxt in {tuple(w) for w in task["walls"]}:
            terminal = True
        else:
            position = nxt
            terminal = position == tuple(task["goal"])
        if terminal:
            break
    verdict = verify(task, actions)
    format_valid = bool(actions) and all(action in ACTIONS for action in actions)
    completion_status = _completion_status(execution_error)
    evaluation_class = (
        "accepted" if execution_error is None and verdict["passed"] else
        "policy_failure" if execution_error is None else completion_status
    )
    return {
        "task_id": task["task_id"], "task_seed": task["seed"], "rollout_seed": seed,
        "model": model, "actions": actions, "observations": observations,
        "format_valid": format_valid,
        "generated": any("model_response" in item for item in observations),
        "api_requests": budget.used - request_start,
        "latency_ms": [item["latency_ms"] for item in observations],
        "execution_error": execution_error,
        "completion_status": completion_status,
        "evaluation_class": evaluation_class,
        "verdict": "PASS" if verdict["passed"] else "FAIL",
        "passed": verdict["passed"], "reward": verdict["reward"],
        "rejection_reason": None if verdict["passed"] else verdict["reason"],
        "steps": verdict["steps"],
    }


def _completion_status(error_text: str | None) -> str:
    if error_text is None:
        return "completed"
    if error_text.startswith("RequestLimitError:"):
        return "budget_truncated"
    return "provider_failure"


def _evaluation_summary(runs: list[dict[str, Any]], errors: list[dict[str, Any]]) -> dict[str, Any]:
    def run_status(run: dict[str, Any]) -> str:
        return run.get("completion_status") or _completion_status(run.get("execution_error"))

    completed = [run for run in runs if run_status(run) == "completed"]
    accepted = [run for run in completed if run["passed"]]
    policy_failures = [run for run in completed if not run["passed"]]
    error_classes = [error.get("failure_class") or _completion_status(error.get("error"))
                     for error in errors]
    provider_failures = sum(kind == "provider_failure" for kind in error_classes)
    budget_truncations = sum(kind == "budget_truncated" for kind in error_classes)
    reasons = sorted({run["rejection_reason"] for run in policy_failures})
    completed_rate = round(len(accepted) / len(completed), 6) if completed else None
    observed_rate = round(sum(run["passed"] for run in runs) / len(runs), 6) if runs else None
    return {
        "completed_rollouts": len(completed),
        "partial_rollouts": sum(run_status(run) != "completed" for run in runs),
        "provider_failures": provider_failures,
        "budget_truncations": budget_truncations,
        "policy_failures": len(policy_failures),
        "matched_completed_rollouts": len(completed),
        "matched_completed_accepted": len(accepted),
        "matched_completed_acceptance_rate": completed_rate,
        "pass_rate": completed_rate,
        "observed_verifier_pass_rate_including_partial": observed_rate,
        "policy_rejection_reasons": {
            reason: sum(run["rejection_reason"] == reason for run in policy_failures)
            for reason in reasons
        },
    }


def _status_for_error(error_text: str) -> str:
    if error_text.startswith("RateLimitError:"):
        return "rate_limited"
    if error_text.startswith("AuthenticationError:"):
        return "authentication_error"
    if error_text.startswith("RequestLimitError:"):
        return "request_limit_reached"
    return "stopped_on_error"


def _max_input_tokens_per_minute(events: list[tuple[float, int, int]]) -> int:
    peak = 0
    for index, (start, _, _) in enumerate(events):
        total = 0
        for timestamp, input_tokens, _ in events[index:]:
            if timestamp - start >= 60:
                break
            total += input_tokens
        peak = max(peak, total)
    return peak


def generate_model_dataset(
    task_count: int, attempts_per_task: int, model: str,
    provider: str = "gemini", host: str = DEFAULT_HOST,
    api_key: str | None = None, max_requests: int = DEFAULT_MAX_REQUESTS,
    free_tier_confirmed: bool = False,
    min_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
    request_budget: RequestBudget | None = None,
    task_seed_start: int = 0,
    enforce_worst_case_budget: bool = True,
) -> dict[str, Any]:
    if task_count < 1 or attempts_per_task < 1:
        raise ValueError("task_count and attempts_per_task must be positive")
    worst_case_requests = task_count * attempts_per_task * MAX_STEPS
    if enforce_worst_case_budget and max_requests < worst_case_requests:
        raise ValueError(
            f"max_requests={max_requests} is below worst-case rollout budget {worst_case_requests} "
            f"({task_count} × {attempts_per_task} × {MAX_STEPS} steps)"
        )
    if provider not in {"gemini", "ollama"}:
        raise ValueError("provider must be gemini or ollama")
    if provider == "gemini" and model not in GEMINI_FREE_MODELS:
        raise ValueError(f"Model is not allowlisted as free: {model}")
    if provider == "gemini" and not api_key:
        raise ValueError("Set GEMINI_API_KEY in the environment before calling Gemini")
    if provider == "gemini" and not free_tier_confirmed:
        raise ValueError("Confirm the Gemini project is Free tier with billing disabled")
    runtime = (
        {"provider": "Google Gemini API", "model": model, "key_env": "GEMINI_API_KEY",
         "free_tier_model_allowlisted": True, "api_key_present": bool(api_key)}
        if provider == "gemini" else preflight(host, model)
    )
    budget = request_budget or RequestBudget(max_requests, min_interval_seconds)
    request_start = budget.used
    usage_start = len(budget.usage_events)
    tasks = [make_task(seed) for seed in range(task_seed_start, task_seed_start + task_count)]
    runs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    stopped_reason: str | None = None
    for task in tasks:
        for attempt in range(attempts_per_task):
            rollout_seed = (task["seed"] << 16) + attempt
            try:
                run = _rollout(task, provider, host, model, rollout_seed, api_key, budget)
                latencies_ms.extend(item["latency_ms"] for item in run["observations"])
                if run["generated"]:
                    runs.append(run)
                if not run["execution_error"]:
                    continue
                error_text = run["execution_error"]
                stopped_reason = _status_for_error(error_text)
                errors.append({"task_id": task["task_id"], "task_seed": task["seed"],
                               "rollout_seed": rollout_seed, "error": error_text,
                               "failure_class": _completion_status(error_text),
                               "api_requests": run["api_requests"],
                               "latency_ms": run["latency_ms"][-1] if run["latency_ms"] else None})
                break
            except (RateLimitError, RequestLimitError, OSError, urllib.error.URLError,
                    TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
                errors.append({
                    "task_id": task["task_id"], "task_seed": task["seed"],
                    "rollout_seed": rollout_seed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "failure_class": _completion_status(f"{type(exc).__name__}:"),
                })
                stopped_reason = _status_for_error(f"{type(exc).__name__}:")
                # Stop globally on quota, request cap, or provider error; never retry.
                break
        if stopped_reason:
            break
    accepted = [record for record in runs if record["passed"]]
    rejected = [record for record in runs if not record["passed"]]
    evaluation = _evaluation_summary(runs, errors)
    usage_events = budget.usage_events[usage_start:]
    metrics = {
        "planned": task_count * attempts_per_task,
        "worst_case_requests": worst_case_requests,
        "generated": len(runs),
        "valid": sum(record["format_valid"] for record in runs),
        "accepted": len(accepted), "rejected": len(rejected),
        "runtime_errors": len(errors),
        "api_requests": budget.used - request_start,
        "max_requests": max_requests,
        "global_api_requests": budget.used,
        "global_request_cap": budget.limit,
        "min_interval_seconds": budget.min_interval_seconds,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else None,
        "median_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else None,
        "max_latency_ms": max(latencies_ms) if latencies_ms else None,
        "input_tokens": sum(event[1] for event in usage_events),
        "output_tokens": sum(event[2] for event in usage_events),
        "max_input_tokens_per_60s": _max_input_tokens_per_minute(usage_events),
        **evaluation,
        "rejection_reasons": {
            reason: sum(record["rejection_reason"] == reason for record in rejected)
            for reason in sorted({record["rejection_reason"] for record in rejected})
        },
    }
    return {
        "schema_version": 1,
        "status": stopped_reason or "complete",
        "policy": f"{provider}_json_action_v1", "runtime": runtime,
        "config": {"task_seeds": [task_seed_start, task_seed_start + task_count - 1], "attempts_per_task": attempts_per_task,
                   "max_steps": MAX_STEPS, "temperature": 0.2, "max_requests": budget.limit,
                   "worst_case_requests": worst_case_requests,
                   "min_interval_seconds": budget.min_interval_seconds,
                   "seed_note": "Provider seed is recorded where supported; outputs may vary by provider/runtime."},
        "tasks": tasks, "runs": runs, "accepted": accepted, "rejected": rejected,
        "errors": errors, "metrics": metrics,
    }


def generate_staged_session(
    model: str, api_key: str, free_tier_confirmed: bool,
    session_max_requests: int = DEFAULT_SESSION_REQUESTS,
    min_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
    verified_quota: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run two smoke rollouts, then four new tasks × two attempts under one budget."""
    if session_max_requests > DEFAULT_SESSION_REQUESTS:
        raise ValueError(f"Session request cap cannot exceed {DEFAULT_SESSION_REQUESTS}")
    budget = RequestBudget(session_max_requests, min_interval_seconds)
    phases = []
    smoke = generate_model_dataset(
        1, 2, model, provider="gemini", api_key=api_key, max_requests=48,
        free_tier_confirmed=free_tier_confirmed, request_budget=budget,
        task_seed_start=0,
    )
    phases.append(("smoke", smoke))
    if smoke["status"] == "complete" and smoke["metrics"]["generated"] == 2:
        expansion = generate_model_dataset(
            4, 2, model, provider="gemini", api_key=api_key, max_requests=192,
            free_tier_confirmed=free_tier_confirmed, request_budget=budget,
            task_seed_start=1,
        )
        phases.append(("expansion", expansion))

    runs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    phase_metrics = {}
    for phase_name, phase_data in phases:
        tasks.extend(phase_data["tasks"])
        phase_metrics[phase_name] = phase_data["metrics"]
        for run in phase_data["runs"]:
            run["phase"] = phase_name
            runs.append(run)
        for error in phase_data["errors"]:
            error["phase"] = phase_name
            errors.append(error)
    accepted = [run for run in runs if run["passed"]]
    rejected = [run for run in runs if not run["passed"]]
    latency_values = [
        item["latency_ms"]
        for phase_name, phase_data in phases
        for run in phase_data["runs"]
        for item in run["observations"]
        if item.get("latency_ms") is not None
    ]
    latency_values.extend(
        error["latency_ms"] for error in errors if error.get("latency_ms") is not None
    )
    all_reasons = sorted({run["rejection_reason"] for run in rejected})
    statuses = [phase["status"] for _, phase in phases]
    overall_status = next((status for status in statuses if status != "complete"), "complete")
    metrics = {
        "planned": sum(phase["metrics"]["planned"] for _, phase in phases),
        "worst_case_requests": sum(phase["metrics"]["worst_case_requests"] for _, phase in phases),
        "generated": len(runs), "valid": sum(run["format_valid"] for run in runs),
        "accepted": len(accepted), "rejected": len(rejected),
        "runtime_errors": len(errors), "api_requests": budget.used,
        "max_requests": budget.limit, "requests_remaining": budget.limit - budget.used,
        "min_interval_seconds": budget.min_interval_seconds,
        "max_requests_per_minute": round(60 / budget.min_interval_seconds)
        if budget.min_interval_seconds else None,
        "mean_latency_ms": round(statistics.mean(latency_values), 2) if latency_values else None,
        "median_latency_ms": round(statistics.median(latency_values), 2) if latency_values else None,
        "max_latency_ms": max(latency_values) if latency_values else None,
        "input_tokens": sum(phase["metrics"].get("input_tokens", 0) for _, phase in phases),
        "output_tokens": sum(phase["metrics"].get("output_tokens", 0) for _, phase in phases),
        "max_input_tokens_per_60s": _max_input_tokens_per_minute(budget.usage_events),
        **_evaluation_summary(runs, errors),
        "rejection_reasons": {
            reason: sum(run["rejection_reason"] == reason for run in rejected)
            for reason in all_reasons
        },
    }
    return {
        "schema_version": 1, "status": overall_status,
        "policy": "gemini_json_action_v1",
        "runtime": {"provider": "Google Gemini API", "model": model,
                    "key_env": "GEMINI_API_KEY", "api_key_present": bool(api_key),
                    "free_tier_model_allowlisted": True},
        "provider_quota_reported_by_user": verified_quota or {},
        "config": {"session_request_cap": budget.limit,
                   "reported_quota": verified_quota or {},
                   "smoke": {"tasks": 1, "attempts_per_task": 2, "task_seed": 0,
                             "worst_case_requests": 48},
                   "expansion": {"tasks": 4, "attempts_per_task": 2,
                                 "task_seeds": [1, 4], "worst_case_requests": 192,
                                 "skipped": len(phases) == 1},
                   "min_interval_seconds": budget.min_interval_seconds,
                   "seed_note": "Provider seed is recorded where supported; outputs may vary by provider/runtime."},
        "tasks": tasks, "runs": runs, "accepted": accepted, "rejected": rejected,
        "errors": errors, "metrics": metrics, "phase_metrics": phase_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("gemini", "ollama"), default="gemini")
    parser.add_argument("--staged-session", action="store_true",
                        help="Run 2-rollout smoke, then 5-task/2-attempt expansion under one shared budget")
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Local Ollama host only")
    parser.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    parser.add_argument("--task-seed-start", type=int, default=0)
    parser.add_argument("--allow-partial-budget", action="store_true",
                        help="Allow a request cap below worst-case budget; incomplete rollouts are retained and classified")
    parser.add_argument("--session-max-requests", type=int, default=DEFAULT_SESSION_REQUESTS)
    parser.add_argument("--min-interval-seconds", type=float, default=DEFAULT_MIN_REQUEST_INTERVAL_SECONDS)
    parser.add_argument("--verified-rpm", type=int, default=15)
    parser.add_argument("--verified-tpm", type=int, default=250000)
    parser.add_argument("--verified-rpd", type=int, default=500)
    parser.add_argument(
        "--confirm-free-tier-no-billing", action="store_true",
        help="Confirm the Gemini project is Free tier and has no paid billing enabled",
    )
    parser.add_argument("--output", type=Path, default=Path("data/model_trajectories.json"))
    args = parser.parse_args()
    api_key = os.environ.get("GEMINI_API_KEY")
    if args.provider == "gemini":
        print(f"GEMINI_API_KEY_PRESENT={str(bool(api_key)).lower()}")
    try:
        if args.staged_session:
            if args.provider != "gemini":
                raise ValueError("--staged-session supports Gemini only")
            dataset = generate_staged_session(
                args.model, api_key or "", args.confirm_free_tier_no_billing,
                args.session_max_requests, args.min_interval_seconds,
                {"rpm": args.verified_rpm, "tpm": args.verified_tpm, "rpd": args.verified_rpd},
            )
        else:
            dataset = generate_model_dataset(
                args.tasks, args.attempts, args.model, args.provider, args.host,
                api_key, args.max_requests, args.confirm_free_tier_no_billing,
                args.min_interval_seconds, task_seed_start=args.task_seed_start,
                enforce_worst_case_budget=not args.allow_partial_budget,
            )
    except (OSError, urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
        dataset = {
            "schema_version": 1, "status": "NOT RUN",
            "policy": f"{args.provider}_json_action_v1",
            "runtime": {"host": args.host if args.provider == "ollama" else None,
                        "provider": args.provider, "model": args.model,
                        "key_env": "GEMINI_API_KEY" if args.provider == "gemini" else None,
                        "api_key_present": bool(api_key) if args.provider == "gemini" else None,
                        "free_tier_model_allowlisted": args.model in GEMINI_FREE_MODELS
                        if args.provider == "gemini" else None},
            "provider_quota_reported_by_user": (
                {"rpm": args.verified_rpm, "tpm": args.verified_tpm, "rpd": args.verified_rpd}
                if args.provider == "gemini" else {}),
            "config": {"session_request_cap": args.session_max_requests if args.staged_session else args.max_requests,
                       "min_interval_seconds": args.min_interval_seconds,
                       "smoke": {"tasks": 1, "attempts_per_task": 2, "worst_case_requests": 48}
                       if args.staged_session else None,
                       "expansion": {"tasks": 4, "attempts_per_task": 2, "worst_case_requests": 192,
                                     "skipped": True} if args.staged_session else None},
            "reason": f"{type(exc).__name__}: {exc}",
            "note": "Preflight failed; no model trajectory was generated and no model was downloaded.",
            "runs": [], "accepted": [], "rejected": [], "errors": [],
            "metrics": {"planned": 10 if args.staged_session else args.tasks * args.attempts, "generated": 0,
                        "valid": 0, "accepted": 0, "rejected": 0, "runtime_errors": 0,
                        "api_requests": 0,
                        "max_requests": args.session_max_requests if args.staged_session else args.max_requests,
                        "worst_case_requests": 240 if args.staged_session else args.tasks * args.attempts * MAX_STEPS,
                        "min_interval_seconds": args.min_interval_seconds,
                        "max_requests_per_minute": round(60 / args.min_interval_seconds)
                        if args.min_interval_seconds else None,
                        "mean_latency_ms": None, "median_latency_ms": None, "max_latency_ms": None},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dataset["metrics"], sort_keys=True))
    print(f"Status: {dataset['status']} — {args.output}")


if __name__ == "__main__":
    main()
