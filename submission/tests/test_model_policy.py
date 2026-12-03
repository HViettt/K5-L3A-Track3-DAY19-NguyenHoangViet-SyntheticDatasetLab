import unittest
import urllib.error
import io
from unittest.mock import patch

from model_policy import (
    GEMINI_API_URL, AuthenticationError, ProviderHTTPError, RateLimitError, RequestBudget, _ask_gemini, _ask_ollama,
    _evaluation_summary, _local_url, _request_json, _rollout, generate_model_dataset, generate_staged_session,
    observe, parse_action,
)
from trajectory_lab import MAX_STEPS, make_task


class ModelAdapterTests(unittest.TestCase):
    def test_observation_has_no_reference_or_reward_metadata(self):
        task = make_task(0)
        obs = observe(task, tuple(task["start"]), 0)
        self.assertEqual(set(obs), {
            "position", "goal", "width", "height", "walls", "legal_actions", "step", "max_steps"
        })
        self.assertNotIn("optimal_steps", obs)
        self.assertNotIn("reference_solution", obs)
        self.assertNotIn("reward", obs)

    def test_action_parser_accepts_only_supported_json_actions(self):
        self.assertEqual(parse_action('{"action":"R"}'), "R")
        for invalid in ('R', '{"action":"X"}', '{"action":4}', '{}'):
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse_action(invalid))

    def test_adapter_sends_observation_to_local_runtime(self):
        observation = {"position": [0, 0], "goal": [6, 6], "walls": [], "legal_actions": ["R"]}
        with patch("model_policy._request_json", return_value={"response": '{"action":"R"}'}) as request:
            raw, action = _ask_ollama(
                "http://127.0.0.1:11434", "test-model", observation, 19, RequestBudget(1)
            )
        self.assertEqual((raw, action), ('{"action":"R"}', "R"))
        url, payload = request.call_args.args[:2]
        self.assertEqual(url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(payload["options"]["seed"], 19)
        self.assertNotIn("optimal_steps", payload["prompt"])
        self.assertNotIn("reference_solution", payload["prompt"])

    def test_gemini_adapter_uses_key_header_and_free_model_allowlist(self):
        observation = {"position": [0, 0], "goal": [6, 6], "walls": [], "legal_actions": ["D"]}
        response = {"candidates": [{"content": {"parts": [{"text": '{"action":"D"}'}]}}]}
        with patch("model_policy._request_json", return_value=response) as request:
            raw, action = _ask_gemini(
                "gemini-3.5-flash-lite", observation, 21, "test-secret", RequestBudget(2)
            )
        self.assertEqual((raw, action), ('{"action":"D"}', "D"))
        url, body = request.call_args.args[:2]
        self.assertEqual(url, GEMINI_API_URL.format(model="gemini-3.5-flash-lite"))
        self.assertEqual(request.call_args.kwargs["headers"], {"x-goog-api-key": "test-secret"})
        self.assertEqual(body["generationConfig"]["seed"], 21)
        self.assertNotIn("optimal_steps", body["contents"][0]["parts"][0]["text"])
        self.assertNotIn("test-secret", repr(body))
        with self.assertRaises(ValueError):
            _ask_gemini("paid-model", observation, 21, "test-secret", RequestBudget(1))

    def test_http_429_is_not_retried(self):
        budget = RequestBudget(5)
        error = urllib.error.HTTPError("https://example.invalid", 429, "quota", {}, None)
        with patch("model_policy.urllib.request.urlopen", side_effect=error) as urlopen:
            with self.assertRaises(RateLimitError):
                _request_json("https://example.invalid", {}, budget=budget)
        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(budget.used, 1)

    def test_http_auth_error_stops_without_retry(self):
        error = urllib.error.HTTPError("https://example.invalid", 401, "unauthorized", {}, None)
        with patch("model_policy.urllib.request.urlopen", side_effect=error) as urlopen:
            with self.assertRaises(AuthenticationError):
                _request_json("https://example.invalid", {})
        self.assertEqual(urlopen.call_count, 1)

    def test_http_400_keeps_sanitized_provider_diagnostic(self):
        secret = "test-api-key-should-not-leak"
        body = ('{"error":{"code":400,"status":"INVALID_ARGUMENT",'
                '"message":"Invalid request for ' + secret + '"}}').encode()
        error = urllib.error.HTTPError("https://example.invalid", 400, "bad request", {}, io.BytesIO(body))
        with patch("model_policy.urllib.request.urlopen", side_effect=error) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "INVALID_ARGUMENT") as raised:
                _request_json("https://example.invalid", {}, headers={"x-goog-api-key": secret})
        self.assertNotIn(secret, str(raised.exception))
        self.assertIn("[REDACTED]", str(raised.exception))
        self.assertEqual(urlopen.call_count, 1)

    def test_request_budget_spaces_calls_by_six_seconds(self):
        budget = RequestBudget(2, min_interval_seconds=6)
        with patch("model_policy.time.monotonic", side_effect=[10.0, 11.0, 16.0]), \
             patch("model_policy.time.sleep") as sleep:
            budget.reserve()
            budget.reserve()
        sleep.assert_called_once_with(5.0)
        self.assertEqual(budget.used, 2)

    def test_partial_rollout_is_retained_when_quota_stops_run(self):
        task = make_task(0)
        def respond(_provider, _host, _model, observation, _seed, _key, _budget):
            if observation["step"] == 0:
                return '{"action":"R"}', "R"
            raise RateLimitError("HTTP 429")

        with patch("model_policy._ask", side_effect=respond):
            run = _rollout(task, "gemini", "", "gemini-3.5-flash-lite", 19, "key", RequestBudget(2))
        self.assertTrue(run["generated"])
        self.assertEqual(run["actions"], ["R"])
        self.assertFalse(run["passed"])
        self.assertEqual(run["rejection_reason"], "goal_not_reached")
        self.assertTrue(run["execution_error"].startswith("RateLimitError"))

    def test_dataset_stops_globally_after_429(self):
        def respond(_provider, _host, _model, observation, _seed, _key, budget):
            budget.reserve()
            if observation["step"] == 0:
                return '{"action":"R"}', "R"
            raise RateLimitError("HTTP 429")

        with patch("model_policy._ask", side_effect=respond):
            dataset = generate_model_dataset(
                5, 3, "gemini-3.5-flash-lite", api_key="test-key", max_requests=5 * 3 * MAX_STEPS,
                free_tier_confirmed=True, min_interval_seconds=0,
            )
        self.assertEqual(dataset["status"], "rate_limited")
        self.assertEqual(dataset["metrics"]["api_requests"], 2)
        self.assertEqual(dataset["metrics"]["generated"], 1)
        self.assertEqual(dataset["metrics"]["runtime_errors"], 1)
        self.assertEqual(dataset["runs"][0]["rejection_reason"], "goal_not_reached")
        self.assertEqual(dataset["metrics"]["worst_case_requests"], 5 * 3 * MAX_STEPS)
        self.assertIsNotNone(dataset["metrics"]["mean_latency_ms"])

    def test_provider_interrupted_partial_is_excluded_from_completed_acceptance(self):
        def respond(_provider, _host, _model, observation, _seed, _key, budget):
            budget.reserve()
            if observation["step"] == 0:
                return '{"action":"R"}', "R"
            raise ProviderHTTPError("HTTP 503: UNAVAILABLE")

        with patch("model_policy._ask", side_effect=respond):
            dataset = generate_model_dataset(
                1, 1, "gemini-3.5-flash-lite", api_key="test-key", max_requests=24,
                free_tier_confirmed=True, min_interval_seconds=0,
            )
        run = dataset["runs"][0]
        metrics = dataset["metrics"]
        self.assertEqual(run["completion_status"], "provider_failure")
        self.assertEqual(run["evaluation_class"], "provider_failure")
        self.assertEqual(run["rejection_reason"], "goal_not_reached")
        self.assertEqual(metrics["provider_failures"], 1)
        self.assertEqual(metrics["policy_failures"], 0)
        self.assertEqual(metrics["partial_rollouts"], 1)
        self.assertEqual(metrics["matched_completed_rollouts"], 0)
        self.assertIsNone(metrics["matched_completed_acceptance_rate"])

    def test_legacy_provider_partial_is_classified_from_execution_error(self):
        legacy_run = {"passed": False, "rejection_reason": "goal_not_reached",
                      "execution_error": "ProviderHTTPError: HTTP 503: UNAVAILABLE"}
        legacy_error = {"error": legacy_run["execution_error"]}
        result = _evaluation_summary([legacy_run], [legacy_error])
        self.assertEqual(result["provider_failures"], 1)
        self.assertEqual(result["policy_failures"], 0)
        self.assertEqual(result["partial_rollouts"], 1)
        self.assertIsNone(result["matched_completed_acceptance_rate"])

    def test_completed_verifier_failure_is_counted_as_policy_failure(self):
        with patch("model_policy._ask", return_value=("not-json", None)):
            dataset = generate_model_dataset(
                1, 1, "gemini-3.5-flash-lite", api_key="test-key", max_requests=24,
                free_tier_confirmed=True, min_interval_seconds=0,
            )
        run = dataset["runs"][0]
        metrics = dataset["metrics"]
        self.assertEqual(run["completion_status"], "completed")
        self.assertEqual(run["evaluation_class"], "policy_failure")
        self.assertEqual(run["rejection_reason"], "unknown_action")
        self.assertEqual(metrics["provider_failures"], 0)
        self.assertEqual(metrics["policy_failures"], 1)
        self.assertEqual(metrics["matched_completed_rollouts"], 1)
        self.assertEqual(metrics["matched_completed_acceptance_rate"], 0.0)

    def test_request_budget_covers_every_possible_step(self):
        with self.assertRaisesRegex(ValueError, "worst-case rollout budget 48"):
            generate_model_dataset(
                2, 1, "gemini-3.5-flash-lite", api_key="test-key", max_requests=47,
                free_tier_confirmed=True,
            )

    def test_staged_session_shares_240_request_cap_and_seed_range(self):
        def respond(_provider, _host, _model, _observation, _seed, _key, budget):
            budget.reserve()
            return '{"action":"R"}', "R"

        with patch("model_policy._ask", side_effect=respond):
            data = generate_staged_session(
                "gemini-3.5-flash-lite", "test-key", True,
                session_max_requests=240, min_interval_seconds=0,
                verified_quota={"rpm": 15, "tpm": 250000, "rpd": 500},
            )
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["metrics"]["planned"], 10)
        self.assertEqual(data["metrics"]["generated"], 10)
        self.assertEqual(data["metrics"]["api_requests"], sum(r["api_requests"] for r in data["runs"]))
        self.assertLessEqual(data["metrics"]["api_requests"], 240)
        self.assertEqual({t["seed"] for t in data["tasks"]}, {0, 1, 2, 3, 4})
        self.assertEqual(data["metrics"]["worst_case_requests"], 240)

    def test_remote_api_hosts_are_blocked(self):
        with self.assertRaises(ValueError):
            _local_url("https://example.com", "/api/tags")

    def test_gemini_requires_explicit_free_project_confirmation(self):
        with self.assertRaisesRegex(ValueError, "Free tier with billing disabled"):
            generate_model_dataset(
                1, 1, "gemini-3.5-flash-lite", api_key="test-key", max_requests=MAX_STEPS
            )


if __name__ == "__main__":
    unittest.main()
