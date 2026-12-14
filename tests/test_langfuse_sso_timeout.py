"""A slow answer from the identity provider does not fail a Langfuse sign-in.

Langfuse signs users in with NextAuth, which gives each of its calls to the
identity provider (discovery, token, keys) 3.5 seconds. One slow answer, for
example a DNS lookup that is retried after 5 seconds, fails the sign-in: the
user lands back on the sign-in page. Langfuse reads a longer limit from
AUTH_SSO_TIMEOUT (milliseconds).

End-to-end test, fresh install (2026-12-11): two of three Cognito
sign-ins to Langfuse failed this way ("no Langfuse session after callback
(landed on /auth/sign-in)"), each about 4 seconds slower than a sign-in that
works; the third, and the same check in the other jobs, passed. The run kept
no Langfuse log, so the 3.5 s limit is the likely cause, not a proven one.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VALUES = ROOT / "platform/services/langfuse/helm-values.yaml"
# Longer than two resolver retries (5 s each), shorter than a browser gives up.
MIN_MS, MAX_MS = 12_000, 30_000


def test_langfuse_waits_longer_than_a_dns_retry_for_the_identity_provider():
    env = yaml.safe_load(VALUES.read_text(encoding="utf-8"))["langfuse"]["additionalEnv"]
    timeout = next((e for e in env if e["name"] == "AUTH_SSO_TIMEOUT"), None)
    assert timeout is not None, "AUTH_SSO_TIMEOUT is not set: NextAuth's 3.5 s limit applies"
    assert isinstance(timeout["value"], str)    # an env value must be a string
    assert MIN_MS <= int(timeout["value"]) <= MAX_MS
