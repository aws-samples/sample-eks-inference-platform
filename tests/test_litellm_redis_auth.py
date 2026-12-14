"""LiteLLM's Redis asks for a password.

Redis holds the rate-limit counters every LiteLLM replica shares
(litellm-scaling.yaml). The NetworkPolicy lets only LiteLLM's pods reach it;
the password is the second lock: a pod that gets past the policy still cannot
read or reset the counters.

- Terraform generates the password (like the other platform secrets) into the
  Secret litellm-redis-auth, key `password`, in ai-platform.
- redis-server starts with --requirepass from that Secret; its probes send an
  authenticated PING.
- LiteLLM reads REDIS_PASSWORD with REDIS_HOST / REDIS_PORT (litellm/_redis.py,
  _get_redis_env_kwarg_mapping, v1.108.30) from the same key.
- The reference is not optional: `platformctl upgrade` applies Terraform before
  it pushes, and a pod whose Secret is missing waits (the old pods keep
  serving). An optional one would start Redis with the literal "$(REDIS_PASSWORD)".
- Redis rolls in an earlier Argo CD sync wave than LiteLLM: a LiteLLM pod checks
  Redis once at start, and one that met the old Redis (no password) would keep
  its counters to itself for its whole life.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "platform" / "services" / "litellm"
CAP = ROOT / "terraform" / "30.eks" / "30.cluster" / "capabilities.tf"
SECRET, KEY = "litellm-redis-auth", "password"


def docs() -> list[dict]:
    out = []
    for f in sorted(DIR.glob("*.yaml")):
        out += [d for d in yaml.safe_load_all(f.read_text(encoding="utf-8")) if d]
    return out


def one(kind: str, name: str) -> dict:
    found = [d for d in docs() if d["kind"] == kind and d["metadata"]["name"] == name]
    assert len(found) == 1, (kind, name, len(found))
    return found[0]


def container(deploy: dict, name: str) -> dict:
    return next(c for c in deploy["spec"]["template"]["spec"]["containers"] if c["name"] == name)


def env_from_secret(c: dict) -> dict[str, dict]:
    return {e["name"]: e["valueFrom"]["secretKeyRef"] for e in c.get("env", [])
            if "secretKeyRef" in e.get("valueFrom", {})}


def _resource(text: str, kind: str, name: str) -> str:
    start = text.index(f'resource "{kind}" "{name}" {{')
    depth, i = 0, text.index("{", start)
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start:j + 1]
    raise AssertionError(f"unbalanced braces in {kind}.{name}")


class TestRedis:
    def redis(self) -> dict:
        return container(one("Deployment", "litellm-redis"), "redis")

    def test_the_password_comes_from_the_secret(self):
        ref = env_from_secret(self.redis())["REDIS_PASSWORD"]
        assert ref == {"name": SECRET, "key": KEY}            # not optional

    def test_redis_requires_it(self):
        args = self.redis()["args"]
        i = args.index("--requirepass")
        assert args[i + 1] == "$(REDIS_PASSWORD)"

    def test_the_probes_authenticate(self):
        c = self.redis()
        env = {e["name"]: e for e in c["env"]}
        auth = env["REDISCLI_AUTH"]
        assert auth.get("value") == "$(REDIS_PASSWORD)" or \
            auth.get("valueFrom", {}).get("secretKeyRef") == {"name": SECRET, "key": KEY}
        names = [e["name"] for e in c["env"]]
        if "value" in auth:   # $(VAR) expands only from variables defined before it
            assert names.index("REDIS_PASSWORD") < names.index("REDISCLI_AUTH")
        for probe in ("readinessProbe", "livenessProbe"):
            p = c[probe]
            assert "tcpSocket" not in p, probe                   # a port answers without a password
            cmd = " ".join(p["exec"]["command"])
            assert "redis-cli" in cmd and "ping" in cmd and "PONG" in cmd, (probe, cmd)
            assert "-a " not in cmd, "the password stays out of the process list"
            assert p["timeoutSeconds"] >= 2, probe

    def test_redis_rolls_before_litellm(self):
        wave = lambda d: int(d["metadata"].get("annotations", {}).get("argocd.argoproj.io/sync-wave", "0"))  # noqa: E731
        assert wave(one("Deployment", "litellm-redis")) < wave(one("Deployment", "litellm"))

    def test_the_wave_is_not_on_the_pod_template(self):
        tpl = one("Deployment", "litellm-redis")["spec"]["template"]["metadata"]
        assert "argocd.argoproj.io/sync-wave" not in tpl.get("annotations", {})


class TestLiteLLM:
    def test_litellm_gets_the_same_key(self):
        c = container(one("Deployment", "litellm"), "litellm")
        assert env_from_secret(c)["REDIS_PASSWORD"] == {"name": SECRET, "key": KEY}
        env = {e["name"]: e.get("value") for e in c["env"]}
        assert env["REDIS_HOST"] == "litellm-redis" and env["REDIS_PORT"] == "6379"
        assert "REDIS_URL" not in env      # a URL would need the password escaped


class TestTerraform:
    def test_a_password_is_generated_like_the_other_platform_secrets(self):
        text = CAP.read_text(encoding="utf-8")
        pw = _resource(text, "random_password", "litellm_redis")
        assert "count   = local.capabilities.gitops ? 1 : 0" in pw
        assert re.search(r"special\s*=\s*false", pw)
        assert int(re.search(r"length\s*=\s*(\d+)", pw).group(1)) >= 32

    def test_the_secret_holds_it_in_ai_platform(self):
        sec = _resource(CAP.read_text(encoding="utf-8"), "kubernetes_secret", "litellm_redis_auth")
        assert "count = local.capabilities.gitops ? 1 : 0" in sec
        assert f'name      = "{SECRET}"' in sec and 'namespace = "ai-platform"' in sec
        assert re.search(rf"{KEY}\s*=\s*random_password\.litellm_redis\[0\]\.result", sec)
        assert "depends_on = [kubernetes_namespace.ai_platform]" in sec
