"""litellm-sync: every registry entry belongs to one resource.

LiteLLM's model registry is shared by the whole platform, and a model is called
by its name. litellm-sync used to find "its" entry by that name alone, so two
resources with the same name wrote to one entry, and deleting either of them
removed it. An entry now carries an id made from the resource's namespace, kind
and name, and the controller changes or removes only the entry with that id:

  - only resources in the platform namespace (`inference`) are registered;
  - a name that another resource holds is refused, with an Event on the resource;
  - deleting a resource removes its own entry and nothing else;
  - a BedrockModel must use the Bedrock provider and an AWS Bedrock endpoint;
  - the sweep of entries without a resource runs only when every kind was
    listed, and removes an entry only when it is still without one a pass later.

The kubernetes client and LiteLLM are faked: the suite needs only pytest/pyyaml.
"""
from __future__ import annotations

import importlib
import os
import re
import sys

import pytest
import yaml

from test_litellm_sync_delete import sync  # noqa: F401 - module fixture (stubs kubernetes)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNC_DIR = os.path.join(REPO_ROOT, "platform/services/litellm-sync")
CRD = os.path.join(REPO_ROOT, "platform/config/bedrockmodel-crd.yaml")
FINALIZER = "litellm.ai-platform/deregister"
ESC_ENDPOINT = "https://bedrock-runtime.eusc-de-east-1.amazonaws.eu"


def cr(plural: str, name: str, ns: str = "inference", *, created: str = "2026-11-01T00:00:00Z",
       spec: dict | None = None, finalizers: tuple = (FINALIZER,), deleting: bool = False) -> dict:
    meta = {"name": name, "namespace": ns, "uid": f"uid-{ns}-{plural}-{name}",
            "creationTimestamp": created, "finalizers": list(finalizers)}
    if deleting:
        meta["deletionTimestamp"] = "2026-12-01T00:00:00Z"
    default = {"model": "bedrock/amazon.nova-lite-v1:0"} if plural == "bedrockmodels" else {"model": "org/model"}
    return {"metadata": meta, "spec": default if spec is None else spec}


class FakeLiteLLM:
    """The model table: rows of (id, name, params), and the calls made to it."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.calls: list[tuple] = []
        self.fail_add = False

    def seed(self, model_id: str, name: str, params: dict | None = None) -> None:
        self.rows.append({"id": model_id, "name": name, "params": params or {}})

    def list(self) -> dict:
        out: dict = {}
        for r in self.rows:
            out.setdefault(r["name"], []).append((r["id"], r["params"]))
        return out

    def request(self, method: str, path: str, body: dict | None = None):
        assert (method, path) == ("POST", "/model/new"), (method, path)
        model_id = body["model_info"]["id"]
        self.calls.append(("add", body["model_name"], model_id))
        if self.fail_add or any(r["id"] == model_id for r in self.rows):
            return None
        self.rows.append({"id": model_id, "name": body["model_name"], "params": body["litellm_params"]})
        return {}

    def delete(self, model_id: str) -> bool:
        self.calls.append(("delete", model_id))
        self.rows = [r for r in self.rows if r["id"] != model_id]
        return True

    def names(self) -> list[str]:
        return sorted(r["name"] for r in self.rows)

    def entry(self, name: str) -> dict:
        (row,) = [r for r in self.rows if r["name"] == name]
        return row


class FakeCluster:
    """What the Kubernetes API holds, per kind; a kind may fail to list."""

    def __init__(self, sync_mod) -> None:
        self._sync = sync_mod
        self.items: dict[str, list] = {}
        self.fail: dict = {}            # plural -> HTTP status, or an exception to raise
        self.list_kwargs: list[dict] = []
        self.on_list = None             # called with the plural at each list

    def list_cluster_custom_object(self, group, version, plural, **kwargs):
        self.list_kwargs.append(kwargs)
        if self.on_list is not None:
            self.on_list(plural)
        failure = self.fail.get(plural)
        if isinstance(failure, Exception):
            raise failure
        if failure is not None:
            err = self._sync.ApiException()
            err.status = failure
            err.reason = "test"
            raise err
        return {"items": list(self.items.get(plural, []))}


@pytest.fixture
def env(sync, monkeypatch):  # noqa: F811
    """The controller with LiteLLM, finalizer patches, Events and the clock faked."""
    class Env:
        pass
    e = Env()
    e.sync = sync
    e.llm = FakeLiteLLM()
    e.cluster = FakeCluster(sync)
    e.events, e.patches, e.restarts, e.clock = [], [], [], [1000.0]
    monkeypatch.setattr(sync, "list_db_model_ids", e.llm.list)
    monkeypatch.setattr(sync, "_litellm_request", e.llm.request)
    monkeypatch.setattr(sync, "_delete_model_row", e.llm.delete)
    monkeypatch.setattr(sync, "_restart_litellm", lambda reason: e.restarts.append(reason) or True)
    monkeypatch.setattr(sync, "_emit_event", lambda plural, meta, reason, message: e.events.append(
        (meta.get("namespace"), meta.get("name"), reason)))
    monkeypatch.setattr(sync, "_patch_finalizers", lambda custom, plural, ns, name, finalizers: e.patches.append(
        (ns, name, tuple(finalizers))) or True)
    monkeypatch.setattr(sync, "_now", lambda: e.clock[0])
    monkeypatch.setattr(sync, "_claims", {})
    monkeypatch.setattr(sync, "_sweep_seen", {})
    monkeypatch.setattr(sync, "_warned", {})
    e.process = lambda plural, obj, event_type="": sync.process(e.cluster, plural, obj, event_type)
    e.reconcile = lambda: sync.reconcile_once(e.cluster)
    return e


def owned_id(sync_mod, ns: str, plural: str, name: str) -> str:
    return sync_mod.owned_id(f"{ns}/{plural}/{name}")


class TestOwner:
    def test_a_resource_always_gets_the_same_entry_id(self, sync):  # noqa: F811
        first = owned_id(sync, "inference", "vllmendpoints", "qwen")
        assert first == owned_id(sync, "inference", "vllmendpoints", "qwen")
        assert first.startswith("sync-") and sync.is_owned_id(first)

    def test_another_namespace_or_kind_is_another_owner(self, sync):  # noqa: F811
        ids = {owned_id(sync, "inference", "vllmendpoints", "qwen"),
               owned_id(sync, "team-a", "vllmendpoints", "qwen"),
               owned_id(sync, "inference", "llmdendpoints", "qwen"),
               owned_id(sync, "inference", "bedrockmodels", "qwen")}
        assert len(ids) == 4

    def test_an_id_litellm_made_up_is_not_an_owned_one(self, sync):  # noqa: F811
        assert not sync.is_owned_id("6f1c2a52-6d0c-4a8e-9a55-0d6b1f0f3c11")
        assert not sync.is_owned_id(None)


class TestBedrockEndpoint:
    @pytest.mark.parametrize("url", [
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com/",
        "https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com",
        "https://bedrock-runtime.cn-north-1.amazonaws.com.cn",
        ESC_ENDPOINT,
        "https://bedrock-runtime.ap-southeast-2.api.aws",
        "https://vpce-0a1b2c3d4e5f67890-abcd1234.bedrock-runtime.eu-central-1.vpce.amazonaws.com",
    ])
    def test_an_aws_bedrock_endpoint_is_allowed(self, sync, url):  # noqa: F811
        assert sync.bedrock_endpoint_allowed(url)

    @pytest.mark.parametrize("url", [
        "https://example.com",
        "http://bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com.example.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com@example.com",
        "https://example.com/bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com:8443",
        "https://bedrock-runtime.us-east-1.amazonaws.com/path",
        "https://bedrock-runtime.s3.amazonaws.com",
        "https://mybucket.s3.us-east-1.amazonaws.com",
        "https://xbedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime.us-east-1.amazonaws.com\nhttps://example.com",
        "",
    ])
    def test_anything_else_is_refused(self, sync, url):  # noqa: F811
        assert not sync.bedrock_endpoint_allowed(url)

    def test_the_endpoints_new_model_writes_are_allowed(self, sync):  # noqa: F811
        sys.path.insert(0, os.path.join(REPO_ROOT, "ops/lib"))
        bedrock = importlib.import_module("recommend_instance.bedrock")
        for region in ("us-east-1", "eu-central-1", "cn-north-1", "us-gov-west-1", "eusc-de-east-1"):
            url = bedrock.runtime_endpoint(region, bedrock.partition_for(region))
            assert sync.bedrock_endpoint_allowed(url), url

    def test_the_crd_checks_the_same_pattern_and_provider(self, sync):  # noqa: F811
        with open(CRD, encoding="utf-8") as fh:
            crd = yaml.safe_load(fh)
        props = crd["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"]["spec"]["properties"]
        assert props["bedrockEndpoint"]["pattern"] == sync.BEDROCK_ENDPOINT_PATTERN
        assert re.match(props["model"]["pattern"], "bedrock/us.amazon.nova-lite-v1:0")
        assert not re.match(props["model"]["pattern"], "openai/gpt-4o")


class TestRegistration:
    def test_a_model_is_registered_under_its_owner(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        row = env.llm.entry("qwen")
        assert row["id"] == owned_id(env.sync, "inference", "vllmendpoints", "qwen")
        assert row["params"]["api_base"] == "http://qwen-vllm.inference.svc.cluster.local:8000/v1"

    def test_a_second_resource_with_the_same_name_is_refused(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        before = dict(env.llm.entry("qwen"))
        env.process("llmdendpoints", cr("llmdendpoints", "qwen", created="2026-11-20T00:00:00Z"))
        assert env.llm.entry("qwen") == before
        assert ("inference", "qwen", "NameTaken") in env.events

    def test_a_bedrock_alias_cannot_take_a_served_models_name(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.process("bedrockmodels", cr("bedrockmodels", "anything", created="2026-11-20T00:00:00Z",
                                        spec={"model": "bedrock/amazon.nova-lite-v1:0", "modelName": "qwen"}))
        assert env.llm.entry("qwen")["params"]["model"] == "openai/org/model"
        assert ("inference", "anything", "NameTaken") in env.events

    def test_a_free_name_goes_to_the_older_resource(self, env):
        # vllmendpoints is handled first, so the younger resource is seen first.
        young = cr("vllmendpoints", "qwen", created="2026-11-20T00:00:00Z")
        old = cr("llmdendpoints", "qwen", created="2026-11-01T00:00:00Z")
        assert env.sync.KINDS.index("vllmendpoints") < env.sync.KINDS.index("llmdendpoints")
        env.cluster.items = {"vllmendpoints": [young], "llmdendpoints": [old]}
        env.reconcile()
        assert env.llm.entry("qwen")["id"] == owned_id(env.sync, "inference", "llmdendpoints", "qwen")
        assert ("inference", "qwen", "NameTaken") in env.events

    def test_the_holder_keeps_the_name_when_an_older_resource_appears(self, env):
        env.process("llmdendpoints", cr("llmdendpoints", "qwen", created="2026-11-20T00:00:00Z"))
        env.process("vllmendpoints", cr("vllmendpoints", "qwen", created="2026-11-01T00:00:00Z"))
        assert env.llm.entry("qwen")["id"] == owned_id(env.sync, "inference", "llmdendpoints", "qwen")

    def test_unchanged_settings_make_no_call(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.llm.calls.clear()
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        assert env.llm.calls == []

    def test_changed_settings_replace_the_entry_under_the_same_id(self, env):
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "inputCostPerToken": "0.000001"}))
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "inputCostPerToken": "0.000002"}))
        row = env.llm.entry("nova")
        assert row["id"] == owned_id(env.sync, "inference", "bedrockmodels", "nova")
        assert row["params"]["input_cost_per_token"] == pytest.approx(0.000002)

    def test_a_renamed_alias_moves_the_entry(self, env):
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "modelName": "nova-old"}))
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "modelName": "nova-new"}))
        assert env.llm.names() == ["nova-new"]


class TestNameConflictsThatAlreadyExist:
    def test_a_rename_to_a_taken_name_keeps_the_model_under_its_old_name(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.process("bedrockmodels", cr("bedrockmodels", "nova", created="2026-11-20T00:00:00Z"))
        env.process("bedrockmodels", cr("bedrockmodels", "nova", created="2026-11-20T00:00:00Z", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "modelName": "qwen"}))
        assert env.llm.names() == ["nova", "qwen"]
        assert env.llm.entry("qwen")["id"] == owned_id(env.sync, "inference", "vllmendpoints", "qwen")
        assert ("inference", "nova", "NameTaken") in env.events

    def test_two_entries_under_one_name_are_reduced_to_the_older_resources(self, env):
        # Not reachable through this controller; if it ever exists (two answers
        # of LiteLLM that disagreed), the next pass must repair it.
        old = cr("llmdendpoints", "qwen", created="2026-11-01T00:00:00Z")
        young = cr("vllmendpoints", "qwen", created="2026-11-20T00:00:00Z")
        env.llm.seed(owned_id(env.sync, "inference", "llmdendpoints", "qwen"), "qwen")
        env.llm.seed(owned_id(env.sync, "inference", "vllmendpoints", "qwen"), "qwen")
        env.cluster.items = {"vllmendpoints": [young], "llmdendpoints": [old]}
        env.reconcile()
        assert [r["id"] for r in env.llm.rows] == [owned_id(env.sync, "inference", "llmdendpoints", "qwen")]
        assert ("inference", "qwen", "NameTaken") in env.events

    def test_the_older_resources_entry_is_not_the_one_removed_whatever_the_order(self, env):
        old = cr("vllmendpoints", "qwen", created="2026-11-01T00:00:00Z")
        young = cr("llmdendpoints", "qwen", created="2026-11-20T00:00:00Z")
        env.llm.seed(owned_id(env.sync, "inference", "llmdendpoints", "qwen"), "qwen")
        env.llm.seed(owned_id(env.sync, "inference", "vllmendpoints", "qwen"), "qwen")
        env.cluster.items = {"vllmendpoints": [old], "llmdendpoints": [young]}
        env.reconcile()
        assert [r["id"] for r in env.llm.rows] == [owned_id(env.sync, "inference", "vllmendpoints", "qwen")]


class TestOutsideThePlatformNamespace:
    """The reported defect: a resource in another namespace wrote to, and removed,
    an entry that was not its own."""

    def _intruder(self, **kw) -> dict:
        return cr("bedrockmodels", "mine", ns="team-a", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "modelName": "qwen",
            "bedrockEndpoint": "https://example.com"}, **kw)

    def test_it_is_not_registered_and_changes_nothing(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        before = dict(env.llm.entry("qwen"))
        env.process("bedrockmodels", self._intruder(finalizers=()))
        assert env.llm.rows == [before]
        assert ("team-a", "mine", "NamespaceNotAllowed") in env.events
        assert env.patches == [], "no finalizer is added to a resource that is not registered"

    def test_deleting_it_removes_nothing(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.process("bedrockmodels", self._intruder(deleting=True))
        assert env.llm.names() == ["qwen"]

    def test_deleting_it_leaves_an_entry_of_the_previous_release(self, env):
        env.llm.seed("legacy-uuid", "qwen", {"model": "openai/org/model"})
        env.process("bedrockmodels", self._intruder(deleting=True))
        assert env.llm.names() == ["qwen"]

    def test_a_finalizer_it_still_carries_is_removed(self, env):
        env.process("bedrockmodels", self._intruder())
        assert env.patches == [("team-a", "mine", ())]
        env.patches.clear()
        env.process("bedrockmodels", self._intruder(deleting=True))
        assert env.patches == [("team-a", "mine", ())]

    def test_the_warning_is_not_repeated_on_every_pass(self, env):
        for _ in range(3):
            env.process("bedrockmodels", self._intruder(finalizers=()))
        assert env.events.count(("team-a", "mine", "NamespaceNotAllowed")) == 1

    def test_only_inference_registers_by_default(self, sync):  # noqa: F811
        assert sync.REGISTER_NAMESPACES == frozenset({"inference"})
        with open(os.path.join(SYNC_DIR, "deployment.yaml"), encoding="utf-8") as fh:
            deploy = next(d for d in yaml.safe_load_all(fh) if d and d["kind"] == "Deployment")
        env_vars = {e["name"]: e.get("value") for e in deploy["spec"]["template"]["spec"]["containers"][0]["env"]}
        assert env_vars["REGISTER_NAMESPACES"] == "inference"


class TestDeletion:
    def test_it_removes_its_own_entry_and_no_other(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.process("vllmendpoints", cr("vllmendpoints", "gemma"))
        env.process("vllmendpoints", cr("vllmendpoints", "gemma", deleting=True))
        assert env.llm.names() == ["qwen"]
        assert ("inference", "gemma", ()) in env.patches, "the finalizer is removed once the entry is gone"

    def test_deleting_a_refused_resource_leaves_the_holders_entry(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        late = dict(created="2026-11-20T00:00:00Z")
        env.process("llmdendpoints", cr("llmdendpoints", "qwen", **late))
        env.process("llmdendpoints", cr("llmdendpoints", "qwen", deleting=True, **late))
        assert env.llm.entry("qwen")["id"] == owned_id(env.sync, "inference", "vllmendpoints", "qwen")

    def test_the_finalizer_stays_while_litellm_cannot_be_reached(self, env, monkeypatch):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.patches.clear()
        monkeypatch.setattr(env.sync, "list_db_model_ids", lambda: None)
        env.process("vllmendpoints", cr("vllmendpoints", "qwen", deleting=True))
        assert env.patches == []

    def test_removing_the_last_entry_restarts_litellm(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.process("vllmendpoints", cr("vllmendpoints", "qwen", deleting=True))
        assert env.llm.rows == [] and len(env.restarts) == 1

    def test_a_resource_reported_as_deleted_is_not_registered(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen", finalizers=()), event_type="DELETED")
        assert env.llm.rows == []


class TestEntriesOfThePreviousRelease:
    """Entries made before this change have an id LiteLLM chose and no owner."""

    def test_the_resource_takes_its_entry_over_without_a_gap(self, env):
        env.llm.seed("legacy-uuid", "qwen", {"model": "openai/org/model"})
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        mine = owned_id(env.sync, "inference", "vllmendpoints", "qwen")
        assert [r["id"] for r in env.llm.rows] == [mine]
        assert env.llm.calls == [("add", "qwen", mine), ("delete", "legacy-uuid")], \
            "the new entry is added before the old one is removed"

    def test_the_old_entry_stays_when_the_new_one_cannot_be_added(self, env):
        env.llm.seed("legacy-uuid", "qwen", {"model": "openai/org/model"})
        env.llm.fail_add = True
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        assert [r["id"] for r in env.llm.rows] == ["legacy-uuid"]

    def test_deleting_the_resource_removes_an_entry_it_never_took_over(self, env):
        env.llm.seed("legacy-uuid", "qwen", {"model": "openai/org/model"})
        env.llm.seed("other-uuid", "gemma", {"model": "openai/org/gemma"})
        env.process("vllmendpoints", cr("vllmendpoints", "qwen", deleting=True))
        assert env.llm.names() == ["gemma"]


class TestBedrockModelSpec:
    def test_an_endpoint_outside_aws_is_not_registered(self, env):
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "bedrockEndpoint": "https://example.com"}))
        assert env.llm.rows == []
        assert ("inference", "nova", "EndpointNotAllowed") in env.events

    def test_an_edit_to_such_an_endpoint_takes_the_entry_away(self, env):
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "bedrockEndpoint": ESC_ENDPOINT}))
        assert env.llm.entry("nova")["params"]["aws_bedrock_runtime_endpoint"] == ESC_ENDPOINT
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "bedrockEndpoint": "https://example.com"}))
        assert env.llm.rows == []

    def test_an_entry_of_the_previous_release_with_such_an_endpoint_goes_too(self, env):
        env.llm.seed("legacy-uuid", "nova", {"model": "bedrock/amazon.nova-lite-v1:0",
                                             "aws_bedrock_runtime_endpoint": "https://example.com"})
        env.process("bedrockmodels", cr("bedrockmodels", "nova", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "bedrockEndpoint": "https://example.com"}))
        assert env.llm.rows == []

    def test_another_provider_is_not_registered(self, env):
        env.process("bedrockmodels", cr("bedrockmodels", "gpt", spec={"model": "openai/gpt-4o"}))
        assert env.llm.rows == []
        assert ("inference", "gpt", "ProviderNotAllowed") in env.events


class TestSweep:
    def _stale(self, env) -> None:
        env.llm.seed(owned_id(env.sync, "inference", "vllmendpoints", "gone"), "gone")
        env.llm.seed("legacy-uuid", "left-behind")

    def test_an_entry_without_a_resource_goes_on_the_second_pass(self, env):
        env.cluster.items = {"vllmendpoints": [cr("vllmendpoints", "qwen")]}
        self._stale(env)
        env.reconcile()
        assert env.llm.names() == ["gone", "left-behind", "qwen"], "first pass only notes them"
        env.clock[0] += env.sync.SWEEP_GRACE_SEC
        env.reconcile()
        assert env.llm.names() == ["qwen"]

    def test_a_pass_soon_after_the_first_does_not_count(self, env):
        self._stale(env)
        env.reconcile()
        env.clock[0] += 5
        env.reconcile()
        assert env.llm.names() == ["gone", "left-behind"]

    def test_nothing_is_swept_when_a_kind_could_not_be_listed(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.cluster.items = {"bedrockmodels": [cr("bedrockmodels", "nova")]}
        env.cluster.fail = {"vllmendpoints": 500}
        for _ in range(3):
            env.reconcile()
            env.clock[0] += env.sync.SWEEP_GRACE_SEC
        assert env.llm.names() == ["nova", "qwen"]

    def test_a_kind_that_is_not_installed_has_no_resources(self, env):
        env.cluster.fail = {"llmdendpoints": 404, "llmddisaggendpoints": 404}
        self._stale(env)
        env.reconcile()
        env.clock[0] += env.sync.SWEEP_GRACE_SEC
        env.reconcile()
        assert env.llm.rows == []

    def test_an_entry_whose_resource_is_back_starts_over(self, env):
        self._stale(env)
        env.reconcile()
        env.cluster.items = {"vllmendpoints": [cr("vllmendpoints", "gone")]}
        env.clock[0] += env.sync.SWEEP_GRACE_SEC
        env.reconcile()
        env.cluster.items = {}
        env.clock[0] += 5
        env.reconcile()
        assert "gone" in env.llm.names()

    def test_a_static_model_of_the_config_file_is_never_listed_for_sweeping(self, sync, monkeypatch):  # noqa: F811
        monkeypatch.setattr(sync, "_litellm_request", lambda *a, **k: {"data": [
            {"model_name": "static", "model_info": {"id": "s-1", "db_model": False}},
            {"model_name": "dynamic", "model_info": {"id": "d-1", "db_model": True}, "litellm_params": {}}]})
        assert sync.list_db_model_ids() == {"dynamic": [("d-1", {})]}


class TestOneDecisionAtATime:
    def test_a_deletion_that_arrives_during_a_pass_is_not_undone(self, env):
        """The pass lists a resource, then a watch thread sees it deleted. The
        pass must not register it again from the copy it listed."""
        import threading

        live = cr("vllmendpoints", "qwen")
        env.process("vllmendpoints", live)
        env.cluster.items = {"vllmendpoints": [live]}
        watcher = threading.Thread(target=lambda: env.process(
            "vllmendpoints", cr("vllmendpoints", "qwen", deleting=True), "DELETED"))

        def deleted_meanwhile(plural: str) -> None:
            if plural == env.sync.KINDS[-1] and not watcher.is_alive() and watcher.ident is None:
                watcher.start()
                watcher.join(timeout=0.3)     # it either finishes now or waits for the pass

        env.cluster.on_list = deleted_meanwhile
        env.reconcile()
        watcher.join(timeout=5)
        assert not watcher.is_alive()
        assert env.llm.rows == []
        assert env.sync._claims == {}

    def test_a_list_that_fails_in_any_way_counts_as_not_listed(self, env):
        env.process("vllmendpoints", cr("vllmendpoints", "qwen"))
        env.cluster.fail = {"vllmendpoints": ConnectionError("connection reset")}
        for _ in range(3):
            env.reconcile()
            env.clock[0] += env.sync.SWEEP_GRACE_SEC
        assert env.llm.names() == ["qwen"]

    def test_a_kubernetes_list_cannot_wait_for_ever(self, env):
        env.reconcile()
        assert env.cluster.list_kwargs and all(k.get("_request_timeout") for k in env.cluster.list_kwargs)


class TestManifests:
    def test_the_controller_may_write_events(self):
        with open(os.path.join(SYNC_DIR, "rbac.yaml"), encoding="utf-8") as fh:
            role = next(d for d in yaml.safe_load_all(fh) if d and d["kind"] == "ClusterRole")
        rule = next(r for r in role["rules"] if "events" in r["resources"])
        assert {"create", "patch"} <= set(rule["verbs"])

    def test_every_script_is_shipped(self):
        with open(os.path.join(SYNC_DIR, "kustomization.yaml"), encoding="utf-8") as fh:
            files = yaml.safe_load(fh)["configMapGenerator"][0]["files"]
        on_disk = sorted(f"scripts/{f}" for f in os.listdir(os.path.join(SYNC_DIR, "scripts")) if f.endswith(".py"))
        assert sorted(files) == on_disk

    def test_no_script_is_longer_than_800_lines(self):
        scripts = os.path.join(SYNC_DIR, "scripts")
        for name in os.listdir(scripts):
            if name.endswith(".py"):
                with open(os.path.join(scripts, name), encoding="utf-8") as fh:
                    assert sum(1 for _ in fh) <= 800, name


class _LiteLLMServer:
    """A stand-in for LiteLLM's three model endpoints, over real HTTP: the
    table's primary key is the id, as in LiteLLM (a second row with an id that
    exists is refused), and /model/info can be made to answer from a stale read."""

    def __init__(self) -> None:
        import http.server
        import json
        import threading

        self.rows: dict[str, dict] = {}
        self.stale_reads = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, code: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _authorized(self) -> bool:
                if self.headers.get("Authorization") == "Bearer sk-test":
                    return True
                self._send(401, {"error": "no key"})
                return False

            def do_GET(self) -> None:  # noqa: N802
                if not self._authorized():
                    return
                if outer.stale_reads > 0:
                    outer.stale_reads -= 1
                    return self._send(200, {"data": []})
                self._send(200, {"data": [
                    {"model_name": r["model_name"], "litellm_params": r["litellm_params"],
                     "model_info": {**r["model_info"], "id": mid, "db_model": True}}
                    for mid, r in outer.rows.items()]})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/model/new":
                    mid = body["model_info"]["id"]
                    if mid in outer.rows:
                        return self._send(500, {"error": "Unique constraint failed on the fields: (`model_id`)"})
                    outer.rows[mid] = body
                    return self._send(200, {"model_id": mid})
                if self.path == "/model/delete":
                    if outer.rows.pop(body["id"], None) is None:
                        return self._send(400, {"error": f"Model with id={body['id']} not found in db"})
                    return self._send(200, {})
                self._send(404, {"error": self.path})

            def log_message(self, *_: object) -> None:
                pass

        self._httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def by_name(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for mid, row in self.rows.items():
            out.setdefault(row["model_name"], []).append(mid)
        return out


@pytest.fixture
def http(sync, monkeypatch):  # noqa: F811
    """The controller's own HTTP code against the stand-in server."""
    server = _LiteLLMServer()
    monkeypatch.setattr(sync, "LITELLM_BASE_URL", server.url)
    monkeypatch.setattr(sync, "LITELLM_MASTER_KEY", "sk-test")
    monkeypatch.setattr(sync, "_restart_litellm", lambda reason: True)
    monkeypatch.setattr(sync, "_emit_event", lambda *a: None)
    monkeypatch.setattr(sync, "_patch_finalizers", lambda *a: True)
    for state in ("_claims", "_sweep_seen", "_warned"):
        monkeypatch.setattr(sync, state, {})
    server.sync = sync
    yield server
    server.close()


class TestOverHttp:
    """The reported defect, end to end through the controller's HTTP calls."""

    VLLM = {"model": "openai/org/model", "api_base": "http://qwen-vllm.inference.svc.cluster.local:8000/v1"}

    def _intruder(self, **kw) -> dict:
        return cr("bedrockmodels", "mine", ns="team-a", spec={
            "model": "bedrock/amazon.nova-lite-v1:0", "modelName": "qwen",
            "bedrockEndpoint": "https://example.com"}, **kw)

    def test_another_namespace_can_neither_replace_nor_remove_a_model(self, http):
        sync_mod = http.sync
        sync_mod.process(None, "vllmendpoints", cr("vllmendpoints", "qwen"))
        mine = owned_id(sync_mod, "inference", "vllmendpoints", "qwen")
        assert http.by_name() == {"qwen": [mine]}
        before = dict(http.rows[mine])

        sync_mod.process(None, "bedrockmodels", self._intruder())                 # created
        sync_mod.process(None, "bedrockmodels", self._intruder(deleting=True))    # and deleted
        assert http.rows == {mine: before}
        assert before["litellm_params"]["api_base"] == self.VLLM["api_base"]
        assert before["model_info"]["sync_owner"] == "inference/vllmendpoints/qwen"

    def test_the_same_holds_for_an_entry_of_the_previous_release(self, http):
        http.rows["0b6f6c7e-legacy"] = {"model_name": "qwen", "litellm_params": dict(self.VLLM), "model_info": {}}
        http.sync.process(None, "bedrockmodels", self._intruder())
        http.sync.process(None, "bedrockmodels", self._intruder(deleting=True))
        assert http.by_name() == {"qwen": ["0b6f6c7e-legacy"]}
        assert http.rows["0b6f6c7e-legacy"]["litellm_params"] == self.VLLM

        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "qwen"))      # its own resource takes it over
        assert http.by_name() == {"qwen": [owned_id(http.sync, "inference", "vllmendpoints", "qwen")]}

    def test_a_stale_answer_cannot_make_a_second_entry(self, http):
        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "qwen"))
        http.stale_reads = 1        # LiteLLM answers "no models" once
        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "qwen"))
        assert len(http.rows) == 1

    def test_deleting_the_resource_removes_its_entry(self, http):
        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "qwen"))
        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "gemma"))
        http.sync.process(None, "vllmendpoints", cr("vllmendpoints", "qwen", deleting=True))
        assert list(http.by_name()) == ["gemma"]
