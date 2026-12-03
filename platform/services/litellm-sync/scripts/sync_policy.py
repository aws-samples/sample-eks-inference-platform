"""litellm-sync — who owns a registry entry, and what may be registered.

Everything here is a pure function of its arguments: no Kubernetes, no LiteLLM,
no clock. litellm_sync.py reads the state and carries out what these functions
decide.

Ownership. LiteLLM's model table is shared by the whole platform and a model is
called by its name, so the name cannot also be what tells two resources apart.
An entry's id can: LiteLLM lets the caller choose it and it is the table's
primary key. The id of a resource's entry is made from the resource's
namespace, kind and name (`owned_id`), which Kubernetes keeps unique. The
controller changes or removes only the entry with that id.

Entries made by earlier versions have an id LiteLLM chose (a UUID) and no owner.
They are handled by name, as before, but only on behalf of a resource that may
be registered, and they are replaced by an owned entry the first time their
resource is seen.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

# {model_name: [(model_id, litellm_params), ...]} — LiteLLM's DB-registered models.
DbModels = Mapping[str, list[tuple[str, dict]]]

OWNED_ID_PREFIX = "sync-"

# Namespaces whose resources are registered. Model pods run only in `inference`
# (their service account and the platform-config ConfigMap exist only there),
# and it is the namespace `platformctl new-model` writes every model into.
DEFAULT_REGISTER_NAMESPACES = ("inference",)

# A Bedrock runtime endpoint of AWS, in any partition the platform is installed
# in: the regional endpoint, its FIPS and dual-stack forms, and an interface VPC
# endpoint for the service. LiteLLM sends the prompt and a request signed with
# the gateway's IAM role to this URL, so it must be a host only AWS can answer
# on: the service label and a region-shaped label are both required (many other
# names under amazonaws.com can be chosen by any AWS customer).
# The BedrockModel CRD carries the same pattern (tests keep the two equal).
BEDROCK_ENDPOINT_PATTERN = (
    r"^https://(vpce-[a-z0-9]+(-[a-z0-9]+)*\.)?"
    r"bedrock-runtime(-fips)?\.[a-z]{2,4}(-[a-z]+){1,3}-[0-9]{1,2}\."
    r"(vpce\.)?(amazonaws\.com|amazonaws\.com\.cn|amazonaws\.eu|api\.aws)/?$"
)
_BEDROCK_ENDPOINT_RE = re.compile(BEDROCK_ENDPOINT_PATTERN)
BEDROCK_PROVIDER_PREFIX = "bedrock/"


@dataclass(frozen=True)
class Claim:
    """One resource's wish to be registered under `alias`."""

    namespace: str
    plural: str
    name: str
    alias: str
    created: str = ""   # metadata.creationTimestamp; RFC 3339 in UTC sorts as text
    uid: str = ""

    @property
    def owner(self) -> str:
        return f"{self.namespace}/{self.plural}/{self.name}"

    @property
    def row_id(self) -> str:
        return owned_id(self.owner)


@dataclass(frozen=True)
class Registration:
    """What to do about one claim. `remove_first` is the resource's OWN entry,
    deleted before anything else (it is being replaced, or it must give way to
    an older holder of the name); `remove_after` only once the add has succeeded
    (entries of earlier versions, so the model keeps answering throughout)."""

    action: str   # "keep" | "add" | "replace" | "refuse"
    message: str = ""
    remove_first: tuple[str, ...] = ()
    remove_after: tuple[str, ...] = ()


def owned_id(owner: str) -> str:
    """The id of the registry entry that belongs to `owner` (namespace/kind/name)."""
    return OWNED_ID_PREFIX + hashlib.sha256(owner.encode()).hexdigest()[:40]


def is_owned_id(model_id: object) -> bool:
    return isinstance(model_id, str) and model_id.startswith(OWNED_ID_PREFIX)


def parse_namespaces(value: str) -> frozenset[str]:
    """The REGISTER_NAMESPACES setting: names separated by commas."""
    names = frozenset(part.strip() for part in value.split(",") if part.strip())
    return names or frozenset(DEFAULT_REGISTER_NAMESPACES)


def bedrock_endpoint_allowed(url: object) -> bool:
    return isinstance(url, str) and _BEDROCK_ENDPOINT_RE.fullmatch(url) is not None


def bedrock_spec_problem(spec: Mapping) -> tuple[str, str] | None:
    """Why a BedrockModel must not be registered: (reason, message), or None."""
    model = spec.get("model") or ""
    if not str(model).startswith(BEDROCK_PROVIDER_PREFIX):
        return ("ProviderNotAllowed",
                f"spec.model must start with '{BEDROCK_PROVIDER_PREFIX}'; the model is not registered")
    endpoint = spec.get("bedrockEndpoint")
    if endpoint and not bedrock_endpoint_allowed(endpoint):
        return ("EndpointNotAllowed",
                "spec.bedrockEndpoint is not an AWS Bedrock runtime endpoint; the model is not registered")
    return None


def first_claim(claims: Iterable[Claim]) -> Claim | None:
    """The claim that gets a free name: the oldest resource. uid and owner make
    the order total, so every run and every restart gives the same answer."""
    ordered = sorted(claims, key=lambda c: (c.created, c.uid, c.owner))
    return ordered[0] if ordered else None


def _rivals(claim: Claim, claims: Iterable[Claim]) -> list[Claim]:
    return [c for c in claims if c.alias == claim.alias and c.owner != claim.owner]


def _own_row(claim: Claim, db_models: DbModels) -> tuple[str, dict] | None:
    """(model_name, litellm_params) of the claim's entry, under whatever name."""
    for name, rows in db_models.items():
        for model_id, params in rows:
            if model_id == claim.row_id:
                return name, params
    return None


def plan_registration(claim: Claim, db_models: DbModels, claims: Iterable[Claim],
                      drifted: Callable[[dict], bool]) -> Registration:
    """Decide how to bring LiteLLM in line with one live, acceptable claim.

    `claims` are all live claims that may be registered; `drifted(params)` tells
    whether an entry's params differ from what the resource now asks for.
    """
    same_name = db_models.get(claim.alias, [])
    own = _own_row(claim, db_models)
    holds_name = own is not None and own[0] == claim.alias
    rivals = _rivals(claim, claims)
    held_by_others = {mid for mid, _ in same_name if is_owned_id(mid) and mid != claim.row_id}

    if held_by_others and not holds_name:
        # Refused. An entry the resource has under a previous name stays, so a
        # rename onto a taken name does not take the model away.
        return Registration("refuse", f"the model name '{claim.alias}' is registered by another resource")
    if held_by_others:
        # Two resources each hold an entry under the name. This controller never
        # makes that state, but must end it: the oldest holder keeps the name,
        # every other one gives up its own entry. (A holder whose resource is
        # gone is not a rival; the sweep removes its entry.)
        winner = first_claim([claim, *(c for c in rivals if c.row_id in held_by_others)])
        if winner is not None and winner.owner != claim.owner:
            return Registration("refuse", f"the model name '{claim.alias}' belongs to the older resource "
                                          f"{winner.owner}", remove_first=(claim.row_id,))
    elif not holds_name:
        winner = first_claim([claim, *rivals])
        if winner is not None and winner.owner != claim.owner:
            return Registration("refuse", f"the model name '{claim.alias}' belongs to the older resource "
                                          f"{winner.owner}")

    unowned = tuple(mid for mid, _ in same_name if not is_owned_id(mid))
    if own is None:
        return Registration("add", remove_after=unowned)
    if holds_name and not drifted(own[1]):
        return Registration("keep", remove_after=unowned)
    return Registration("replace", remove_first=(claim.row_id,), remove_after=unowned)


def plan_removal(claim: Claim, db_models: DbModels, claims: Iterable[Claim],
                 include_unowned: bool) -> tuple[str, ...]:
    """The entries to delete when a resource goes away or may not be registered.

    Always the resource's own entry. With `include_unowned` (a resource that
    may be registered) also the entries of earlier versions under its name,
    unless another live resource claims the name and will take them over. A
    resource that may NOT be registered never removes anything by name.
    """
    ids = [mid for rows in db_models.values() for mid, _ in rows if mid == claim.row_id]
    if include_unowned and not _rivals(claim, claims):
        ids += [mid for mid, _ in db_models.get(claim.alias, []) if not is_owned_id(mid)]
    return tuple(ids)


def plan_sweep(db_models: DbModels, claims: Iterable[Claim]) -> dict[str, str]:
    """{model_id: model_name} of entries no live resource stands behind: an owned
    entry whose resource is gone, or an entry of an earlier version whose name
    no live resource claims. Only meaningful when `claims` is complete."""
    live = list(claims)
    live_ids = {c.row_id for c in live}
    live_names = {c.alias for c in live}
    return {
        mid: name
        for name, rows in db_models.items()
        for mid, _ in rows
        if (mid not in live_ids if is_owned_id(mid) else name not in live_names)
    }
