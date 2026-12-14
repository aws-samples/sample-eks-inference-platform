"""litellm-sync — what a resource asks LiteLLM for.

The watched kinds, the LiteLLM alias and `litellm_params` a resource stands for,
and the comparison that tells whether a registered entry still matches. Pure
functions of the resource: no Kubernetes or LiteLLM calls.
"""

from __future__ import annotations

import logging

log = logging.getLogger("litellm-sync")

CR_VERSION = "v1alpha1"

# Serving tiers (KRO, group kro.run): registered as an in-cluster,
# OpenAI-compatible upstream. Value = how to build each one's LiteLLM api_base
# from the CR name + namespace. All cluster-wide.
#   vLLM (simple):     the model-server Service, port 8000
#   llm-d / disagg:    the llm-d Endpoint-Picker (EPP) Service, port 80
SERVING_GROUP = "kro.run"
SERVING_KINDS = {
    "vllmendpoints": "http://{name}-vllm.{ns}.svc.cluster.local:8000/v1",
    "llmdendpoints": "http://{name}-epp.{ns}.svc.cluster.local:80/v1",
    "llmddisaggendpoints": "http://{name}-epp.{ns}.svc.cluster.local:80/v1",
    # MultiNodeEndpoint: the Service of each group's leader, its one API server.
    "multinodeendpoints": "http://{name}-mn-api.{ns}.svc.cluster.local:8000/v1",
}

# Bedrock models (plain CRD, group bedrock.ai-platform): registered as a native
# LiteLLM Bedrock upstream (model: bedrock/<id>, NO api_base — auth at call time
# is the litellm pod's IRSA role). Authored by
# `platformctl new-model --source bedrock`. Same finalizer/register/reconcile
# lifecycle as the serving tiers; only the emitted litellm_params differ.
BEDROCK_GROUP = "bedrock.ai-platform"
BEDROCK_KINDS = {"bedrockmodels"}

# Every watched CR kind -> its API group. One watch thread per kind.
KIND_GROUP = {
    **{plural: SERVING_GROUP for plural in SERVING_KINDS},
    **{plural: BEDROCK_GROUP for plural in BEDROCK_KINDS},
}
KINDS = list(KIND_GROUP)   # stable iteration order for watch threads + reconcile

# Kind of each watched plural, for the Events written on a resource.
KIND_NAME = {
    "vllmendpoints": "VLLMEndpoint",
    "llmdendpoints": "LLMDEndpoint",
    "llmddisaggendpoints": "LLMDDisaggEndpoint",
    "multinodeendpoints": "MultiNodeEndpoint",
    "bedrockmodels": "BedrockModel",
}


# litellm_params keys this controller sets and can meaningfully diff. api_key is
# deliberately excluded: LiteLLM redacts it in /model/info, so comparing it would
# always report drift and churn.
_DRIFT_KEYS = ("model", "api_base", "aws_bedrock_runtime_endpoint",
               "input_cost_per_token", "output_cost_per_token")
# Optional keys of a BedrockModel that LiteLLM echoes when set. Removing one
# from the CR must clear it from the registry; an absent or zero value in
# LiteLLM means it is already clear, so it never causes a re-register. Only
# Bedrock entries are compared this way: no other kind sets these keys.
_CLEARED_WHEN_UNSET = ("aws_bedrock_runtime_endpoint", "input_cost_per_token", "output_cost_per_token")
# Keys set only for some models (scale-to-zero llm-d models, see
# _cold_start_params). For these an absent key means "not set": LiteLLM echoes a
# litellm_param it holds and omits an unset one (exclude_none), so a model
# turned to or from scale to zero must count as drift even though one side has
# no key. Compared as numbers (the DB may hand them back as strings).
_OPTIONAL_DRIFT_KEYS = ("timeout", "num_retries")


def _meaningful(value) -> bool:
    """Whether a LiteLLM value carries a setting that must be cleared."""
    if value is None or value == "":
        return False
    if isinstance(value, str) and value.strip().lower() in ("none", "null"):
        return False
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return True

# A request to a scale-to-zero llm-d model may wait in the llm-d router while
# the model starts (spec.coldStartTimeoutSeconds). LiteLLM's global
# request_timeout (120 s) would cut it and its 5 retries would start the wait
# again, so such a model gets its own timeout (the hold plus time to answer)
# and one retry.
COLD_START_ANSWER_SEC = 120
COLD_START_NUM_RETRIES = 1


def _params_drifted(current: dict, desired: dict) -> bool:
    """True when a param the CR now specifies differs from what LiteLLM has.

    Conservative by design so it can never churn: a key that LiteLLM does NOT
    echo back in `current` is treated as "can't compare -> not drift" (so if a
    given LiteLLM build omits e.g. cost fields from /model/info, that edit simply
    isn't hot-applied — the pre-existing documented behavior — rather than
    re-registering every reconcile). Only a key present in BOTH and differing
    counts, except a meaningful optional value the CR removed: that must be
    cleared. Costs compared with a small relative tolerance; other keys exact.
    """
    current = current or {}
    if str(desired.get("model", "")).startswith("bedrock/"):
        for k in _CLEARED_WHEN_UNSET:
            if k not in desired and _meaningful(current.get(k)):
                return True
    for k in _OPTIONAL_DRIFT_KEYS:
        dv, cv = desired.get(k), current.get(k)
        if dv is None and cv is None:
            continue
        try:
            if dv is None or cv is None or float(cv) != float(dv):
                return True
        except (TypeError, ValueError):
            if str(cv) != str(dv):
                return True
    for k in _DRIFT_KEYS:
        if k not in desired or k not in current:
            continue
        dv, cv = desired[k], current[k]
        if k in ("input_cost_per_token", "output_cost_per_token"):
            try:
                if abs(float(cv) - float(dv)) > abs(float(dv)) * 1e-6 + 1e-15:
                    return True
            except (TypeError, ValueError):
                if str(cv) != str(dv):
                    return True
        elif cv != dv:
            return True
    return False


def _api_base(plural: str, name: str, ns: str) -> str:
    return SERVING_KINDS[plural].format(name=name, ns=ns)


def _spec(obj: dict) -> dict:
    return obj.get("spec") or {}


def _model_alias(plural: str, obj: dict) -> str:
    """The LiteLLM model_name (alias) for a CR. Serving tiers use the CR name; a
    BedrockModel may override it via spec.modelName (default: the CR name).
    This is the name registered in LiteLLM and tracked by the reconcile sweep."""
    name = (obj.get("metadata") or {}).get("name", "")
    if plural in BEDROCK_KINDS:
        return _spec(obj).get("modelName") or name
    return name


def _litellm_params_for(plural: str, obj: dict) -> dict | None:
    """Build the LiteLLM litellm_params for a CR, or None if it isn't ready to
    register (no spec.model)."""
    spec = _spec(obj)
    model = spec.get("model")
    if not model:
        return None
    if plural in BEDROCK_KINDS:
        # Native Bedrock upstream: no api_base/api_key (auth = the litellm pod's
        # IRSA role). spec.model already carries the "bedrock/<id>" provider
        # string with the region/partition-correct invocation id.
        params: dict = {"model": model}
        endpoint = spec.get("bedrockEndpoint")
        if endpoint:
            params["aws_bedrock_runtime_endpoint"] = endpoint
        name = (obj.get("metadata") or {}).get("name", "")
        for cr_key, ll_key in (("inputCostPerToken", "input_cost_per_token"),
                               ("outputCostPerToken", "output_cost_per_token")):
            val = spec.get(cr_key)
            if val in (None, ""):
                continue
            try:
                params[ll_key] = float(val)
            except (TypeError, ValueError):
                log.warning("bedrockmodel %s: ignoring non-numeric %s=%r", name, cr_key, val)
        return params
    # Serving tiers: in-cluster OpenAI-compatible upstream.
    meta = obj.get("metadata") or {}
    return {
        "model": f"openai/{model}",
        "api_base": _api_base(plural, meta.get("name", ""), meta.get("namespace", "")),
        "api_key": "no-key",
        **_cold_start_params(plural, spec),
    }


def _cold_start_params(plural: str, spec: dict) -> dict:
    """timeout/num_retries for an llm-d model that scales to zero (minReplicas 0),
    else nothing. The CRD fills the defaults, so the fields are normally present;
    the fallbacks match the LLMDEndpoint schema defaults."""
    if plural != "llmdendpoints":
        return {}
    try:
        if int(spec.get("minReplicas", 1)) != 0:
            return {}
        hold = int(spec.get("coldStartTimeoutSeconds", 600))
    except (TypeError, ValueError):
        return {}
    return {"timeout": hold + COLD_START_ANSWER_SEC, "num_retries": COLD_START_NUM_RETRIES}
