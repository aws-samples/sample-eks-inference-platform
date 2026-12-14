# litellm-sync

The **single owner of LiteLLM's model registry**. Watches the serving-tier custom
resources and `BedrockModel`s, registers each model of the `inference` namespace
with LiteLLM on create and deregisters it on delete — so LiteLLM's `/v1/models`
always matches what's deployed.

## Why this exists

Models are declared as KRO custom resources — `VLLMEndpoint` (simple vLLM),
`LLMDEndpoint` (llm-d scale tier), `LLMDDisaggEndpoint` (llm-d prefill/decode
disaggregation), and `MultiNodeEndpoint` (one model over several GPU nodes) —
plus `BedrockModel` (a managed Amazon Bedrock model; a plain CRD, no KRO/infra). Something has to tell LiteLLM about them (`POST /model/new`) and
remove them when they're deleted.

Doing that with a per-CR registration Job (the previous design) has two problems:

1. **Every model would carry the master key.** A registration Job runs next to
   the model and needs the LiteLLM master key, once per model. One controller
   needs it once.
2. **KRO has no delete-hook**, so nothing deregistered a deleted model — every
   removal left a dead `/v1/models` entry.

Centralizing both directions in one controller solves both: no model needs a
registration Job holding the master key, and a Kubernetes finalizer gives us the
on-delete hook.

## How it works

A single-replica Deployment (no custom image — a stock `python:<version>-slim` + an
initContainer that pip-installs the kubernetes client) running
[scripts/litellm_sync.py](scripts/litellm_sync.py) (the decisions that need no
network are in [scripts/sync_policy.py](scripts/sync_policy.py)):

1. **Watches** `vllmendpoints`, `llmdendpoints`, `llmddisaggendpoints`,
   `multinodeendpoints` (`kro.run/v1alpha1`) and `bedrockmodels` (one watch
   thread per kind), after listing them all once.
2. **Live CR in `inference`** → PATCH adds the `litellm.ai-platform/deregister`
   finalizer, then **registers** the model: LiteLLM alias = the CR name (a
   `BedrockModel` may set `spec.modelName`), upstream served-model-name =
   `spec.model`, `api_base` per tier:
   - vLLM: `http://<name>-vllm.<ns>.svc.cluster.local:8000/v1`
   - llm-d / disagg: `http://<name>-epp.<ns>.svc.cluster.local:80/v1`
   - multi-node: `http://<name>-mn-api.<ns>.svc.cluster.local:8000/v1`
3. **CR with `deletionTimestamp`** → remove the model's entry, then PATCH removes
   the finalizer so deletion completes. The finalizer is only dropped *after*
   LiteLLM confirms; if LiteLLM is unreachable it stays put and retries.
4. **Reconcile every 10 min**, and right after an entry was removed: repeat 2
   and 3 for every CR, then sweep entries that no live CR stands behind.

Registration is idempotent: an entry that matches its CR is left alone; one whose
CR changed is replaced.

### Each entry belongs to one resource

LiteLLM's registry is shared by the whole platform and a model is called by its
name, so the name cannot also be what ties an entry to a resource. The entry's
**id** does: it is made from the resource's namespace, kind and name (`sync-…`),
and it is the primary key of LiteLLM's model table. The entry also carries
`model_info.sync_owner` (`<namespace>/<kind>/<name>`), for people.

- The controller adds, replaces and deletes **only the entry with the
  resource's own id**. Deleting a resource cannot remove another model.
- **A name is held by one resource.** A second resource that asks for it is not
  registered and gets a Warning Event `NameTaken`; the holder keeps answering. A
  free name goes to the oldest resource that asks for it.
- **Only `inference` registers** (`REGISTER_NAMESPACES`). A resource in another
  namespace gets a Warning Event `NamespaceNotAllowed`, is never registered and
  never changes an entry. A finalizer it still carries from an earlier version
  is removed, so it can be deleted.
- **A `BedrockModel`** must use the Bedrock provider (`model: bedrock/…`) and,
  if it sets `bedrockEndpoint`, an AWS Bedrock runtime endpoint. LiteLLM sends
  the prompt and a request signed with the gateway's IAM role to that URL.
  Otherwise: Warning Event `ProviderNotAllowed` / `EndpointNotAllowed`, and no
  entry.
- **Entries of earlier versions** (an id LiteLLM chose) are taken over by their
  resource the first time it is seen: the owned entry is added, then the old one
  removed, so the model answers throughout.

See what was refused: `kubectl get events -A --field-selector reason=NameTaken`
(or `NamespaceNotAllowed`, `EndpointNotAllowed`, `ProviderNotAllowed`).

### What the reconcile sweep can and can't delete

The sweep removes a **DB-registered** entry (`model_info.db_model == true`) that
no live CR stands behind: an owned entry whose resource is gone, or an entry of
an earlier version whose name no live CR claims. Two guards keep a bad moment
from costing models their entries:

- it runs **only when every kind could be listed**. If one kind fails to list,
  nothing is swept on that pass;
- an entry is removed only when it is **still without a resource
  `SWEEP_GRACE_SEC` later** (default: one reconcile interval).

A model added by hand in the LiteLLM UI has no CR and is removed by the sweep,
as before. Any static entry in `litellm.yaml` (none by default) reports
`db_model: false` and is skipped outright.

## Operational notes

**Stuck `Terminating` (rare).** Because this uses a true finalizer, if the
controller is down at the exact moment a CR is deleted, the object stays in
`Terminating` until the controller comes back — the reconcile loop and the
Deployment's auto-restart make this self-healing in practice. To force-unstick:

```bash
kubectl patch <vllmendpoint|llmdendpoint|llmddisaggendpoint|multinodeendpoint|bedrockmodel> <name> -n <ns> \
  --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]'
```

(The reconcile sweep then removes the model's entry, 10 to 20 minutes later.)

**Scope.** This controller owns **model** consistency only. LiteLLM teams are
created and updated by the `AITeam` onboarding Job (`platform/config/kro/`).

## Config (env vars, see `deployment.yaml`)

| Var | Default | Purpose |
| --- | --- | --- |
| `LITELLM_BASE_URL` | `http://litellm.ai-platform.svc.cluster.local:4000` | LiteLLM admin API |
| `LITELLM_MASTER_KEY` | _(from `litellm-api-key` secret)_ | Bearer auth for the admin API |
| `FINALIZER` | `litellm.ai-platform/deregister` | Finalizer string the controller manages |
| `RECONCILE_INTERVAL_SEC` | `600` | Backstop reconcile cadence |
| `REGISTER_NAMESPACES` | `inference` | Namespaces whose resources are registered (comma separated) |
| `SWEEP_GRACE_SEC` | `RECONCILE_INTERVAL_SEC` | How long an entry must be without a resource before the sweep removes it |
