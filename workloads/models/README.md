# Models — self-service deployment

Deploy a model with GitOps: add a `VLLMEndpoint` YAML and `git push`. ArgoCD
(the `workloads-models` ApplicationSet) discovers it, and the platform provisions
a GPU node, loads the model on vLLM, and registers it with the LiteLLM gateway
(centrally, via `litellm-sync`). Removal is `git rm`.

## One directory, one namespace

Models live in `workloads/models/inference/` and deploy into the `inference`
namespace, the one namespace models are served from (their pods need the
`inference-worker` service account and the `platform-config` ConfigMap, which
exist only there). Argo CD syncs that directory and no other under
`workloads/models/`, and `litellm-sync` registers models of the `inference`
namespace only.

Do **not** set `metadata.namespace` in the model YAML — it inherits the
directory's namespace. Copy `TEMPLATE.yaml.example` into `workloads/models/inference/`,
e.g. `workloads/models/inference/qwen3-3b.yaml`.

A team does not deploy models itself. An operator deploys the model here and
gives the team access to it with `./platformctl onboard-team <name> --models <model>`.

## Model names

A model is called by its name on the `/v1` API, so a name belongs to one
resource: the `VLLMEndpoint`, `LLMDEndpoint` or `LLMDDisaggEndpoint` of that name,
or the `BedrockModel` whose `spec.modelName` (or name) it is. A second resource
that asks for a name already held is not registered and gets a Warning Event
(`kubectl describe` it: reason `NameTaken`); the first one keeps answering.
Rename or remove one of the two.

For the scale / disaggregation tiers, use `workloads/scale-models/`
(`LLMDEndpoint` / `LLMDDisaggEndpoint`).

## Separate workloads repo

By default, models live in this repo. Point `var.gitops_workloads_repo_url` at a
separate repo to keep day-to-day model and team changes apart from the
platform's own code: people who deploy models then need no write access to the
platform repo. The layout above is unchanged. `./platformctl new-model --deploy`
and `onboard-team --deploy` commit to this checkout, so with a separate workloads
repo you copy the printed manifest there yourself.

**Write access to the workloads repo is operator access.** A commit there starts
GPU nodes, enrols Bedrock models billed to the platform's account, and sets every
team's budget and quota. Argo CD limits what a commit can create (model kinds in
`inference`, `AITeam` in `ai-platform`, nothing cluster-wide), but nothing in the
platform separates two people who can commit to the same directory. If you need
that, use your git host's review rules (branch protection, required reviewers).

## Bedrock — self-service enrollment (no GPUs)

Amazon Bedrock models are enrolled with `./platformctl new-model --source bedrock
<model> --deploy`, which commits a `BedrockModel` CR (no GPUs, no serving pod) and
litellm-sync registers it on the `/v1` API. The CR must use the Bedrock provider
(`model: bedrock/...`) and, if it sets `bedrockEndpoint`, an AWS Bedrock runtime
endpoint; anything else is refused. Nothing ships by default — list what's
invokable in your region/partition with `--source bedrock --list-available-models`.
To serve any open-source model instead, point a `VLLMEndpoint` at a HuggingFace
model ID — including a model you've fine-tuned and pushed to HF (private repos need
a token). The platform serves models; it does not train them.

## Tool / function calling

`platformctl new-model` auto-detects tool/function-calling support from the
model's architecture and writes `toolCallParser: <parser>` into the generated
`VLLMEndpoint` (e.g. `gemma4`, `hermes` for Qwen, `mistral`, `llama3_json`). The
model then answers `tool_choice: auto` requests — from Open WebUI or the API —
out of the box instead of erroring. It's written explicitly so you can see and
change it: delete the line for chat-only, or adjust it after a platform release
moves vLLM to a version that renames the parser (parser names are
vLLM-version-specific). Models from unrecognized
families deploy chat-only (no `toolCallParser`) — add one if the model
supports tools. For any other vLLM flag, use `--extra-arg`.
