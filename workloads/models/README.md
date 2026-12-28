# Models — deployment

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

Argo CD's `models-inference` application always exists and follows the directory
exactly: removing a model's file removes the model, and a commit that leaves no
model file removes every model. Keep `inference/README.md`: it keeps the
directory in git when no model is deployed.

Do **not** set `metadata.namespace` in the model YAML — it inherits the
directory's namespace. Copy `TEMPLATE.yaml.example` into `workloads/models/inference/`,
e.g. `workloads/models/inference/qwen3-3b.yaml`.

A team does not deploy models itself. An operator deploys the model here and
gives the team access to it with `./platformctl onboard-team <name> --models <model> --deploy`.

## Model names

A model is called by its name on the `/v1` API, so a name belongs to one
resource: the `VLLMEndpoint`, `LLMDEndpoint`, `LLMDDisaggEndpoint` or
`MultiNodeEndpoint` of that name, or the `BedrockModel` whose `spec.modelName`
(or name) it is. A second resource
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

## Bedrock — enrollment (no GPUs)

Amazon Bedrock models are enrolled with `./platformctl new-model --source bedrock
<model> --deploy`, which commits a `BedrockModel` CR (no GPUs, no serving pod) and
litellm-sync registers it on the `/v1` API. The CR must use the Bedrock provider
(`model: bedrock/...`) and, if it sets `bedrockEndpoint`, an AWS Bedrock runtime
endpoint; anything else is refused. Nothing ships by default — list what's
invokable in your region/partition with `--source bedrock --list-available-models`.
To serve any open-source model instead, point a `VLLMEndpoint` at a HuggingFace
model ID — including a model you've fine-tuned and pushed to HF (private repos need
a token). The platform serves models; it does not train them.

## Sizing for users and speed

`new-model` estimates the decode speed each user gets, and plans for it:

- `--users N` is the number of requests running at the same time, not people
  signed in. If one instance would give them less than a usable speed (10 tok/s
  each, about reading speed), or if replicas of a smaller type cost less, it plans
  a fleet of replicas. The speed it shows is at that load. Without `--tier` the
  fleet is a `VLLMEndpoint` with a fixed replica count; `--tier llm-d` autoscales
  it and can scale it to zero.
- `--target-tok-s X` sets the speed per user instead of the 10 tok/s floor.
  `--target-tok-s 0` removes the floor.
- `--workload chat|rag|code|summarization|batch` fills in what you did not pass:
  users, speed target, and the prompt and answer lengths. The prompt lengths are
  about 1.5K tokens for chat, 6K for RAG and 8K for code and summarization; they
  count, because processing a prompt takes GPU time from the running answers.
- With no speed target, the cheapest option that fits is skipped for a faster
  one when it is too slow, but only if the faster one costs at most 2.5 times as
  much. Above that, the cheap option stays and the output names the faster one.

The estimate models one engine step:
- the weights it reads (for a mixture-of-experts model, the experts its tokens
  touch), every running sequence's KV cache, and at large batches, compute;
- per layer, the tensor-parallel communication, and for expert parallelism, the
  all-to-all;
- at most vLLM's limit of running sequences per engine (256, or 1024 on GPUs of
  70 GiB or more other than A100); further requests wait.

It is calibrated on measurements of gemma-3-12b (4x A100) and Amazon-FMR/Ergo
(8x H200, 1 to 64 users, within 8 %), and validated for one-GPU dense models on
L4 and L40S. Treat it as ±25 % and check with `vllm bench serve`. The model's
`config.json` decides its KV cache size: sliding windows, MLA latents (DeepSeek),
and attention layers only for hybrid models (Qwen4, Nemotron-H, Granite-4).

## Context length

By default a model gets its **full context window**, as much of it as its node's
KV cache holds. The manifest says `maxModelLen: -1`. At start, vLLM uses the
model's window (`max_position_embeddings`) when the KV cache holds it, otherwise
the longest context it holds, and logs the value it chose ("Auto-fit
max_model_len: reduced from N to M"). The instance is still sized for an
8,192-token sequence (or the model's window, when shorter), so a long window
never makes a recommendation more expensive. `new-model` prints what to expect,
for example for Ergo on 8x H200:

```text
│    Context  up to ~678,400 tokens per request
```

The estimate counts every layer as full attention, so a model with sliding-window
layers usually gets more. `--seq N` pins `maxModelLen: N` and sizes the instance
for it. A value longer than the model's window is refused, because vLLM would
refuse it at start, unless the model's config extends the window by RoPE scaling.
For more context on the same node, use `--kv-quant fp8` (half the KV bytes per
token).

## Pre-quantized checkpoints, model recipes and a model's own image

`platformctl new-model` reads a checkpoint's own quantization (MXFP4, FP8, AWQ,
GPTQ, ...) from its `config.json` and sizes it as stored, from its real size on
disk. `--quant fp8` on an unquantized checkpoint becomes `quantization: fp8`
(vLLM converts while loading) and `--kv-quant fp8` becomes `kvCacheDtype: fp8`.
Other precisions need a checkpoint that is already quantized: they are shown as a
what-if and `--deploy` refuses them.

When a model has a **recipe**, `new-model` applies what the model's own serving
guide states and prints its source: the serving image when no vLLM release
supports the architecture yet (`image`), expert parallelism, the tool and
reasoning parsers, extra flags, and the layout per GPU type (`tensorParallelSize`,
`dataParallelSize`, with the flags and environment that GPU type needs, such as
the MoE kernel).

Recipes come from **recipes.vllm.ai**, for every model. There are no built-in
recipes: Ergo's is the site's too. `new-model` reads the model's recipe there
(`https://recipes.vllm.ai/<org>/<model>.json`) each time it runs, and the
command the site resolves for each EC2 GPU type it renders the model on
(`/<org>/<model>/hw/<gpu>.json`, or the GPU's default preset when it has one). It applies the parsers, base flags and
environment, the flags per GPU generation, and on a GPU type the site renders,
that command's layout (TP x DP, expert parallelism) with its flags and
environment. An engine smaller than the node is repeated with data parallelism
to fill it (the site's TP2 for a 70B model on H100 becomes TP2 x DP4 on an
8-GPU p5.48xlarge), when it fits the GPU memory. The pick stays the cheapest type
that fits: on a GPU type the recipe does not render, the recommender's own
layout is used and the output says which types the recipe documents (the table
marks them `recipe layout`). Only a model that needs the recipe's own image is
kept on the recipe's GPU types. It uses the recipe's image only when the
platform's vLLM release cannot load the model; a model the platform's image
serves stays on it. Speculative decoding is used only where it pays, opt-in
features are left out, and so are the flags the platform sets itself and the
environment of other accelerators (Ascend, ROCm). The site is external data, so
every value is checked first: image reference, parser, flag and variable names.
A recipe that fails a check is not used. A model without a recipe there, or a
site that cannot be reached, is sized and served as before.

A model's own image is usually built for a newer CUDA than the GPU nodes' NVIDIA
driver. `new-model` therefore puts the image's CUDA forward-compatibility libraries
first on the library path (`LD_LIBRARY_PATH` in `extraEnv`).

### When the platform's vLLM is too old for a model

A new model often needs a vLLM newer than the platform's image: its authors publish
a dedicated image (for example `vllm/vllm-openai:qwen4`) weeks before a vLLM
release includes it. Deployed on the platform's image, such a model stops while
loading ("Transformers does not recognize this architecture") and restarts on its
GPU node forever. `new-model` checks first: it compares the model's architecture
(`architectures` in its `config.json`) with the models the platform's vLLM release
serves (vLLM's model registry at that release). When the architecture is missing
and no recipe names an image, it stops before writing anything and says what to do:

```text
error: org/new-model: its architecture NewForCausalLM is not in vLLM v0.33.0, the platform's serving image ...
  The model is newer than the platform's vLLM release. Either:
    - serve it from an image that supports it: --vllm-image IMAGE ...
    - or wait for a vLLM release that includes it ...
```

Passing `--vllm-image` (the model's own image, or `vllm/vllm-openai:nightly`) is
your decision, and is not checked. If you know the platform's own image loads the
model anyway (for example through vLLM's Transformers backend), name it with
`--vllm-image vllm/vllm-openai:<platform tag>` to go ahead. A model that ships its own modelling code
(`auto_map` in `config.json`) runs through vLLM's Transformers backend, so it is not
stopped. If the registry cannot be read, nothing is checked.

The manifest pins no instance type. It lists in `gpuNames` every GPU type that runs
the model exactly as the manifest is written (for example `[h200, b200]`), and
Karpenter launches the cheapest node available with one of them, Spot or on demand.
A recipe's flags can depend on the GPU type; a type that needs other flags is not
listed. When none of the recipe's GPU types fits or is offered in the region,
`new-model` recommends another and says so.

When a type's small nodes are sold out, Karpenter moves on to larger ones. To limit
that, pass `--max-price <USD per hour>`: GPU types over the price are not listed, and
`maxGpusPerNode` keeps the model off larger nodes that cost more. The limit is a GPU
count, on demand prices, so a node with the same number of GPUs and more CPU can cost
somewhat more than the price given. When nothing within the limit is available, the
model waits. An explicit `--instance-type` pins the type instead.

To give one model another serving image, pass `--vllm-image <image>` (written as
`image` in the manifest). The platform's own image stays the default for every
other model.

## Large models: streaming from S3, the gpu-large pool, Capacity Blocks

A model of hundreds of GB is slow to start if every start downloads it from
Hugging Face to the node's disk. Copy it once into the platform's S3 model
cache instead:

```bash
./platformctl cache-model Amazon-FMR/Ergo            # a Job in the cluster; prints its progress
./platformctl new-model Amazon-FMR/Ergo --deploy      # now writes streamFromCache: true
```

`cache-model` streams every file from Hugging Face into
`s3://<model cache>/weights/<org>/<model>/`, checks it against the hash Hugging
Face publishes, and marks the copy complete only when every file is verified. A
rerun keeps what is already there.

The cache holds **safetensors** checkpoints only: that is what the streamer reads
and what vLLM serves on this platform. A repository with only GGUF files
(llama.cpp's format, typically named `-GGUF`), PyTorch pickles or ONNX is refused
before a Job starts, with the repository to cache instead when its model card
names the model it was made from:

```text
cannot cache unsloth/Qwen4-35B-A3B-GGUF: the repo has no .safetensors files (it holds GGUF, llama.cpp's format) ...
Cache the model it was made from instead: ./platformctl cache-model Qwen/Qwen4-35B-A3B
```

If the repository cannot be checked from your machine (gated without
`HF_TOKEN`), the Job checks it with the cluster's token and fails at once
(`podFailurePolicy`, exit code 3), without retrying. Other failures, such as a hash
mismatch or a network error, are retried, and each retry resumes the copy.

The cache outlives undeploying the model and,
unless you choose otherwise, tearing down the cluster (`platformctl down` asks; the
next `up` of the environment uses it again). Its Job runs under its own service account,
which may write that prefix and nothing else; the model pods can only read it.
With `streamFromCache: true`, vLLM's Run:ai Model Streamer reads the weights from
S3 straight into GPU memory, without staging them on disk, each GPU its own part
of the files (distributed streaming). `new-model` sets the field when the model
is in the cache (`--no-stream` keeps the download). The cluster's private subnets
reach S3 through a gateway endpoint, so the weights never pass a NAT gateway.

A model with 100 GiB or more of weights gets an hour to start
(`VLLM_ENGINE_READY_TIMEOUT_S` in `extraEnv`; vLLM's default of 600 s restarts a
model that loads for longer). One that holds a whole GPU node is updated without
a surge (`surgeOnUpdate: false`): the old pod stops before the new one starts, so
an update never runs, and bills, a second node.

The largest GPU instances (p5, p5e, p5en, p6-b200, p6-b300) are launched by
their own node pool, `gpu-large`, whose scratch space is the instance's local
NVMe drives (tens of TB), so a large model needs no change to the GPU node
volume size. These instances usually come through EC2 Capacity Blocks:

```bash
./platformctl capacity p5en.48xlarge --hours 48      # offerings and your reservations; buys nothing
```

It lists the offerings cheapest first, marks those in a zone where the cluster
has no subnet, and prints the purchase command and the tfvar
(`gpu_capacity_reservation_ids`) to set afterwards.

## A model across several nodes (MultiNodeEndpoint)

A model larger than any single node in the region is served by a group of 2 to 8
identical nodes: tensor parallel over a node's GPUs, pipeline parallel over the
nodes, with the nodes' traffic over EFA. `new-model` chooses this on its own when
no single instance type holds the model, and writes a `MultiNodeEndpoint`; ask for
it with `--nodes N`:

```bash
./platformctl new-model Qwen/Qwen2.5-1.5B-Instruct --nodes 2 --instance-type g6.8xlarge
```

The group runs as a LeaderWorkerSet (the `lws` platform app) on EFA-capable
types (the `efa-device-plugin` app). Every node of a group is the same type, so
the manifest pins `instanceType`.

When the model's recipe on recipes.vllm.ai renders a multi-node layout,
`new-model` follows it. `multi_node_tp_pp` is the layout above.
`multi_node_tp` and `multi_node_tep` put tensor parallelism across every GPU of
the group (for example TP16 on two 8-GPU nodes). They are followed only on
p5, p5e, p5en, p6-b200 and p6-b300, whose EFA carries an all-reduce on every
layer, and only when the attention heads split over all the group's GPUs.
Without `--instance-type`, the cheapest group that runs the recipe's layout is
picked, even when a group on another GPU type costs less. That group is shown
as a Tip with its command. A group that does not run the recipe's layout, or a
model whose recipe documents none, gets a warning: the layout is untested for
that model. `multi_node_dep` (data parallel across nodes) is not supported.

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
