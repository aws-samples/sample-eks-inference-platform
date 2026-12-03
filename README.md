# Self-Service Inference Platform on Amazon EKS

**Run every AI model your teams need - one API, your AWS account!**
  
This sample solution provides a self-service platform that lets teams use large language models the way they ship code: commit a few lines of YAML, git push, and the platform handles the rest - GPUs, serving, scaling, routing, and monitoring. Enroll frontier **models from Amazon Bedrock** with a single command - no GPUs to manage - or **deploy any open-source model**, provisioned and served automatically.
  
And it all runs in your AWS account and desired AWS region - including the AWS European Sovereign Cloud - so your data and models stay where you control them.
  
Key Features:
  
- One API for every model. A single OpenAI-compatible endpoint fronts both Amazon Bedrock and your own Hugging Face / fine-tuned
models - switch models by changing one string, not your code. Use in your IDE/tooling of choice e.g. Cline etc.
- Production-ready by design, with dashboards and tooling out of the box (cluster dashboard, Langfuse, Argo CD, LiteLLM UI, Open WebUI); Amazon Managed Grafana is optional
- Governance at scale. Each team gets its own API key, budget, and rate limits, with per-user cost tracking and
request tracing built in - so you can safely adjust it to your organizational needs.
- Ship models like code. Adding, updating, or removing a model is a YAML commit that ArgoCD deploys - no consoles, no tickets, no
bespoke infra scripts.
- The hard GPU parts, handled. Right-sizing, autoscaling, multi-GPU parallelism, and scale-out routing come from a few reusable
templates, so you get production-grade serving from a short spec instead of deep Kubernetes/vLLM expertise.

**Stack:** Amazon EKS (ArgoCD · KRO) · AWS ALB · Karpenter · vLLM · LiteLLM · Open WebUI · Langfuse - with an optional **llm-d + Gateway API Inference Extension** scale tier.

## Architecture

Baseline EKS Cluster via terraform as per [Automated Provisioning of Application-Ready Amazon EKS Clusters](https://github.com/aws-solutions-library-samples/guidance-for-automated-provisioning-of-application-ready-amazon-eks-clusters) solution.

![Architecture](docs/img/architecture.png)

```
git push → ArgoCD syncs → KRO expands your YAML into K8s + AWS resources
         → Karpenter provisions a GPU node → vLLM loads the model
         → LiteLLM registers it → available via API, Open WebUI, and Langfuse
```

The custom resources **are** the self-service interface:

| Resource | What it does |
|---|---|
| **`VLLMEndpoint`** | Serve a model on vLLM - the simple default: one model, one pod, one instance (any Hugging Face model ID) |
| **`LLMDEndpoint`** | Serve a model on the llm-d scale tier - KV-cache/load/prefix-aware routing across replicas (the `inference-gateway` substrate ships on every cluster; no toggle) |
| **`LLMDDisaggEndpoint`** | Serve on the llm-d scale + performance tier - independently autoscaled prefill/decode pools (same llm-d substrate; no toggle) |
| **`BedrockModel`** | Enroll a managed Amazon Bedrock model - no GPUs, no serving pod (`platformctl new-model --source bedrock`); litellm-sync registers it on the same `/v1` API |
| **`AITeam`** | Onboard a team: namespace, RBAC, budget, rate limits, scoped API key |

Bedrock models need no GPUs and no serving pod - enroll one with
`./platformctl new-model --source bedrock <model>` and the platform commits a
`BedrockModel` CR; litellm-sync registers it on the `/v1` API in seconds.
Nothing ships by default, so the committed config never pins a model id that
would be wrong in another region or partition - the CLI resolves the
region/partition-correct invocation id (a cross-region inference profile where
one exists, else the base model id) and its price at enrollment. KRO definitions
live in `platform/config/kro/` and the `BedrockModel` CRD in
`platform/config/bedrockmodel-crd.yaml`; extend them there and every model/team
inherits the change.

Every model answers through the same LiteLLM `/v1` API, so governance, budgets, and
tracing apply uniformly - including the optional **llm-d** scale tier
(`LLMDEndpoint` / `LLMDDisaggEndpoint`), which LiteLLM forwards to internally.


### Custom Dashboard

![Cluster dashboard, Infrastructure view - GPU nodes with their slots and the models on them, platform nodes, node pools](docs/img/cluster-dashboard.png)

A live console with six views (Overview, Models, Teams, Cost, Infrastructure, Health).
It updates as the cluster changes and shows the state of each data source it reads, so
a missing number is never mistaken for a zero.

## Prerequisites

**Tools** (on the machine you run `./platformctl` from):
- **AWS CLI v2** with credentials configured (`aws sts get-caller-identity` must work), 
- [AWS Session Manager plugin for the AWS CLI](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html) (for `./platformctl tunnel`)
- **Terraform**, **kubectl**, **make**, **jq**, **git**, **curl**, and **python3** with **boto3**

**AWS permissions**: the identity that runs `./platformctl` creates the VPC, the
EKS cluster, IAM roles, security groups, a Cognito user pool, S3 buckets and KMS
keys, so use an administrator role for the account or one with equivalent rights.
It also needs cluster-admin access to the new cluster, which `up` grants to the
identity that created it.

**AWS account setup**:
- (Optional) If using **Amazon Bedrock models**: enable the desired model(s) in the AWS console (one-time model-access toggle). You enroll them after the cluster is up with `./platformctl new-model --source bedrock` (nothing is pinned in git) - see the Quick start.
- (Optional) For any **self deployed model**, sufficient **service quota** for the GPU instance types you plan to self-host on (not needed for the Bedrock-only path)
- (Optional) If using EKS Managed Capabilities (`eks_capabilities = true`):
  An **IAM Identity Center** instance for managed ArgoCD - its ARN and the SSO user who should get
  ArgoCD admin go in the tfvars (`argocd_idc_instance_arn`, `argocd_idc_region`,
  and `argocd_rbac_mappings`). **Its region can differ from your deploy `region`**
  - Identity Center is one instance per account (often in a different region than
  where you deploy this platform), so set `argocd_idc_region` to *that* region, not
  necessarily your deploy region. Find your instance + a user id with:
  ```bash
  # Instance ARN + region (try the regions you may have enabled it in):
  for r in us-east-1 us-west-2 eu-west-1 eu-central-1; do \
    aws sso-admin list-instances --region $r \
      --query 'Instances[].[InstanceArn,IdentityStoreId]' --output text; done
  # SSO user id for argocd_rbac_mappings (use the IdentityStoreId + region above):
  aws identitystore list-users --identity-store-id <d-xxxx> --region <idc-region> \
    --query 'Users[].[UserName,UserId]' --output text
  ```

## Quick start

> ⚠️ **Before you deploy - this creates real, billable infrastructure in your AWS
> account.** It provisions an EKS cluster and (on demand) GPU nodes. The platform
> UIs sit behind an **internal ALB** by default (no public IP) - reach them via
> `./platformctl tunnel` or the opt-in CloudFront edge. If you switch the ALB to
> **internet-facing**, first restrict its security group (`ai-platform-alb-inbound`)
> to your own IP ranges - never leave it open to the public internet (`0.0.0.0/0`).
> GPU nodes and the cluster incur significant cost; use [Cleanup](#cleanup) to
> remove the environment when finished. See [SECURITY.md](SECURITY.md).

0. Create a **GitHub fork of this repo** that ArgoCD can read later - its URL goes in `gitops_repo_url`. Next, clone the forked repo to your local machine
```bash
git clone https://github.com/YOUR-ORG/REPLACE-WITH-YOUR-REPO.git
cd REPLACE-WITH-YOUR-REPO      # every command below runs from the repository root
```

1. Configure: Copy the template, then set your gitops repo URL, and region.
```bash
cp terraform/00.global/vars/example.tfvars terraform/00.global/vars/dev.tfvars
# edit terraform/00.global/vars/dev.tfvars - fill every REPLACE marker e.g. `gitops_repo_url` (your fork), `region` and `cluster_endpoint_public_access_cidrs` (your operator IP/CIDR - **required**)
# In case of using EKS Managed Capabilities `eks_capabilities = true`: Your Identity Center ARN + **its region** (`argocd_idc_region`, may differ from `region`) + your **SSO user id** (`argocd_rbac_mappings`), 
```

2. No models ship by default. You enroll them after the cluster is up - Amazon Bedrock in one command (step 5) or a self-hosted model (step 6). Nothing model-specific is pinned in git, so the committed config is correct in any region and partition (including the ESC partition).

3. Provision everything (VPC → EKS + capabilities → Karpenter → secrets).
```bash
#    platformctl reads `region` from dev.tfvars and pins AWS_REGION for you.
./platformctl up dev
```

> **Working from a new IP or location?** The EKS API is public but locked to an
> allowlist (`cluster_endpoint_public_access_cidrs`), and `kubectl`, `platformctl
> tunnel` and `new-model` all need it. Run `./platformctl allow-ip` to point it at your
> current IP in one step (`--keep` adds it to the existing list). It updates the cluster,
> syncs your tfvars, and checks `kubectl` works. The UIs themselves need nothing (internal
> ALB + SSM tunnel).

4. Test - no GPUs yet (up already pointed kubectl at the new cluster)
```bash
./platformctl tunnel        # forward the UIs (WebUI / LiteLLM / Langfuse / Dashboard / ArgoCD); it stays in the foreground
# in a second terminal:
./platformctl status --check  # verify the platform is healthy + Langfuse tracing works (no models answer yet - you enroll them next)
```

5. Enroll an Amazon Bedrock model - no GPUs, live in seconds.
```bash
# See what's invokable in your region/partition (alias, invocation id, pricing):
./platformctl new-model --source bedrock --list-available-models
# Enroll one: resolves the region/partition-correct invocation id (a cross-region
# inference profile where one exists, else the base model id) + per-token price,
# commits a BedrockModel CR, and litellm-sync registers it on the /v1 API.
./platformctl new-model --source bedrock nova-lite --deploy   # add -y to skip the confirm prompt
```
Drop `--deploy` to preview the `BedrockModel` CR without pushing. Requires Bedrock
model access enabled in-account (a one-time console toggle). For a partition the
AWS Price List API doesn't cover (e.g. ESC), pass `--input-cost`/`--output-cost`
to record accurate per-token pricing. Remove it later with
`./platformctl new-model --undeploy nova-lite`.

6. Deploy a self-hosted model with one command. 
```bash
# `new-model` right-sizes it and ships it end to end:
#      - reads the model's config from Hugging Face and computes its VRAM +
#        tensor-parallelism needs;
#      - picks a cost-ranked GPU instance type allowed by your Karpenter NodePools;
#      - scaffolds the matching endpoint CRD - VLLMEndpoint, or an LLMDEndpoint /
#        LLMDDisaggEndpoint for the llm-d scale tier (--tier, else auto-selected);
#      - with --deploy: writes it to workloads/models/inference/<name>.yaml
#        (llm-d tiers: workloads/scale-models/<name>.yaml), then git commits +
#        pushes and nudges ArgoCD to sync.
#    ArgoCD applies it -> Karpenter provisions a GPU node -> vLLM loads the model
#    -> LiteLLM registers it on the /v1 API.
./platformctl new-model Qwen/Qwen2.5-3B-Instruct --deploy   # add -y to skip the confirm prompt
kubectl get vllmendpoints -n inference -w                   # watch it come up (GPU cold start ~ a few min)
```

Drop `--deploy` to just print the recommendation and the ready-to-commit YAML for review (nothing is pushed). 

Size for your traffic with `--seq`, `--users`, or `--workload`, force a serving tier with `--tier`, or point at a private/gated model
with `--hf-token`. See `./platformctl new-model --help` for all flags. 

Example with advanced flags
```bash
./platformctl new-model Qwen/Qwen3.8-27B-FP8 --tp 8 --seq 32768 --quant fp8 \
  --instance-type g6.48xlarge --worker-memory 120Gi \
  --tool-call-parser qwen3_xml \
  --extra-arg '["--reasoning-parser","qwen3","--kv-cache-dtype","fp8","--enable-prefix-caching"]' \
  --deploy \
  --hf-token <your-hf-token>
```

> ⚠️ **This might take 10-15 minutes to complete, until endpoint is ready!**

> ⚠️ **The recommended instance type is a sizing guide, not a guarantee.** It's
> computed from the model's memory footprint and current on-demand pricing. What
> Karpenter actually launches is decided at provisioning time from *real* capacity:
> it picks a compatible type from the GPU NodePool's allowed set based on what's
> available in your region/AZs at that moment - so the node you get (and its
> hourly cost) may differ from the recommendation. The model still fits and serves
> correctly; only the specific instance may vary. To override the selection, you may specify  `--instance-type`.

> ⚠️ **GPU nodes can be Spot.** The GPU NodePools allow Spot and On-Demand capacity,
> and Karpenter takes Spot when it is available. Spot is cheaper, and AWS can reclaim
> it at two minutes' notice; the model then restarts on a new node. For On-Demand
> only, remove `"spot"` from `gpu_capacity_types` in
> `terraform/30.eks/30.cluster/karpenter.tf` and from the capacity types in
> `terraform/30.eks/30.cluster/karpenter/gpu-*.yaml`, then apply.

> ℹ️ **g7 GPU nodes need Kubernetes 1.37.** g7 instances (NVIDIA RTX PRO 4500
> Blackwell) need NVIDIA driver 595, which the Bottlerocket NVIDIA AMIs include
> for Kubernetes 1.37 and later. On a 1.36 cluster the GPU node pools leave g7 out
> and `new-model` does not offer it; it becomes available after the cluster moves
> to 1.37. g7e is available on both versions.

7. Removing a model

```bash
./platformctl new-model --undeploy <name>   # add -y to skip the confirm prompt
```
`<name>` is the model's YAML file name without `.yaml`. The command finds the file
under `workloads/models/` or `workloads/scale-models/`, removes it, commits and
pushes; ArgoCD then removes the model and LiteLLM deregisters it.

## Credentials

- Open WebUI, the cluster dashboard, the LiteLLM UI and Langfuse sign in through
  Cognito. Three seed users exist (`admin@example.com`, `developer@example.com`,
  `user@example.com`); the dashboard admits the first two. Their passwords:
```bash
TF_WORKSPACE=<env> terraform -chdir=terraform/30.eks/30.cluster output -json sso_seed_user_passwords
```
- Langfuse also has a local admin (outputs `langfuse_admin_email` and `langfuse_admin_password`):
```bash
TF_WORKSPACE=<env> terraform -chdir=terraform/30.eks/30.cluster output -raw langfuse_admin_password
```
- LiteLLM UI without SSO: user `admin`, password = the LiteLLM master key:
```bash
kubectl -n ai-platform get secret litellm-secrets -o jsonpath='{.data.master-key}' | base64 -d
```
- ArgoCD (without Identity Center): user `admin`, password:
```bash
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath="{.data.password}" | base64 -d
```

## AWS European Sovereign Cloud

Check `example-esc.tfvars` for a working deployment config!

Known Issues

- Public ECR Repo equivalent not available. Karpenter, ACK, aws-application-networking (LB/Gateway), eks-distro will be loaded from `public.ecr.aws`.
- Requires NAT Gateway
- EKS Managed Capability not available - add-ons will be installed via Helm automatically instead `eks_capabilities = false`
- Bedrock (ESC): limited catalog - list what's invokable with `./platformctl new-model --source bedrock --list-available-models`. The AWS Price List API doesn't cover the ESC partition, so pass `--input-cost`/`--output-cost` when enrolling for accurate per-token cost tracking.

## Beyond the basics

**Serve a fine-tuned model.** Any HuggingFace model ID works - including a model
you've fine-tuned and pushed to HF (public, or private with a token). Point a
`VLLMEndpoint` (or `LLMDEndpoint`) at its HF ID and ship it with the same
`git push` loop. The platform **serves** models; you bring the training (fine-tuning
itself is out of scope).

**Scale-tier routing (llm-d).** For high-QPS or long, multi-turn/agentic
workloads, commit an `LLMDEndpoint` (see `workloads/scale-models/`) and the
optional llm-d tier schedules requests across vLLM replicas using live KV-cache,
prefix, and queue-depth signals, and supports prefill/decode disaggregation.
KEDA adds replicas as requests pile up and removes them when load drops.
[docs/demos/prefix-cache-routing.md](docs/demos/prefix-cache-routing.md) shows the
effect: the same GPUs and traffic through the llm-d router and through plain round
robin, measured with inference-perf and compared in llm-d's Prism.

**Scale to zero (llm-d).** Deploy with `./platformctl new-model <model> --min-replicas 0 --deploy`
and the model stops after 10 minutes without requests; Karpenter then removes its
GPU node, so an idle model costs nothing. The next request waits in the llm-d router
while a GPU node and the model start (a few minutes; up to 10 by default), then is
answered as usual. Tune it per model with `scaleToZeroAfterSeconds` and
`coldStartTimeoutSeconds`. Models default to `minReplicas: 1` (always warm). Two
limits: the idle time also runs while a new model is still loading, so send one
request after deploying to see it answer; and through the CloudFront edge a waiting
request is cut after 30 s (retry once the model is up). Demo and details:
[docs/demos/scale-to-zero.md](docs/demos/scale-to-zero.md).

**Cold starts.** A new GPU node pulls the vLLM serving image (about 10 GB) when it
starts, then loads the model's weights; from a new node to the first answer takes a
few minutes, longer for large models. Two optional layers shorten it: setting
`docker_hub_username` turns on the ECR pull-through cache (the image is pulled
through your ECR, with SOCI lazy-loading), and the S3 model-weight cache - a model's
HuggingFace weights under `s3://<cluster>-<account-id>-model-cache/hf/<org>/<model>/`
are synced to the node's disk by the serving initContainer, so vLLM does not pull
them from HuggingFace. Actual savings vary by model and instance.

**Platform Health Agent.** The cluster dashboard can watch for failures, investigate
them with an LLM, and propose a one-click fix - idle until you provide a Kiro key.
See **[its guide](platform/services/cluster-dashboard/PLATFORM-HEALTH-AGENT.md)**.

**Cost control.** Karpenter right-sizes and consolidates GPU nodes to match demand
and reclaims them when workloads are removed; `shared: true` time-slices one
physical GPU across up to 4 small models. The cluster dashboard's **Cost** view adds
a **tokens-per-dollar** efficiency leaderboard per model - combining live LiteLLM
throughput with the GPU/Bedrock cost basis the dashboard already tracks - so the
least cost-efficient models (and idle-but-billing ones) surface at a glance.

**Staying current (EKS addons).** All EKS managed addons (vpc-cni, CoreDNS,
kube-proxy, pod-identity, EBS CSI, metrics-server) are declared `most_recent = true`
in Terraform, so `terraform apply` converges them to the latest version. To catch a
version falling behind *between* applies, a weekly **report-only** GitHub Action
([`.github/workflows/addon-freshness.yaml`](.github/workflows/addon-freshness.yaml))
checks each managed addon against the newest available and opens a GitHub issue with
the exact `update-addon` commands when any is behind - it never mutates the cluster.
It's scoped to EKS **managed addons only**; the other components (LiteLLM, Open WebUI,
Langfuse, etc.) are pinned, and move with the platform's releases (see [Upgrading](#upgrading)). Enable it by setting the `ADDON_RECONCILER_*`
repo variables (see the workflow header).

**Teams (GitOps).** Onboard a team with an `AITeam` YAML in
`workloads/teams/` - it creates a `team-<name>` namespace with a GPU quota, RBAC,
namespace isolation (a default-deny **ingress** NetworkPolicy - only same-team and
platform namespaces can reach in), and a scoped LiteLLM key (budget + rpm/tpm).
Scaffold that YAML with `./platformctl onboard-team <name> [--gpu N --budget USD
--models a,b ...]` - it mirrors `new-model`: prints the manifest for review by
default, and with `--deploy` writes it, commits, and pushes so ArgoCD applies it.
To offboard a team, delete its YAML and push: its namespace goes at once, and its
LiteLLM team and API keys are revoked 15 to 30 minutes later (the team must be
missing on two checks in a row, so a brief gap during an upgrade cannot revoke keys).
The team then
calls the models served from the shared `inference` namespace with its own key;
`--models` limits which ones it may use. Pods in a team namespace cannot reach the
model servers directly, only through LiteLLM with the team's key (a NetworkPolicy
on `inference` admits every namespace except the team namespaces). Serving a model inside a team's own
namespace is **not supported in this release**: the serving pods need a service
account and a ConfigMap that exist only in `inference`.

**Who may change what.** Write access to the workloads repository is operator
access. A commit there deploys models (GPU nodes, Bedrock spend) and sets every
team's budget and quota, and the platform does not tell apart two people who can
commit to it. Teams use the platform with their API key; an operator deploys the
models they need. What the platform does enforce for every commit: models are
created in `inference` only and teams in `ai-platform` only, nothing cluster-wide
can be created, a model's registry entry belongs to the one resource it was made
for (a second resource with the same name is refused), and a Bedrock model can
only point at an AWS Bedrock endpoint. By default workloads live in this repo;
point `gitops_workloads_repo_url` at a separate repo to keep day-to-day model and
team changes apart from the platform's own code. See
[`workloads/models/README.md`](workloads/models/README.md).

**Single sign-on, per-user cost & budgets.** SSO ships enabled (`enable_sso`,
default on): Terraform stands up an **Amazon Cognito** user pool with a hosted login
page, role groups (`ai-platform-admins`/`ai-platform-developers`/`ai-platform-users`),
and three seed users - log in
by email (`admin@example.com` / `developer@example.com` / `user@example.com`),
whose generated passwords are the `sso_seed_user_passwords` Terraform output -
retrieve them any time (the `up` output scrolls away) with:

```bash
TF_WORKSPACE=<env> terraform -chdir=terraform/30.eks/30.cluster output -json sso_seed_user_passwords
```

Open WebUI, the LiteLLM admin UI, and Langfuse all federate to Cognito, and Open
WebUI forwards the signed-in identity so **cost is attributed per user** in
LiteLLM's spend reports.
LiteLLM also enforces a **default per-user budget + rpm/tpm throttle** on the chat
path (from that forwarded identity, no keys needed) and caps any API key a user
mints for themselves - tune the defaults in
[`platform/services/litellm/litellm.yaml`](platform/services/litellm/litellm.yaml).
It works out of the box over `./platformctl tunnel` (Cognito allows `localhost`
callbacks); bring your own enterprise IdP by federating it into the pool. Cognito is
the only new hard dependency - Identity Center stays required only for ArgoCD SSO.
For **public HTTPS** access (and to protect the dashboard behind auth), opt in to
the CloudFront edge with `./platformctl edge cloudfront` - Terraform stands up a
CloudFront **VPC origin** to the private ALB, with a free `*.cloudfront.net`
certificate (no domain needed) and the Cognito callbacks wired automatically. For
your own domain, `./platformctl edge domain` (internet-facing ALB + your ACM cert).
See **[docs/cloudfront-edge.md](docs/cloudfront-edge.md)** for how it works and the
edge gotchas the Terraform handles.

---

## Upgrading

The platform is released as tagged versions (`vYYYY.MM.N`). A release is a set of
component versions that was installed from scratch and upgraded from the previous
release on real clusters before it was tagged; the sets are listed in
[docs/validated-versions.md](docs/validated-versions.md), and each release has notes
under [docs/releases/](docs/releases/) saying what changed and what, if anything, to do
first.

To move an existing environment to the newest release:

```bash
git remote add upstream <url of the repository you forked from>   # once
./platformctl upgrade <env>
```

It fetches the releases, applies them one at a time (Terraform first, then your
GitOps branch) and checks the platform after each. `--plan-only` shows what the next
release would change. See [UPGRADING.md](UPGRADING.md).

## Cleanup

```bash
./platformctl down dev         # for dev.tfvars
```

Walks the six terraform stages in reverse
(`oss-obs → native-obs → addons → cluster → iam → networking`). On a healthy
cluster that has been idle, it finishes in ~25 minutes. On a cluster that's
been actively running models, expect **30–45 min**. The script does **not** touch
the bootstrap state (S3 `tfstate-<account>` + DynamoDB `tfstate-lock`), so a
subsequent `./platformctl up <env>` still works.

### If `down` stops

* **`Error acquiring the state lock`** - a previous `terraform` run was
  killed mid-flight. Find the lock ID in the error and run
  `terraform -chdir=terraform/<stage> force-unlock -force <id>`.
* **`kubernetes_namespace.ai_platform: Still destroying...`** for many
  minutes - a `NetworkPolicy` finalizer (`networking.k8s.aws/resources`)
  is waiting for the VPC CNI controller, which has already been destroyed.
  Strip the finalizers manually:
  `kubectl get networkpolicies -n ai-platform -o name | xargs -I {} kubectl patch -n ai-platform {} --type=merge -p '{"metadata":{"finalizers":[]}}'`
* **`ECR Repository ... not empty`** - empty it with `aws ecr batch-delete-image`, then re-run.
* **Subnet stuck destroying for 15+ min** - almost always an orphan
  Karpenter EC2 instance still pinning the subnet; terminate it, then re-run.

When in doubt, the final state should match this:

```bash
# <cluster-name> is <resources_prefix>-<env>, for example ai-platform-dev.
# Each should return nothing for the environment you destroyed:
aws eks describe-cluster --name <cluster-name> --query cluster.status     # expect: ResourceNotFoundException
aws ec2 describe-vpcs --filters "Name=tag:Name,Values=<cluster-name>" --query 'Vpcs[].VpcId'
aws s3 ls | grep "<cluster-name>-"
aws iam list-roles --query "Roles[?contains(RoleName, '<cluster-name>')].RoleName"
```
The last two match by name, so they also list a sibling environment whose name
starts the same way (`<cluster-name>2`); those are not leftovers.

---

## Repository layout

```
argocd/bootstrap/   ApplicationSets (platform services + self-service workloads)
platform/
  config/           BedrockModel CRD (bedrockmodel-crd.yaml) - Bedrock enrollment
  config/kro/       VLLMEndpoint · LLMDEndpoint · LLMDDisaggEndpoint · AITeam (the API)
  services/         litellm, litellm-sync, open-webui, langfuse, langfuse-clickhouse,
                    gpu-operator, cluster-dashboard (+ Platform Health Agent),
                    inference-gateway
workloads/          Self-service YAMLs: models/ · scale-models/ · teams/
platformctl         The unified CLI (use · up · status · tunnel · allow-ip · edge · new-model · onboard-team · upgrade · down · list-envs)
ops/                platformctl implementation: ops/lib/ (helpers) · ops/image/ (cold-start build helpers) · ops/demos/ (demo scripts)
terraform/          Infrastructure modules (VPC → IAM → EKS → observability)
releases/           One manifest per release, read by ./platformctl upgrade
docs/               cloudfront-edge · validated-versions · releases/ (notes per release) · demos/
tests/              Unit tests for platformctl, the ops helpers and repo-wide guards
UPGRADING.md        How to upgrade an environment to a newer release
.github/workflows/  ci (pre-merge validation) · addon-freshness (weekly report-only EKS-addon drift check)
```

## Acknowledgments

Infrastructure based on [Automated Provisioning of Application-Ready Amazon EKS Clusters](https://aws-solutions-library-samples.github.io/compute/automated-provisioning-of-application-ready-amazon-eks-clusters.html)
from the AWS Solutions Library, extended with EKS Managed Capabilities,
GPU-optimized Karpenter NodePools, and the self-service AI platform layer.

## License

This sample is licensed under **MIT-0** (see [LICENSE](LICENSE)). It does not
vendor any third-party source code; third-party components are pulled at deploy
time from their official registries/charts and remain under their own licenses.
The one exception is two font files the cluster dashboard serves, redistributed
under the SIL Open Font License 1.1.
See [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES) for attribution.

> Although this repository is released under the MIT-0 license, its chat-UI
> component uses the third-party Open WebUI project. The Open WebUI project's
> licensing includes the Open WebUI License (a modified BSD-3-Clause with a
> branding-retention clause). It is pulled at runtime by image reference and is
> not part of this sample's source; operators who deploy the sample pull that
> image and are subject to its terms.

Nothing in this sample needs a paid license to run as shipped. A few points are
worth knowing before production use: the LiteLLM image includes a proprietary
package, LiteLLM's admin UI SSO is free for up to 5 users, per-team logging is
documented by LiteLLM as an Enterprise feature, and Langfuse, vLLM and
ClickHouse send telemetry by default. Details, and the opt-out where there is one:
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES), "Licensing notes".

Each install also creates an empty AWS CloudFormation stack named
`tracking-stack-<id>` (`terraform/10.networking/main.tf`). Its description carries
the ID of the AWS guidance this sample builds on, which lets AWS count deployments
of it. It holds no resources and costs nothing; remove that resource block to opt
out.
