# Inference Platform on Amazon EKS

Serve open-weight models on your own GPUs and Amazon Bedrock models side by side, behind one
OpenAI-compatible API, in your AWS account and region (including the AWS European Sovereign Cloud).

The platform's operators deploy a model by committing a short YAML file, usually written by
`./platformctl new-model`. Argo CD applies it, Karpenter launches a GPU node, vLLM serves the model,
and LiteLLM puts it on the API. Teams call the models they are given with their own API key, budget
and rate limits; Langfuse traces every request.

**Stack:** Amazon EKS · Argo CD · kro · Karpenter · vLLM · LiteLLM · Open WebUI · Langfuse, with an
optional llm-d tier (Gateway API Inference Extension) for routing and autoscaling.

For a guided introduction, read
[Ship AI Models Like You Ship Code](https://builder.aws.com/content/2rkzxANLmLWqyDvuf2cLxHJAQB2/ship-ai-models-like-you-ship-code-a-self-service-inference-platform-on-amazon-eks).

## Architecture

![Architecture](docs/img/architecture.png)

```
git push → Argo CD syncs → kro turns the YAML into Kubernetes objects
         → Karpenter launches a GPU node → vLLM loads the model
         → LiteLLM registers it on the /v1 API (Open WebUI, team keys, Langfuse traces)
```

The platform's interface is a set of custom resources in the workloads repository:

| Resource | What it does |
|---|---|
| `VLLMEndpoint` | The default: one model on vLLM, with a fixed number of replicas (1 unless `new-model --users` sizes more) |
| `LLMDEndpoint` | llm-d tier: KV-cache-, prefix- and load-aware routing across replicas, autoscaling with KEDA, scale to zero |
| `LLMDDisaggEndpoint` | llm-d with separate, independently autoscaled prefill and decode pools |
| `MultiNodeEndpoint` | One model across 2 to 8 identical GPU nodes (LeaderWorkerSet) |
| `BedrockModel` | An Amazon Bedrock model on the same API; no GPU, no pod |
| `AITeam` | A team: namespace, RBAC, quota, NetworkPolicy, LiteLLM team with budget, rate limits and an API key |

The definitions are in `platform/config/kro/` and `platform/config/bedrockmodel-crd.yaml`; a change
there applies to every model or team.

**Who may change what.** Write access to the workloads repository is operator access: a commit there
deploys models (GPU nodes, Bedrock spend) and sets every team's budget and quota. Teams do not deploy
models; they use the ones an operator gave them, through LiteLLM with their key. For every commit the
platform enforces: models only in the `inference` namespace, teams only in `ai-platform`, nothing
cluster-wide, a model's LiteLLM entry belongs to the one resource that created it, and a
`BedrockModel` can only point at an Amazon Bedrock endpoint. Pods in team namespaces cannot reach the
model servers directly, only through LiteLLM. To keep model and team changes apart from the platform's code, point
`gitops_workloads_repo_url` at a separate repository (see
[workloads/models/README.md](workloads/models/README.md)).

## Prerequisites

**Tools** on the machine you run `./platformctl` from:

- AWS CLI v2 with credentials (`aws sts get-caller-identity` works)
- Terraform 1.7.0 or newer, kubectl, make, jq, git, curl
- python3 3.9 or newer, with boto3
- The [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html) for the AWS CLI (for `./platformctl tunnel`)

**AWS permissions.** `up` creates a VPC, the EKS cluster, IAM roles, security groups, a Cognito
user pool, S3 buckets, a DynamoDB table and KMS keys: use an administrator role, or one with the same
rights. The identity that runs `up` gets cluster-admin on the new cluster.

**For self-hosted models:** EC2 service quota for the GPU instance types you plan to use.
`new-model` tells you when the quota is too low and prints the increase request.

**For Bedrock models:** the account must be able to invoke the model in Amazon Bedrock.

**Only with `eks_capabilities = true`** (Argo CD and kro run as EKS Managed Capabilities; not
available in the European Sovereign Cloud): an IAM Identity Center instance. Its ARN, its region
(often not your deploy region) and the SSO user who gets Argo CD admin go in
`cluster_config.capabilities_config` in the tfvars (`argocd_idc_instance_arn`, `argocd_idc_region`,
`argocd_rbac_mappings`; see the commented block in `example.tfvars`). To find them:

```bash
# Instance ARN and identity store id (try the regions you may have enabled it in):
for r in us-east-1 us-west-2 eu-west-1 eu-central-1; do
  aws sso-admin list-instances --region $r --query 'Instances[].[InstanceArn,IdentityStoreId]' --output text; done
# The user id (not the user name) for argocd_rbac_mappings:
aws identitystore list-users --identity-store-id <d-xxxx> --region <idc-region> \
  --query 'Users[].[UserName,UserId]' --output text
```

## Quick start

> ⚠️ This creates billable infrastructure: an EKS cluster and, when you deploy a model, GPU nodes.
> Remove it with [Cleanup](#cleanup) when you are done. The UIs sit behind an internal ALB (no public
> IP); see [SECURITY.md](SECURITY.md).

**1. Fork and clone.** Fork this repository on GitHub. Argo CD reads your fork and
`new-model --deploy` pushes to it. A fork of a public repository is public, which is what the
platform expects: it does not configure Git credentials for Argo CD, so a private repository needs an
Argo CD repository Secret that you create yourself.

```bash
git clone https://github.com/YOUR-ORG/YOUR-FORK.git
cd YOUR-FORK          # run every command from the repository root
```

**2. Configure.**

```bash
cp terraform/00.global/vars/example.tfvars terraform/00.global/vars/dev.tfvars
```

In `dev.tfvars`:
- set `region` and `gitops_repo_url` (your fork);
- uncomment `cluster_endpoint_public_access_cidrs` and set your IP (`["203.0.113.10/32"]`; a /16 or
  narrower). The EKS API accepts only these addresses.

The file name is the environment name: `dev.tfvars` is environment `dev`.

**3. Install.**

```bash
./platformctl up dev
```

It creates the Terraform state backend, the VPC, the cluster and every platform service, then points
`kubectl` at the new cluster. No model is deployed. When you work from another IP later, run
`./platformctl allow-ip` (`--keep` adds the IP instead of replacing the list).

**4. Check it.**

```bash
./platformctl tunnel          # stays in the foreground
./platformctl status --check  # in a second terminal: LiteLLM, a test chat, Langfuse
```

The tunnel serves Open WebUI on http://localhost:8080, LiteLLM on http://localhost:4000, Langfuse on
http://localhost:3000, the cluster dashboard on http://localhost:9090 and, when Argo CD is
self-managed, Argo CD on https://localhost:8090 (with `eks_capabilities = true` its UI has its own
URL: the `argocd_url` Terraform output). Logins: [Sign-ins](#sign-ins).

**5. Add a Bedrock model** (no GPU; on the API within seconds of the sync).

```bash
./platformctl new-model --source bedrock --list-available-models   # what this region can invoke
./platformctl new-model --source bedrock nova-lite --deploy
```

`new-model` picks the invocation id (the region's geography inference profile, else a global
profile, else the model id) and its price, from the AWS Price List API. Where the Price List API has
no price (for example the European Sovereign Cloud), pass `--input-cost` and `--output-cost` (USD per
token). **Data residency:** an inference profile can process requests in other regions. If requests
must stay in one region, check the invocation id that `--list-available-models` shows before you
enroll the model.

**6. Deploy a self-hosted model.**

```bash
./platformctl new-model Qwen/Qwen2.5-1.5B-Instruct            # the recommendation only
./platformctl new-model Qwen/Qwen2.5-1.5B-Instruct --deploy   # write, commit, push, follow
```

`new-model` reads the model from Hugging Face, sizes its GPU memory, compares the GPU instance types
in the region and applies the model's recipe from [recipes.vllm.ai](https://recipes.vllm.ai) when
there is one (image, parallelism and flags per GPU type). With `--deploy` it shows the manifest (or
the change to it) and asks, writes `workloads/models/inference/<name>.yaml`
(`workloads/scale-models/` for the llm-d kinds), commits, pushes, syncs Argo CD and follows the
model until it answers a test request, or says why it is stuck and what to do. `--no-wait` skips the
following; `./platformctl new-model --status <name>` picks it up again.

To push, `--deploy` needs your checkout on the branch Argo CD follows (`gitops_revision`, `main` by
default), with an upstream and nothing unpushed. Useful options (`./platformctl new-model --help`
lists them all):

| Option | Use |
|---|---|
| `--users N`, `--seq N`, `--workload chat\|code\|rag\|batch\|summarization` | Size for your traffic |
| `--instance-type TYPE` | Pin the instance type instead of the recommendation |
| `--min-replicas 0` | Scale to zero when idle (an `LLMDEndpoint`, see [Serving tiers](#serving-tiers)) |
| `--tier llm-d` / `--tier llm-d-disagg` | The llm-d tiers |
| `--nodes N` | One model across N nodes |
| `--hf-token TOKEN` | A gated or private model (`--deploy` also stores it as the `hf-token` Secret) |
| `--show-manifest` | Print the YAML without deploying |

The model's name is the last part of its id, in lower case, with `.` and `_` turned into `-`
(`qwen2-5-1-5b-instruct`). Model weights are not covered by this repository's license: check each
model's license, including commercial use and redistribution.

**7. Give a team access and call the model.**

```bash
./platformctl onboard-team my-team --models qwen2-5-1-5b-instruct --deploy
```

Options: `--budget USD` (default 100), `--rpm`, `--tpm`, `--gpu N`. Once Argo CD has applied it:

```bash
export API_KEY=$(kubectl -n team-my-team get secret my-team-api-key -o jsonpath='{.data.api-key}' | base64 -d)
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen2-5-1-5b-instruct","messages":[{"role":"user","content":"Hello!"}]}'
```

From a pod in the cluster the API is `http://litellm.ai-platform.svc.cluster.local:4000/v1`; the
team's `welcome` ConfigMap has the commands for it. From outside the cluster, use the
[CloudFront edge](#public-access-and-sign-in).

**8. Remove a model or a team.**

```bash
./platformctl new-model --undeploy qwen2-5-1-5b-instruct   # also works for Bedrock models
```

To offboard a team, delete its file under `workloads/teams/` and push: its namespace goes at once,
its LiteLLM team and keys 15 to 30 minutes later.

## Sign-ins

Open WebUI, the dashboard, the LiteLLM UI and Langfuse sign in through Amazon Cognito with three
users: `admin@example.com`, `developer@example.com` and `user@example.com` (the dashboard admits the
first two). Run these from the checkout you ran `up` from; in a new clone run
`make -C terraform ENVIRONMENT=<env> MODULE=./30.eks/30.cluster init` first.

```bash
TF_WORKSPACE=<env> terraform -chdir=terraform/30.eks/30.cluster output -json sso_seed_user_passwords
TF_WORKSPACE=<env> terraform -chdir=terraform/30.eks/30.cluster output -raw langfuse_admin_password  # Langfuse's local admin
kubectl -n ai-platform get secret litellm-secrets -o jsonpath='{.data.master-key}' | base64 -d          # LiteLLM UI: user admin
```

Argo CD: when self-managed (`eks_capabilities = false`), user `admin` and
`kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d`.
With `eks_capabilities = true`, sign in with Identity Center at the `argocd_url` Terraform output.

## Operating the platform

### Serving tiers

`new-model` writes a `VLLMEndpoint` unless you ask for another kind. `--tier llm-d` writes an
`LLMDEndpoint` (routing and autoscaling); `--tier llm-d-disagg` needs a prefill/decode recipe for the
model on recipes.vllm.ai and refuses without one. `--nodes N`, or a model no single node in the region
can hold, gives a `MultiNodeEndpoint`. With the platform's vLLM image (v0.33.0), a multi-node model's
GPUs communicate over TCP; EFA is used with vLLM images from v0.34.0.
[docs/demos/prefix-cache-routing.md](docs/demos/prefix-cache-routing.md) compares llm-d routing with
round robin on the same GPUs.

**Scale to zero:** `./platformctl new-model <model> --min-replicas 0 --deploy`. The model stops after
10 minutes without requests (longer for a model that is slow to load), and Karpenter removes its GPU
node. The next request waits in the llm-d router while a node and the model start; `new-model` sets
that wait to between 10 and 15 minutes. Set the client's timeout above it. Through the CloudFront
edge a waiting request is cut after 30 s. The idle timer also runs while a new model is still loading.
Details: [docs/demos/scale-to-zero.md](docs/demos/scale-to-zero.md).

### Large models and cold starts

A new GPU node pulls the vLLM image (about 10 GB) and then the weights.
`./platformctl cache-model <model>` copies the weights once to the cluster's S3 model cache
(`s3://<cluster>-<account>-model-cache/weights/`); models deployed after that stream them from S3
into GPU memory (`streamFromCache: true`, written by `new-model`). The cache is kept by
`./platformctl down` unless you delete it. Setting `TF_VAR_docker_hub_username` and
`TF_VAR_docker_hub_access_token` before `up` pulls images through an ECR pull-through cache with SOCI
lazy loading. `./platformctl capacity <instance-type>` lists the Capacity Block offerings and your reservations
for a GPU type (read only).

### GPU capacity and cost

- GPU nodes are Spot when Spot is available, else On-Demand; AWS can reclaim Spot with two minutes'
  notice, and the model then restarts on a new node. For On-Demand only: remove `"spot"` from
  `gpu_capacity_types` in `terraform/30.eks/30.cluster/karpenter.tf` (the `gpu-inference` and
  `gpu-large` pools) and from the `karpenter.sh/capacity-type` values in `karpenter/gpu-shared.yaml`,
  `gpu-prefill.yaml` and `gpu-decode.yaml`, then apply.
- The recommended instance type is a guide. When the model has a recipe, `new-model` pins the
  recipe's GPU type; Karpenter picks the instance at launch from what is available. `--instance-type` pins the instance
  (`VLLMEndpoint`; the llm-d kinds keep its GPU type).
- Each GPU NodePool has a GPU limit; lower it in `terraform/30.eks/30.cluster/karpenter/` to bound
  cost. Karpenter removes empty GPU nodes after 5 minutes. `shared: true` puts up to 4 small models on
  one GPU (time-sliced).
- g7 instances (RTX PRO 4500 Blackwell) need NVIDIA driver 595, which the GPU nodes have from
  Kubernetes 1.37 (the default). On 1.36 the GPU pools leave g7 out.
- The dashboard's Cost view shows each model's cost, tokens per dollar, and models that cost money
  without traffic.

### Public access and sign-in

The UIs are on an internal ALB, reached with `./platformctl tunnel`. For HTTPS from outside,
`./platformctl edge cloudfront` puts a CloudFront distribution in front of it (a `*.cloudfront.net`
certificate, no domain needed). `./platformctl edge domain` prints the steps for your own domain.
See [docs/cloudfront-edge.md](docs/cloudfront-edge.md). To use your company's identity provider,
federate it into the Cognito user pool. Open WebUI passes the signed-in user to LiteLLM, which
tracks cost per user and applies a default per-user budget and rate limit (set in
[platform/services/litellm/litellm.yaml](platform/services/litellm/litellm.yaml)).

### Platform Health Agent

The dashboard can watch for failures, investigate them with an LLM and propose a fix for an admin to
approve. It stays idle until you add a Kiro API key:
[PLATFORM-HEALTH-AGENT.md](platform/services/cluster-dashboard/PLATFORM-HEALTH-AGENT.md).

### EKS add-ons

The EKS managed add-ons use `most_recent = true`, so a Terraform apply moves them to the newest
version. [.github/workflows/addon-freshness.yaml](.github/workflows/addon-freshness.yaml) checks them
weekly and opens an issue when one is behind; it changes nothing (set the `ADDON_RECONCILER_*`
repository variables to enable it). The other components move with the platform's releases.

## AWS European Sovereign Cloud

Start from [terraform/00.global/vars/example-esc.tfvars](terraform/00.global/vars/example-esc.tfvars).
Differences:

- EKS Managed Capabilities are not available: keep `eks_capabilities = false` (Argo CD and kro are
  installed with Helm).
- Karpenter and ACK images come from `public.ecr.aws`, which needs the NAT gateway.
- Bedrock has fewer models (`--list-available-models`), and the Price List API has no prices: pass
  `--input-cost` and `--output-cost`.

## Upgrading

Releases are tagged `vYYYY.MM.N`. Each was installed from scratch and upgraded from the previous
release on real clusters before it was tagged ([docs/validated-versions.md](docs/validated-versions.md));
its notes are in [docs/releases/](docs/releases/).

```bash
git remote add upstream https://github.com/aws-samples/sample-eks-inference-platform.git   # once
./platformctl upgrade dev
```

It applies the releases one at a time (Terraform, then your Git branch) and checks the platform after
each. `--plan-only` shows what the next release changes. See [UPGRADING.md](UPGRADING.md).

## Cleanup

```bash
./platformctl down dev
```

It drains the GPU nodes, destroys the Terraform stages in reverse order and removes what is left
behind. It keeps the Terraform state backend
(S3 bucket `tfstate-<account>`, DynamoDB table `tfstate-lock`), so `up` works again later, and asks
whether to delete the S3 model cache (kept when there is no terminal;
`PLATFORM_DELETE_MODEL_CACHE=1` deletes, `=0` keeps). `--purge` also removes the environment's tfvars
and Terraform workspaces. The state backend and a kept cache cost money until you delete them.

If `down` stops:
- `Error acquiring the state lock`: a Terraform run was killed. Run
  `terraform -chdir=terraform/<stage> force-unlock -force <lock-id>` and run `down` again.
- `kubernetes_namespace.ai_platform: Still destroying...` for many minutes: remove the NetworkPolicy
  finalizers:
  `kubectl get networkpolicies -n ai-platform -o name | xargs -I {} kubectl patch -n ai-platform {} --type=merge -p '{"metadata":{"finalizers":[]}}'`
- Anything else: run `./platformctl down dev` again; it continues where it stopped.

To check nothing is left (the cluster name is `<resources_prefix>-<env>`, e.g. `ai-platform-dev`):

```bash
aws eks describe-cluster --name ai-platform-dev --region <region>   # expect ResourceNotFoundException
aws ec2 describe-vpcs --region <region> --filters "Name=tag:Name,Values=ai-platform-dev" --query 'Vpcs[].VpcId'
aws s3 ls | grep "ai-platform-dev-"
```

## Repository layout

```
argocd/bootstrap/   Helm chart: the ApplicationSets for platform services and workloads, the AppProjects
platform/config/    kro definitions (kro/), the BedrockModel CRD, ingress, RBAC, team offboarding
platform/services/  litellm, litellm-sync, open-webui, langfuse, langfuse-clickhouse, gpu-operator, lws,
                    efa-device-plugin, inference-gateway, cluster-dashboard (+ Platform Health Agent)
workloads/          What operators commit: models/inference/, scale-models/, teams/
platformctl         The CLI: up, down, use, list-envs, status, tunnel, allow-ip, edge, new-model,
                    cache-model, capacity, onboard-team, upgrade
ops/                Helpers platformctl calls: lib/ (new-model's recommender and others), image/, demos/
terraform/          Networking → IAM → EKS → add-ons → observability
releases/           One manifest per release, read by ./platformctl upgrade
docs/               Release notes, validated versions, the CloudFront edge, demos
tests/              Tests for platformctl, the helpers and repository-wide checks
```

## Acknowledgments

The infrastructure is based on
[Automated Provisioning of Application-Ready Amazon EKS Clusters](https://github.com/aws-solutions-library-samples/guidance-for-automated-provisioning-of-application-ready-amazon-eks-clusters)
from the AWS Solutions Library.

## License

This sample is licensed under **MIT-0** (see [LICENSE](LICENSE)). It does not vendor third-party
source code; third-party components are pulled at deploy time from their official registries and
charts and remain under their own licenses. The exception is two font files the cluster dashboard
serves, under the SIL Open Font License 1.1. Model weights remain under each model's own license. See
[THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).

> The chat UI is the third-party Open WebUI project, under the Open WebUI License (a modified
> BSD-3-Clause with a branding-retention clause). It is pulled at run time by image reference and is
> not part of this sample's source; operators who deploy it are subject to its terms.

Nothing in this sample needs a paid license to run as shipped. Before production use, note: the
LiteLLM image includes a proprietary package, LiteLLM's admin UI SSO is free for up to 5 users,
per-team logging is documented by LiteLLM as an Enterprise feature, and Langfuse, vLLM and
ClickHouse send telemetry by default. Details and opt-outs: [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES),
"Licensing notes".

Each install creates a CloudFormation stack named `tracking-stack-<id>`
(`terraform/10.networking/main.tf`) whose description carries the ID of the AWS guidance this sample
builds on, which lets AWS count deployments. It holds one empty placeholder resource and costs
nothing; remove that resource block to opt out.
