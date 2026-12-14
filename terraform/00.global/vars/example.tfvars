# VPC CIDR for the platform network. The ALB frontend security group
# (terraform/30.eks/30.cluster/alb-security-group.tf) derives its in-VPC allow
# rules from this automatically, so the CloudFront edge + SSM tunnel keep working
# whatever you set here — no manifest edits needed.
vpc_cidr = "10.10.0.0/16"

# AWS region to deploy this environment into. platformctl pins AWS_REGION from
# this so Terraform, kubeconfig, and the CLI stay on the same region, and derives
# the cluster name (<resources_prefix>-<env>) for use/status/tunnel.
region = "us-east-1" # REPLACE with your region, e.g. eu-central-1

tags = {}

shared_config = {
  resources_prefix = "ai-platform"
}

# Operator CIDR allowlist for the EKS PUBLIC API endpoint. REQUIRED whenever
# private_eks_cluster = false (below): a plan-time check refuses to expose the
# control plane to 0.0.0.0/0. Set this to the public egress IP/CIDR(s) you run
# platformctl/kubectl from (office, VPN, CI), then uncomment the line below.
# Left commented, the variable defaults to [] and the plan fails closed with a
# clear "not scoped" message — instead of a CIDR parse error on the placeholder.
# Each range must be /16 or narrower (a plan-time check refuses broader ones).
# cluster_endpoint_public_access_cidrs = ["<REPLACE>/32"]   # e.g. ["203.0.113.10/32"]

cluster_config = {
  kubernetes_version = "1.37"
  eks_auto_mode      = false

  # private_eks_cluster false = public+private API endpoint (works with laptop provisioning — this is
  # what ./platformctl up assumes). When false you MUST scope the public endpoint
  # with cluster_endpoint_public_access_cidrs above (a plan-time check refuses an
  # empty or 0.0.0.0/0 allowlist). true = PRIVATE-ONLY endpoint: the cluster API
  # is reachable only from inside the VPC, so you must run Terraform/platformctl
  # from a host in the VPC (bastion EC2, CloudShell-in-VPC, or over a VPN into the
  # VPC) — a laptop over the public internet CANNOT provision it (the kubernetes/
  # kubectl/helm resources will time out on the private endpoint). Leave false
  # unless you have that in-VPC path.
  private_eks_cluster = false

  create_mng_system = true # Not required when using auto mode — runs Karpenter, CoreDNS, VPC CNI

  capabilities = {
    kube_proxy    = true # kube proxy
    networking    = true # VPC CNI
    coredns       = true # CoreDNS
    identity      = true # Pod Identity
    autoscaling   = true # Karpenter
    blockstorage  = true # EBS CSI Driver
    loadbalancing = true # LB Controller

    # Use EKS Managed Capabilities (kro, argocd, ack). 
    # If false, deployed via Helm automatically instead.
    # If true, requires Identity Center (see capabilities_config)
    eks_capabilities = false # Note: NOT available in the ESC partition

    gitops = true  # ArgoCD — if eks_capabilities = true, requires Identity Center, see below
    kro    = true  # Kube Resource Orchestrator, required by ArgoCD pipeline
    ack    = false # AWS Controllers for Kubernetes, not used by this solution
  }

  # Required when gitops = true & eks_capabilities = true
  # See: https://docs.aws.amazon.com/eks/latest/userguide/argocd.html
  #
  # IAM Identity Center is ONE instance per account and is often enabled in a
  # different region than where you deploy this platform. argocd_idc_region is
  # therefore INDEPENDENT of `region` above — set it to the region your Identity
  # Center instance actually lives in (it may or may not match your deploy region).
  # Discover the instance ARN + identity store, and a user id, with:
  #   for r in us-east-1 us-west-2 eu-west-1 eu-central-1; do \
  #     aws sso-admin list-instances --region $r \
  #       --query 'Instances[].[InstanceArn,IdentityStoreId]' --output text; done
  #   aws identitystore list-users --identity-store-id <d-xxxx> --region <idc-region> \
  #     --query 'Users[].[UserName,UserId]' --output text

  #  capabilities_config = {
  #    argocd_idc_instance_arn = "arn:aws:sso:::instance/ssoins-XXXXXXXXXX" # REPLACE
  #    argocd_idc_region       = "us-east-1"                                # REPLACE — the Identity Center instance's region (may differ from `region`)
  #    argocd_rbac_mappings = [
  #      {
  #        role = "ADMIN"
  #        identities = [
  #          { id = "REPLACE-WITH-SSO-USER-ID", type = "SSO_USER" } # REPLACE — a UserId from `aws identitystore list-users` above (NOT the user name)
  #        ]
  #      }
  #    ]
  #  }

}

observability_configuration = {
  aws_oss_tooling    = false #Amazon Managed Grafana
  aws_native_tooling = false #Amazon CloudWatch Observability EKS
}

# ECR Pull-Through Cache (optional) — ~60% faster image pulls
# Set via environment variables, not in this file:
#   export TF_VAR_docker_hub_username="your-dockerhub-username"
#   export TF_VAR_docker_hub_access_token="dckr_pat_XXXXXXXXXX"
# Limit: the cache has fixed names (secret ecr-pullthroughcache/docker-hub, ECR
# prefix docker-hub), so it exists once per account and region. Export these for
# ONE environment per account and region only; a second one fails on "already exists".

# GitOps repository — ArgoCD syncs the platform from this repo.
# Required when cluster_config.capabilities.gitops = true.
# FORKING = set this ONE value. Terraform renders the root `bootstrap`
# Application (a Helm app-of-apps) and passes this URL down as a Helm value, so
# every ApplicationSet inherits it — no other git file to edit.

gitops_repo_url = "https://github.com/YOUR-ORG/REPLACE-WITH-YOUR-REPO.git"
gitops_revision = "main"

# Workloads repo (optional). Leave empty (default) to keep models/, teams/,
# scale-models/ in the SAME repo above (single-repo, simplest). Set to a
# separate repo to keep model and team changes apart from the platform's own
# code. Write access to it is OPERATOR access (a commit there deploys models and
# sets every team's budget): do not give it to the teams that use the platform.
# See workloads/models/README.md.
# gitops_workloads_repo_url = "https://github.com/YOUR-ORG/ai-platform-workloads.git"

# EC2 Capacity Blocks / Capacity Reservations (optional) — frontier GPU capacity.
# Instances like p6-b300.48xlarge (8x B300 — what trillion-param-class models such
# as moonshotai/Kimi-K3 need) have no practical on-demand pool: reserve a Capacity
# Block for ML in the EC2 console, then list the reservation ID(s) here. The
# gpu-inference NodePool will prioritize the reserved capacity and fall back to
# on-demand/spot for everything else. Leave unset for the default (no reservations).
# gpu_capacity_reservation_ids = ["cr-0123456789abcdef0"]

# GPU node data-volume size in GiB (optional). Default 0 = 200 GiB. Container
# images and model weights are staged on this volume (hf-cache),
# so raise it for very large models — Kimi-K3's ~1.5 TiB MXFP4 weights need >= 2000.
# gpu_node_volume_size_gib = 2000

# Platform Health Agent (optional) — autonomous incident investigation/remediation.
# NOT a Terraform concern: it ships as a component of the cluster-dashboard
# ArgoCD app (always deployed, ai-platform namespace) and idles until you create
# its Kiro API key Secret with kubectl — same pattern as the hf-token Secret:
#   kubectl create secret generic platform-health-agent-secrets \
#     -n ai-platform --from-literal=KIRO_API_KEY="kr-..."   # get from https://kiro.dev/
#   kubectl rollout restart deployment event-watcher -n ai-platform
# See platform/services/cluster-dashboard/PLATFORM-HEALTH-AGENT.md.

# Amazon Bedrock (default: enabled) — exposes frontier models (e.g. Claude
# Sonnet 4.6) through LiteLLM with zero GPUs. Requires Bedrock model access
# enabled in-account for the target model (one-time AWS console toggle).
# enable_bedrock = true

# SSO + per-user cost attribution (default: enabled). Ships a Cognito user pool
# with a hosted login page, role groups (ai-platform-admins / ai-platform-developers / ai-platform-users), and three
# seed users whose generated passwords are surfaced as the `sso_seed_user_passwords`
# Terraform output. SSO works out of the box via `./platformctl tunnel` (Cognito
# permits localhost callbacks). Open WebUI / LiteLLM UI / Langfuse federate to it;
# per-user cost shows up in LiteLLM spend reports. Identity Center is still only
# needed for ArgoCD SSO.
#   enable_sso = true
#
# Public front door (CloudFront). Opt-in, billable per distribution. When true,
# Terraform stands up CloudFront VPC origins to the private ALB with a free
# *.cloudfront.net cert and wires the Cognito callbacks automatically — no
# sso_public_urls needed. Enable it AFTER `up` (the ALB must exist), most easily
# via `./platformctl edge cloudfront`:
#   enable_cloudfront_edge = false
#
# For your OWN domain on an internet-facing ALB instead, leave the edge off and
# set the per-UI public base URLs here so the browser OIDC redirects resolve
# publicly (tunnel keeps working too):
#   sso_public_urls = {
#     open-webui = "https://webui.your-domain.com"
#     litellm    = "https://litellm.your-domain.com"
#     langfuse   = "https://langfuse.your-domain.com"
#     oauth2-proxy = "https://dashboard.your-domain.com"   # the cluster dashboard
#   }
# To federate your own enterprise IdP, add it to the Cognito pool (SAML/OIDC).

# Langfuse first-boot init (tracing live on the first call — no manual setup).
# Langfuse's sign-in URL follows the front door by itself: the tunnel, the
# CloudFront edge, or sso_public_urls.langfuse. Only the admin's email is set here.
# langfuse_init_user_email = "admin@ai-platform.local"
