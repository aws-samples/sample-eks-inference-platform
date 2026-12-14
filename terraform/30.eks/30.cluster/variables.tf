variable "tfstate_region" {
  description = "region where the terraform state is stored"
  type        = string
  default     = null
}

variable "kms_key_admin_roles" {
  description = "list of role ARNs to add to the KMS policy"
  type        = list(string)
  default     = []

}

variable "tags" {
  description = "Tags to apply to resources"
  type        = map(string)
  default     = {}
}

variable "cluster_config" {
  description = "cluster configurations such as version, public/private API endpoint, and more"
  type        = any
  default     = {}
}

variable "shared_config" {
  description = "Shared configuration across all modules/folders"
  type        = map(any)
  default     = {}
}

variable "cluster_endpoint_public_access_cidrs" {
  description = "CIDR allowlist for the EKS PUBLIC API endpoint. Required (and must be scoped: ranges of /16 or narrower, never 0.0.0.0/0) whenever the public endpoint is enabled (cluster_config.private_eks_cluster = false, the laptop-provisioning default). Set to your operator/office/VPN egress ranges, e.g. [\"203.0.113.10/32\"]. Ignored for private-only clusters."
  type        = list(string)
  default     = []

  validation {
    # A literal 0.0.0.0/0 is not the only way to expose the API: 0.0.0.0/1 +
    # 128.0.0.0/1 covers the same internet. Require valid CIDRs no broader
    # than /16 (operator IPs are normally /32, an office/VPN range a /24).
    condition = alltrue([
      for c in var.cluster_endpoint_public_access_cidrs :
      can(cidrnetmask(c)) && try(tonumber(element(split("/", c), 1)) >= 16, false)
    ])
    error_message = "Use valid CIDR ranges no broader than /16 for the EKS public API endpoint (for example 203.0.113.10/32), or use a private endpoint (cluster_config.private_eks_cluster = true)."
  }
}

variable "docker_hub_username" {
  description = "Docker Hub username for ECR pull-through cache. Set via TF_VAR_docker_hub_username env var."
  type        = string
  default     = ""
  # Not marked sensitive: a sensitive username propagates into for_each in
  # the Karpenter module's node_iam_role_additional_policies map (where the
  # comparison `var.docker_hub_username != ""` decides whether to attach the
  # ECR pull-through policy), which Terraform rejects on plan/destroy. Only
  # the access token below is genuinely a secret.
}

variable "docker_hub_access_token" {
  description = "Docker Hub access token for ECR pull-through cache. Set via TF_VAR_docker_hub_access_token env var."
  type        = string
  default     = ""
  sensitive   = true
}

variable "gitops_repo_url" {
  description = "Git repository URL for ArgoCD to sync the AI platform from. Required when cluster_config.capabilities.gitops is true. Example: https://github.com/my-org/ai-platform.git"
  type        = string
  default     = ""
}

variable "gitops_revision" {
  description = "Git revision (branch, tag, or commit) for ArgoCD to track."
  type        = string
  default     = "main"
}

variable "gitops_workloads_repo_url" {
  description = "Git repository URL for the WORKLOADS (models/, teams/, scale-models/), which operators commit to. Leave empty (default) to keep workloads in the same repo as the platform (gitops_repo_url) — simplest, single-repo. Set this to a separate repo to keep model and team changes apart from the platform's own code. Write access to it is operator access (a commit there deploys models and sets every team's budget): do not give it to the teams that use the platform. See workloads/models/README.md."
  type        = string
  default     = ""
}

variable "enable_cloudfront_edge" {
  description = "Activate the opt-in CloudFront edge: public HTTPS for the platform UIs via CloudFront VPC origins to the INTERNAL ALB (built in Terraform — the managed ACK controller can't create VPC origins). Requires the ALB to already exist, so enable it as a post-up step (`./platformctl edge cloudfront`). Each distribution is billable. The CloudFront domains auto-wire into the Cognito callback URLs. See docs/cloudfront-edge.md and `./platformctl edge`."
  type        = bool
  default     = false
}

variable "langfuse_nextauth_url" {
  description = "Retained for back-compat; setting it does not change the Langfuse sign-in URL. Its value only feeds the NEXTAUTH_URL key of the langfuse-init secret, which the chart does not consume. The live NEXTAUTH_URL of the langfuse-web Deployment is set by the langfuse-nextauth-url CronJob (platform/config/langfuse-nextauth-url.yaml): the platform's public URL for Langfuse (the CloudFront edge URL, or the localhost tunnel URL when the edge is off), falling back to the ALB hostname. To pin a custom domain, set nextauth.url in platform/services/langfuse/helm-values.yaml, which the CronJob then leaves alone."
  type        = string
  default     = "http://localhost:3000"
}

variable "langfuse_init_user_email" {
  description = "Email for the Langfuse admin user created on first boot (headless initialization). Used to sign in to the Langfuse UI; the password is generated by Terraform and surfaced as the langfuse_admin_password output."
  type        = string
  default     = "admin@ai-platform.local"
}

variable "enable_bedrock" {
  description = "Expose Amazon Bedrock models (e.g. Claude Sonnet 4.6) through LiteLLM. When true, an IRSA role granting bedrock:InvokeModel is created and attached to the `litellm` ServiceAccount. Requires Bedrock model access to be enabled in-account for the target model (a one-time console toggle). No model is enrolled by default: add each one as a BedrockModel custom resource with `./platformctl new-model --source bedrock` (platform/config/bedrockmodel-crd.yaml)."
  type        = bool
  default     = true
}

variable "gpu_capacity_reservation_ids" {
  description = "EC2 Capacity Reservation IDs (ODCRs or Capacity Blocks, e.g. cr-0123456789abcdef0) that GPU inference nodes may consume. Required for frontier accelerators with no practical on-demand pool (p6-b300 for Kimi-K3-class models) — create a Capacity Block for ML in the EC2 console, then list its reservation ID here. Karpenter (ReservedCapacity is on by default since v1.6) prioritizes this reserved capacity before falling back to on-demand/spot. Empty (default) = no reservations; the gpu-inference NodePool behaves exactly as before."
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for id in var.gpu_capacity_reservation_ids : can(regex("^cr-[0-9a-f]+$", id))])
    error_message = "Each entry must be an EC2 capacity reservation ID (cr-xxxxxxxxxxxxxxxxx)."
  }
}

variable "gpu_node_volume_size_gib" {
  description = "Size (GiB) of the GPU nodes' Bottlerocket data volume (images + HuggingFace weight cache). 0 (default) = 200 GiB. Raise for very large models — e.g. Kimi-K3's ~1.5 TiB MXFP4 weights need >= 2000. Must be at least 200; Bottlerocket grows the filesystem on boot."
  type        = number
  default     = 0

  validation {
    condition     = var.gpu_node_volume_size_gib == 0 || var.gpu_node_volume_size_gib >= 200
    error_message = "gpu_node_volume_size_gib must be 0 (the default, 200 GiB) or at least 200."
  }
}

variable "enable_sso" {
  description = "Ship a Cognito-backed SSO identity plane for the platform UIs (Open WebUI, LiteLLM UI, Langfuse) and per-user cost attribution. When true (and gitops is enabled), Terraform creates a Cognito user pool, hosted-UI domain, groups (ai-platform-admins/ai-platform-developers/ai-platform-users), three seed users (passwords surfaced as outputs), and app clients. SSO works out of the box via `platformctl tunnel` (localhost callbacks); set sso_public_urls once a public HTTPS front (CloudFront) is deployed. Optionally federate an enterprise IdP into the pool. Identity Center remains required only for ArgoCD SSO."
  type        = bool
  default     = true
}

variable "sso_public_urls" {
  description = "Optional public base URLs (e.g. CloudFront) per UI, appended to the Cognito app-client callback/logout URLs. Keys: open-webui, litellm, langfuse, oauth2-proxy. Localhost tunnel callbacks always work out of the box; set these once a public HTTPS front is deployed. Example: { open-webui = \"https://d123.cloudfront.net\" }"
  type        = map(string)
  default     = {}
}

variable "region" {
  description = "AWS region for this environment. The AWS provider resolves it from AWS_REGION (which platformctl pins from this value); declared here so it is a first-class, documented input rather than an undeclared tfvars key."
  type        = string
  default     = null
}

variable "ack_service_controllers" {
  description = "ACK controllers to self-install via Helm when eks_capabilities = false AND cluster_config.capabilities.ack = true (mirrors what the managed ACK capability would provide, gated on the same flag). Map of AWS service name (e.g. \"s3\", \"rds\", \"ec2\", \"iam\") to the IAM policy ARNs that controller needs (see each service's ACK 'recommended-policy-arn'). Each entry installs oci://public.ecr.aws/aws-controllers-k8s/<svc>-chart into the ack-system namespace with an IRSA role bound to its ack-<svc>-controller ServiceAccount. Empty map installs nothing (ack has no self-managed effect). Ignored when eks_capabilities = true."
  type        = map(list(string))
  default     = {}
}
variable "adopt_model_cache_bucket" {
  description = "Set by platformctl up (TF_VAR_adopt_model_cache_bucket) when the environment's S3 model cache bucket exists but is not in the state: it was kept by platformctl down, and is imported again instead of being created."
  type        = bool
  default     = false
}
