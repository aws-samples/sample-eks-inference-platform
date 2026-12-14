################################################################################
# EKS Managed Capabilities - IAM Roles
################################################################################
locals {
  enabled_capabilities = {
    for k, v in {
      argocd = { type = "ARGOCD", enabled = local.capabilities.gitops && local.use_managed_capabilities }
      kro    = { type = "KRO", enabled = local.capabilities.kro && local.use_managed_capabilities }
      ack    = { type = "ACK", enabled = local.capabilities.ack && local.use_managed_capabilities }
    } : k => v if v.enabled
  }
}

data "aws_iam_policy_document" "capability_trust" {
  count = length(local.enabled_capabilities) > 0 ? 1 : 0

  statement {
    effect = "Allow"
    principals {
      type        = "Service"
      identifiers = ["capabilities.eks.amazonaws.com"]
    }
    actions = ["sts:AssumeRole", "sts:TagSession"]
  }
}

resource "aws_iam_role" "capability" {
  for_each = local.enabled_capabilities

  name               = "${local.cluster_name}-capability-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.capability_trust[0].json
  tags               = local.tags
}

# IAM role trust policies propagate asynchronously. EKS `CreateCapability`
# validates the provided role's trust policy at create time, so on a fresh role
# it can race ahead of propagation and fail the first `up` with:
#   InvalidParameterException: The trust policy for the provided role is invalid.
#   The policy must include sts:AssumeRole and sts:TagSession ... capabilities.eks.amazonaws.com
# The role IS correct — it just isn't visible to the capabilities service yet.
# Wait for the roles to settle before creating the capabilities so `up` succeeds
# on the first run (previously the fix was to just re-run `up`). 30s is a safe
# margin for IAM propagation; raise it if you still see the error on a fresh apply.
resource "time_sleep" "capability_role_propagation" {
  count           = length(local.enabled_capabilities) > 0 ? 1 : 0
  create_duration = "30s"
  triggers = {
    role_arns = join(",", [for r in aws_iam_role.capability : r.arn])
  }
  depends_on = [aws_iam_role.capability]
}

################################################################################
# EKS Managed Capabilities - ArgoCD (requires Identity Center config)
################################################################################
resource "aws_eks_capability" "argocd" {
  count = local.capabilities.gitops && local.use_managed_capabilities ? 1 : 0

  cluster_name              = module.eks.cluster_name
  capability_name           = "argocd"
  type                      = "ARGOCD"
  role_arn                  = aws_iam_role.capability["argocd"].arn
  delete_propagation_policy = "RETAIN"
  tags                      = local.tags

  configuration {
    argo_cd {
      namespace = "argocd"
      aws_idc {
        idc_instance_arn = var.cluster_config.capabilities_config.argocd_idc_instance_arn
        idc_region       = try(var.cluster_config.capabilities_config.argocd_idc_region, null)
      }
      dynamic "rbac_role_mapping" {
        for_each = try(var.cluster_config.capabilities_config.argocd_rbac_mappings, [])
        content {
          role = rbac_role_mapping.value.role
          dynamic "identity" {
            for_each = rbac_role_mapping.value.identities
            content {
              id   = identity.value.id
              type = identity.value.type
            }
          }
        }
      }
    }
  }

  depends_on = [module.eks, time_sleep.capability_role_propagation]
}

################################################################################
# EKS Managed Capabilities - KRO and ACK (no extra config needed)
################################################################################
resource "aws_eks_capability" "simple" {
  for_each = {
    for k, v in local.enabled_capabilities : k => v
    if k != "argocd"
  }

  cluster_name              = module.eks.cluster_name
  capability_name           = each.key
  type                      = each.value.type
  role_arn                  = aws_iam_role.capability[each.key].arn
  delete_propagation_policy = "RETAIN"
  tags                      = local.tags

  depends_on = [module.eks, time_sleep.capability_role_propagation]
}

# KRO needs cluster-admin level access to create/manage arbitrary resources
# defined in ResourceGraphDefinitions (Deployments, Services, etc.)
resource "aws_eks_access_policy_association" "kro_edit" {
  count = local.capabilities.kro && local.use_managed_capabilities ? 1 : 0

  cluster_name  = module.eks.cluster_name
  principal_arn = aws_iam_role.capability["kro"].arn
  policy_arn    = "arn:${local.partition}:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy"

  access_scope {
    type = "cluster"
  }

  depends_on = [aws_eks_capability.simple]
}

################################################################################
# ECR Pull-Through Cache (optional) — mirror Docker Hub images to private ECR
# Only created when the Docker Hub credentials are passed as environment
# variables (TF_VAR_docker_hub_username / TF_VAR_docker_hub_access_token —
# never in a tfvars file). Without them the serving image is pulled directly
# from Docker Hub (vllmImage in the platform-config ConfigMap below).
# The secret name and the `docker-hub` prefix are fixed per account and region,
# so only ONE environment per account and region can set the credentials: a
# second one fails on "already exists", and destroying the environment that
# owns these resources removes the rule the others pull through.
################################################################################
resource "aws_secretsmanager_secret" "docker_hub" {
  # CKV_AWS_149: this is an ECR pull-through cache credential secret (name must
  # start with "ecr-pullthroughcache/"). Amazon ECR does NOT support a
  # customer-managed KMS key for these secrets — it requires the default
  # aws/secretsmanager key, so a CMK would break the pull-through cache.
  # https://docs.aws.amazon.com/AmazonECR/latest/userguide/pull-through-cache-creating-secret.html
  #checkov:skip=CKV_AWS_149:ECR pull-through cache secrets must use the default aws/secretsmanager key; ECR does not support a CMK for them.
  #checkov:skip=CKV2_AWS_57:This holds a static Docker Hub access token supplied by the operator; there is no AWS-native automatic rotation for Docker Hub credentials.
  count                   = var.docker_hub_username != "" ? 1 : 0
  name                    = "ecr-pullthroughcache/docker-hub"
  recovery_window_in_days = 0
  tags                    = local.tags
}

resource "aws_secretsmanager_secret_version" "docker_hub" {
  count     = var.docker_hub_username != "" ? 1 : 0
  secret_id = aws_secretsmanager_secret.docker_hub[0].id
  secret_string = jsonencode({
    username    = var.docker_hub_username
    accessToken = var.docker_hub_access_token
  })
}

resource "aws_ecr_pull_through_cache_rule" "docker_hub" {
  count                 = var.docker_hub_username != "" ? 1 : 0
  ecr_repository_prefix = "docker-hub"
  upstream_registry_url = "registry-1.docker.io"
  credential_arn        = aws_secretsmanager_secret.docker_hub[0].arn
}

# Auto-create the cached repos on first pull. Without a creation template the
# FIRST pull through the cache also requires ecr:CreateRepository on the puller;
# the template lets ECR create docker-hub/* repos itself, so node/builder roles
# only need ecr:BatchImportUpstreamImage (granted below), not CreateRepository.
resource "aws_ecr_repository_creation_template" "docker_hub" {
  count                = var.docker_hub_username != "" ? 1 : 0
  prefix               = "docker-hub"
  applied_for          = ["PULL_THROUGH_CACHE"]
  description          = "Auto-create pull-through cache repos for docker-hub/*"
  image_tag_mutability = "MUTABLE"

  depends_on = [aws_ecr_pull_through_cache_rule.docker_hub]
}

# Pull-through-cache import permission for principals that PULL docker-hub/*
# images: a fresh-account first pull needs ecr:BatchImportUpstreamImage (and,
# absent the creation template above, ecr:CreateRepository). The standard
# read-only node policies (AmazonEC2ContainerRegistryReadOnly/PullOnly) lack it,
# so without this the very first vLLM image pull — at apply time on the SOCI
# builder, and at runtime on GPU nodes — 403s and breaks model serving.
resource "aws_iam_policy" "ecr_pull_through" {
  count       = var.docker_hub_username != "" ? 1 : 0
  name        = "${local.cluster_name}-ecr-pull-through-import"
  description = "Allow importing upstream images into the docker-hub/* pull-through cache"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid    = "PullThroughImport"
      Effect = "Allow"
      # ecr:CreateRepository is intentionally NOT granted: the
      # aws_ecr_repository_creation_template above lets ECR create the
      # docker-hub/* cache repos itself on first pull, so pullers only need
      # BatchImportUpstreamImage. This policy is attached to every Karpenter GPU
      # node, so dropping CreateRepository stops nodes from creating arbitrary
      # docker-hub/* repositories.
      Action = [
        "ecr:BatchImportUpstreamImage",
      ]
      Resource = "arn:${local.partition}:ecr:${local.region}:${data.aws_caller_identity.current.account_id}:repository/docker-hub/*"
    }]
  })
}

################################################################################
# Platform Config — KRO externalRef reads this ConfigMap.
# vllmImage always set: ECR mirror when the pull-through cache is enabled, Docker
# Hub otherwise. Version is defined once in locals.tf (vllm_image_tag).
# modelCacheBucket is consumed by the serving pods' hf-cache-download
# initContainer, which reads cached HF weights from s3://{bucket}/hf/... (read
# only — nothing writes to the bucket automatically).
################################################################################
resource "kubernetes_config_map" "platform_config" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "platform-config"
    namespace = "inference"
  }

  data = {
    cluster = module.eks.cluster_name
    region  = local.region
    # vLLM serving image via the docker-hub pull-through cache (falls back to the
    # plain Docker Hub ref when no ECR cache is configured). The serving-tier RGDs
    # (VLLMEndpoint/LLMDEndpoint/LLMDDisaggEndpoint) read this via externalRef,
    # falling back to their schema default.
    vllmImage        = var.docker_hub_username != "" ? "${local.ecr_registry}/docker-hub/${local.vllm_image}" : local.vllm_image
    modelCacheBucket = local.capabilities.gitops ? aws_s3_bucket.model_cache[0].bucket : ""
  }

  depends_on = [kubernetes_namespace.inference]
}

################################################################################
# Model weights cache — S3 bucket + IRSA role for vLLM worker pods.
#
# The hf-cache-download initContainer in the serving-tier RGDs s5cmd-syncs HF
# weights from this bucket on pod startup (cache hit); on a cache miss vLLM
# downloads from HuggingFace. The initContainer only reads. No container in
# this repository writes to the bucket, so it is NOT filled automatically: a
# model's weights are served from the cache only if someone put them under its
# prefix.
#
# Bucket layout: s3://{bucket}/hf/{org}/{model}/...   (mirrors HF cache tree)
################################################################################

resource "aws_s3_bucket" "model_cache" {
  count  = local.capabilities.gitops ? 1 : 0
  bucket = local.model_cache_bucket
  # Deleted with the cluster only when the operator says so: `platformctl down`
  # asks, and by default keeps it (it takes the bucket out of the state first).
  # A large model's copy takes an hour to rebuild (Ergo, 626 GB).
  force_destroy = true

  tags = merge(local.tags, { Purpose = "hf-model-weights-cache" })

  # The name is fixed when the bucket is created. A bucket cannot be renamed, so
  # a change to the naming rule (the account id was added after the first
  # environments were built) would otherwise replace the bucket of every
  # existing environment, and delete everything stored in it.
  # Everything else reads the name from this resource, never from the local.
  lifecycle {
    ignore_changes = [bucket]
  }
}

# A bucket kept by `platformctl down` (out of the state, still in the account)
# is adopted again by the next `platformctl up` of the same environment, which
# sets adopt_model_cache_bucket when the bucket exists and the state lacks it.
import {
  for_each = var.adopt_model_cache_bucket && local.capabilities.gitops ? toset([local.model_cache_bucket]) : toset([])
  to       = aws_s3_bucket.model_cache[0]
  id       = each.key
}

import {
  for_each = var.adopt_model_cache_bucket && local.capabilities.gitops ? toset([local.model_cache_bucket]) : toset([])
  to       = aws_s3_bucket_public_access_block.model_cache[0]
  id       = each.key
}

import {
  for_each = var.adopt_model_cache_bucket && local.capabilities.gitops ? toset([local.model_cache_bucket]) : toset([])
  to       = aws_s3_bucket_server_side_encryption_configuration.model_cache[0]
  id       = each.key
}

import {
  for_each = var.adopt_model_cache_bucket && local.capabilities.gitops ? toset([local.model_cache_bucket]) : toset([])
  to       = aws_s3_bucket_lifecycle_configuration.model_cache[0]
  id       = each.key
}

resource "aws_s3_bucket_public_access_block" "model_cache" {
  count                   = local.capabilities.gitops ? 1 : 0
  bucket                  = aws_s3_bucket.model_cache[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# TLS only: every request made without TLS is refused, to the bucket and to its
# objects. Access itself stays with the IAM roles (inference_worker,
# model_cache_writer); this policy allows nothing, so it is not public. Every
# client of the cache uses HTTPS already (s5cmd, the Run:ai streamer, the AWS
# CLI, Terraform), through the S3 gateway endpoint or not.
# `platformctl down` keeps it on a kept bucket (MODEL_CACHE_TF_ADDRS); it is
# not imported on adoption: a bucket kept by an older release has no policy,
# and creating it again writes the same policy over the kept one.
resource "aws_s3_bucket_policy" "model_cache" {
  count  = local.capabilities.gitops ? 1 : 0
  bucket = aws_s3_bucket.model_cache[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyWithoutTLS"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource = [
        aws_s3_bucket.model_cache[0].arn,
        "${aws_s3_bucket.model_cache[0].arn}/*",
      ]
      Condition = {
        Bool = { "aws:SecureTransport" = "false" }
      }
    }]
  })

  # S3 rejects a policy while the public access block is being written.
  depends_on = [aws_s3_bucket_public_access_block.model_cache]
}

resource "aws_s3_bucket_server_side_encryption_configuration" "model_cache" {
  count  = local.capabilities.gitops ? 1 : 0
  bucket = aws_s3_bucket.model_cache[0].id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "model_cache" {
  count  = local.capabilities.gitops ? 1 : 0
  bucket = aws_s3_bucket.model_cache[0].id

  rule {
    id     = "transition-stale-to-ia"
    status = "Enabled"

    filter { prefix = "hf/" }

    transition {
      days          = 60
      storage_class = "STANDARD_IA"
    }
  }
}

# IAM role scoped to the inference-worker ServiceAccount via OIDC.
# Only pods that run as this SA get access to the cache bucket.
resource "aws_iam_role" "inference_worker" {
  count = local.capabilities.gitops ? 1 : 0
  name  = "${local.cluster_name}-inference-worker"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = module.eks.oidc_provider_arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${module.eks.oidc_provider}:sub" = "system:serviceaccount:${local.inference_worker_sa_namespace}:${local.inference_worker_sa_name}"
          "${module.eks.oidc_provider}:aud" = "sts.amazonaws.com"
        }
      }
    }]
  })

  tags = local.tags
}

resource "aws_iam_role_policy" "inference_worker_s3_cache" {
  count = local.capabilities.gitops ? 1 : 0
  name  = "model-cache-access"
  role  = aws_iam_role.inference_worker[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # HF weight cache, READ only. Every model pod runs as this role and
        # every model start trusts what the cache holds for its model id, so a
        # pod that could write here could replace the weights another model
        # loads. Nothing in this repository writes the cache from a pod; fill
        # it with your own credentials (aws s3 sync ... s3://<bucket>/hf/<id>/).
        Sid      = "HfCacheReadOnly"
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${aws_s3_bucket.model_cache[0].arn}/hf/*"
      },
      {
        # The streaming layout (weights/<org>/<model>/ + weights/.complete/),
        # READ only: vLLM's Run:ai Model Streamer reads a model from there into
        # GPU memory (streamFromCache). platformctl cache-model fills it with a
        # role of its own.
        Sid      = "WeightsReadOnly"
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${aws_s3_bucket.model_cache[0].arn}/weights/*"
      },
      {
        # READ-only on the fine-tuned/ prefix. Nothing in this repository reads
        # or writes that prefix (the serving initContainers read hf/ only); the
        # statement is kept as it is so the role policy does not change.
        Sid      = "ModelCacheReadOnly"
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${aws_s3_bucket.model_cache[0].arn}/fine-tuned/*"
      },
      {
        # ListBucket for the prefixes it reads — s5cmd sync of "prefix/*" and the
        # streamer's listing of a model directory need List.
        Sid      = "ListModelCache"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.model_cache[0].arn
        Condition = {
          StringLike = { "s3:prefix" = ["hf/*", "weights/*", "fine-tuned/*", ""] }
        }
      },
    ]
  })
}

# The ServiceAccount the vLLM serving worker pods reference. Annotation ties it
# to the IAM role via IRSA. Kept Terraform-managed so the ARN is injected at
# apply time without hardcoding account IDs in git-tracked YAML.
resource "kubernetes_service_account" "inference_worker" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = local.inference_worker_sa_name
    namespace = local.inference_worker_sa_namespace
    annotations = {
      "eks.amazonaws.com/role-arn" = aws_iam_role.inference_worker[0].arn
    }
    labels = {
      "app.kubernetes.io/part-of" = "ai-platform"
    }
  }

  depends_on = [kubernetes_namespace.inference]
}

################################################################################
# ArgoCD — cluster-admin access for deploying applications locally
# Ref: https://docs.aws.amazon.com/eks/latest/userguide/argocd-register-clusters.html
################################################################################
resource "aws_eks_access_policy_association" "argocd_admin" {
  count = local.capabilities.gitops && local.use_managed_capabilities ? 1 : 0

  cluster_name  = module.eks.cluster_name
  principal_arn = aws_iam_role.capability["argocd"].arn
  policy_arn    = "arn:${local.partition}:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy"

  access_scope {
    type = "cluster"
  }

  depends_on = [aws_eks_capability.argocd]
}

################################################################################
# ArgoCD — register the local cluster as a deployment target
# The managed ArgoCD capability does NOT auto-register the local cluster.
# Uses the EKS cluster ARN as server (kubernetes.default.svc is not supported).
################################################################################
resource "kubernetes_secret" "argocd_cluster" {
  # Gated on gitops only (NOT use_managed_capabilities) so the bootstrap's
  # destination.name=local-cluster resolves for a self-managed ArgoCD too.
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "local-cluster"
    namespace = "argocd"
    labels = {
      "argocd.argoproj.io/secret-type" = "cluster"
    }
  }

  # Managed ArgoCD registers the local cluster by its EKS ARN; self-managed
  # ArgoCD targets the implicit in-cluster (https://kubernetes.default.svc) and
  # uses its controller ServiceAccount (no token needed — config just sets TLS).
  # The for-expression adds `config` only for self-managed, keeping the managed
  # secret shape (name+server) byte-identical to before.
  data = merge(
    {
      name   = "local-cluster"
      server = local.use_managed_capabilities ? module.eks.cluster_arn : "https://kubernetes.default.svc"
    },
    {
      for k, v in {
        config = local.use_managed_capabilities ? "" : jsonencode({ tlsClientConfig = { insecure = false } })
      } : k => v if v != ""
    },
  )

  depends_on = [aws_eks_capability.argocd, helm_release.argocd_selfmanaged]
}

################################################################################
# ArgoCD — bootstrap Application.
# Points at argocd/bootstrap/ in the git repo — a Helm chart (app-of-apps) whose
# templates are the platform + workloads ApplicationSets. This is the ONLY ArgoCD
# Application rendered by Terraform; it passes the repo URL(s) down as Helm values
# so every ApplicationSet inherits them. Forking the platform = set
# var.gitops_repo_url in tfvars — ONE place. (Optionally point the
# workloads at a separate repo with var.gitops_workloads_repo_url.)
################################################################################
resource "kubectl_manifest" "argocd_bootstrap" {
  # Gated on gitops only (NOT use_managed_capabilities): this is a plain ArgoCD
  # Application CR that works against a self-installed ArgoCD too. Requires ArgoCD
  # to be installed (managed capability OR Helm) BEFORE apply so the Application
  # CRD + argocd namespace exist.
  count = local.capabilities.gitops ? 1 : 0

  yaml_body = templatefile("${path.module}/argocd/bootstrap.yaml.tpl", {
    repo_url           = var.gitops_repo_url
    revision           = var.gitops_revision
    workloads_repo_url = var.gitops_workloads_repo_url
  })

  lifecycle {
    precondition {
      condition     = var.gitops_repo_url != ""
      error_message = "var.gitops_repo_url must be set when cluster_config.capabilities.gitops is enabled."
    }
  }

  depends_on = [
    aws_eks_capability.argocd,
    helm_release.argocd_selfmanaged,
    kubernetes_secret.argocd_cluster,
  ]
}

################################################################################
# Namespaces — create before secrets so Terraform doesn't fail on fresh clusters
################################################################################
resource "kubernetes_namespace" "ai_platform" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name   = "ai-platform"
    labels = { "app.kubernetes.io/part-of" = "ai-platform" }
  }

  depends_on = [aws_eks_capability.argocd]
}

resource "kubernetes_namespace" "inference" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name = "inference"
    labels = {
      "app.kubernetes.io/part-of" = "ai-platform"
      "purpose"                   = "inference-endpoints"
    }
  }

  depends_on = [aws_eks_capability.argocd]
}

################################################################################
# LiteLLM — pre-create master key secret
################################################################################
resource "random_password" "litellm_master_key" {
  count   = local.capabilities.gitops ? 1 : 0
  length  = 32
  special = false
}

resource "kubernetes_secret" "litellm_secrets" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "litellm-secrets"
    namespace = "ai-platform"
  }

  data = {
    master-key = random_password.litellm_master_key[0].result
  }

  depends_on = [kubernetes_namespace.ai_platform]
}

################################################################################
# LiteLLM Redis — password for the shared rate-limit counters
# (platform/services/litellm/litellm-scaling.yaml). Read by redis-server
# (--requirepass) and by LiteLLM (REDIS_PASSWORD).
################################################################################
resource "random_password" "litellm_redis" {
  count   = local.capabilities.gitops ? 1 : 0
  length  = 32
  special = false
}

resource "kubernetes_secret" "litellm_redis_auth" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "litellm-redis-auth"
    namespace = "ai-platform"
  }

  data = {
    password = random_password.litellm_redis[0].result
  }

  depends_on = [kubernetes_namespace.ai_platform]
}

################################################################################
# Platform DB — shared PostgreSQL credentials (used by LiteLLM and Langfuse)
################################################################################
resource "random_password" "platform_db_password" {
  count   = local.capabilities.gitops ? 1 : 0
  length  = 24
  special = false
}

resource "kubernetes_secret" "platform_db_credentials" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "platform-db-credentials"
    namespace = "ai-platform"
  }

  data = {
    username     = "platform"
    password     = random_password.platform_db_password[0].result
    litellm-url  = "postgres://platform:${random_password.platform_db_password[0].result}@platform-db:5432/litellm"
    langfuse-url = "postgres://platform:${random_password.platform_db_password[0].result}@platform-db:5432/langfuse"
  }

  depends_on = [kubernetes_namespace.ai_platform]
}

# LiteLLM API key in inference namespace — used by the litellm-sync controller
# (platform/services/litellm-sync), which registers and deregisters models
resource "kubernetes_secret" "litellm_api_key" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "litellm-api-key"
    namespace = "inference"
  }

  data = {
    master-key = random_password.litellm_master_key[0].result
  }

  depends_on = [kubernetes_namespace.inference]
}

################################################################################
# Langfuse — pre-create secrets so the Helm chart can reference them
################################################################################
resource "random_password" "langfuse" {
  for_each = local.capabilities.gitops ? toset([
    "password", "clickhouse-password", "redis-password", "s3-secret-key"
  ]) : toset([])

  length  = 32
  special = false
}

# Langfuse requires hex-encoded keys for encryption
resource "random_id" "langfuse_encryption_key" {
  count       = local.capabilities.gitops ? 1 : 0
  byte_length = 32
}

resource "random_id" "langfuse_nextauth_secret" {
  count       = local.capabilities.gitops ? 1 : 0
  byte_length = 32
}

resource "random_id" "langfuse_salt" {
  count       = local.capabilities.gitops ? 1 : 0
  byte_length = 16
}

resource "kubernetes_secret" "langfuse_secrets" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "langfuse-secrets"
    namespace = "ai-platform"
  }

  data = merge(
    { for k, v in random_password.langfuse : k => v.result },
    {
      "encryption-key"  = random_id.langfuse_encryption_key[0].hex
      "nextauth-secret" = random_id.langfuse_nextauth_secret[0].hex
      "salt"            = random_id.langfuse_salt[0].hex
    }
  )

  depends_on = [kubernetes_namespace.ai_platform]
}

# Langfuse chart 2.x stores. Argo CD renders the chart with `helm template`, where
# the chart's own lookup-or-generate secrets would get a new random password on
# every sync, so their credentials are created here, in the shapes the sub-charts
# read (platform/services/langfuse/helm-values.yaml).

# Valkey: one key per ACL user; the chart's user is `default`.
resource "kubernetes_secret" "langfuse_valkey_auth" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "langfuse-valkey-auth"
    namespace = "ai-platform"
  }

  data = {
    default = random_password.langfuse["redis-password"].result
  }

  depends_on = [kubernetes_namespace.ai_platform]
}

# SeaweedFS S3 gateway: the access key pair Langfuse uses, and the SeaweedFS IAM
# config that grants it (same layout the chart would generate).
resource "kubernetes_secret" "langfuse_s3_auth" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "langfuse-s3-auth"
    namespace = "ai-platform"
  }

  data = {
    accessKey = "langfuse"
    secretKey = random_password.langfuse["s3-secret-key"].result
    seaweedfs_s3_config = jsonencode({
      identities = [{
        name        = "langfuse"
        credentials = [{ accessKey = "langfuse", secretKey = random_password.langfuse["s3-secret-key"].result }]
        actions     = ["Admin", "Read", "Write", "List", "Tagging"]
      }]
    })
  }

  depends_on = [kubernetes_namespace.ai_platform]
}
