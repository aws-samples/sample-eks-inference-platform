################################################################################
# The writer of the model cache's streaming layout.
#
# `platformctl cache-model` runs a Job in `inference` under this service
# account. It copies a Hugging Face repo into s3://<model cache>/weights/<model>/
# and writes the completion marker under weights/.complete/. Its role may write
# that layout only; the model pods keep their read-only role
# (inference_worker), so a model's pod can never change what another model
# loads.
#
# Team members cannot start pods in `inference`, so they cannot use this
# service account.
################################################################################

resource "aws_iam_role" "model_cache_writer" {
  count = local.capabilities.gitops ? 1 : 0
  name  = "${local.cluster_name}-model-cache-writer"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = module.eks.oidc_provider_arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${module.eks.oidc_provider}:sub" = "system:serviceaccount:inference:model-cache-writer"
          "${module.eks.oidc_provider}:aud" = "sts.amazonaws.com"
        }
      }
    }]
  })

  tags = local.tags
}

resource "aws_iam_role_policy" "model_cache_writer" {
  count = local.capabilities.gitops ? 1 : 0
  name  = "model-cache-weights-write"
  role  = aws_iam_role.model_cache_writer[0].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        # Copy, verify (a failed check removes the object) and mark complete.
        Sid    = "WeightsWrite"
        Effect = "Allow"
        Action = ["s3:PutObject", "s3:GetObject", "s3:DeleteObject",
        "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]
        Resource = "${aws_s3_bucket.model_cache[0].arn}/weights/*"
      },
      {
        # A missing object answers 404 (not 403) only with ListBucket.
        Sid      = "WeightsList"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = "${aws_s3_bucket.model_cache[0].arn}"
        Condition = {
          StringLike = { "s3:prefix" = ["weights/*"] }
        }
      },
    ]
  })
}

resource "kubernetes_service_account" "model_cache_writer" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "model-cache-writer"
    namespace = "inference"
    annotations = {
      "eks.amazonaws.com/role-arn" = aws_iam_role.model_cache_writer[0].arn
    }
    labels = {
      "app.kubernetes.io/part-of" = "ai-platform"
    }
  }

  depends_on = [kubernetes_namespace.inference]
}
