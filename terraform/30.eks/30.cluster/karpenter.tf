# NOTE (ESC): ECR Public is a commercial us-east-1-only service, so
# aws_ecrpublic_authorization_token authenticated with aws-eusc credentials fails
# with InvalidClientTokenId. The Karpenter chart and controller image are pulled
# anonymously from public.ecr.aws over NAT egress instead (public.ecr.aws issues an
# anonymous bearer token; Helm and containerd perform that token flow automatically).
# To avoid internet egress entirely, mirror both into a private ECR repo in
# eusc-de-east-1 and repoint repository / controller.image below.

# Add the Karpenter discovery tag only to the cluster primary security group
# by default if using the eks module tags, it will tag all resources with this tag, which is not needed.
resource "aws_ec2_tag" "cluster_primary_security_group" {
  count       = local.capabilities.autoscaling ? 1 : 0
  resource_id = module.eks.cluster_primary_security_group_id
  key         = "karpenter.sh/discovery"
  value       = local.cluster_name
}

################################################################################
# Karpenter node IAM role (ESC override)
#
# The terraform-aws-modules/karpenter module builds the node role's trust
# principal as ec2.${data.aws_partition.current.dns_suffix}. In aws-eusc the
# partition dns_suffix is "amazonaws.eu", yielding "ec2.amazonaws.eu", which the
# ESC IAM service rejects ("Invalid principal in policy"). ESC uses the standard
# "ec2.amazonaws.com" principal (as module.eks's own managed node group role
# does). The module exposes no override for this principal, so we create the
# node role here with the correct principal and hand it to the module via
# create_node_iam_role = false + node_iam_role_arn.
################################################################################
data "aws_iam_policy_document" "karpenter_node_assume" {
  count = local.capabilities.autoscaling ? 1 : 0

  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "karpenter_node" {
  count              = local.capabilities.autoscaling ? 1 : 0
  name               = "KarpenterNode-${module.eks.cluster_name}"
  assume_role_policy = data.aws_iam_policy_document.karpenter_node_assume[0].json
  tags               = local.tags
}

# POLICY PARITY (commercial + ESC) — because the node role is created here rather
# than by the karpenter module (create_node_iam_role = false, for the ESC trust
# principal), this attachment set MUST remain a SUPERSET of what the module
# attaches to its own node role, or Karpenter-launched nodes on the commercial
# (majority) path could fail to join or lose SSM/ECR access. As of
# terraform-aws-modules/eks//modules/karpenter v21.1.5 the module's node-role base
# set is: AmazonEKSWorkerNodePolicy, AmazonEKS_CNI_Policy (ipv4),
# AmazonEC2ContainerRegistryReadOnly. Below we attach exactly those three PLUS
# AmazonSSMManagedInstanceCore (node SSM access) and, when the ECR pull-through
# cache is enabled, the import policy — so this is a strict superset.
# No instance profile is needed here: the module's create_instance_profile
# defaults false (we don't enable it), so Karpenter 1.x creates the instance
# profile at runtime from the EC2NodeClass spec.role (= this role's name, wired
# below and at the karpenter_manifests `role` var); the module's controller policy
# scopes iam:PassRole and the EKS access entry to node_iam_role_arn (this role).
# RE-VERIFY the base set above whenever the karpenter module version is bumped, so
# a module change can't silently drop a node policy this hand-rolled role omits.
resource "aws_iam_role_policy_attachment" "karpenter_node" {
  for_each = local.capabilities.autoscaling ? merge(
    {
      worker = "arn:${local.partition}:iam::aws:policy/AmazonEKSWorkerNodePolicy"
      cni    = "arn:${local.partition}:iam::aws:policy/AmazonEKS_CNI_Policy"
      ecr    = "arn:${local.partition}:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
      ssm    = "arn:${local.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
    },
    var.docker_hub_username != "" ? { ecrpull = aws_iam_policy.ecr_pull_through[0].arn } : {}
  ) : {}

  role       = aws_iam_role.karpenter_node[0].name
  policy_arn = each.value
}

################################################################################
# Karpenter
################################################################################
module "karpenter" {
  source  = "terraform-aws-modules/eks/aws//modules/karpenter"
  version = "21.30.2"

  create = local.capabilities.autoscaling

  cluster_name = module.eks.cluster_name

  create_pod_identity_association = true

  # Inline controller policy. From module v21.29 the controller policy renders
  # to ~6.2K characters, over the 6,144 limit for a managed IAM policy
  # (CreatePolicy: "LimitExceeded: Cannot exceed quota for PolicySize: 6144",
  # found in testing). An inline role policy allows 10,240; this is the
  # module's documented remedy. On a LIVE cluster the apply swaps the managed
  # policy for an inline one in the same run.
  enable_inline_policy = true

  # The four extra read-only actions earlier module versions lacked
  # (ec2:DescribeInstanceStatus, ec2:DescribePlacementGroups,
  # ec2:DescribeCapacityReservations, iam:ListInstanceProfiles) are granted by
  # the module itself since v21.29, so no iam_policy_statements are needed.

  # Used to attach additional IAM policies to the Karpenter node IAM role.
  # ESC: the node role is created outside this module (see aws_iam_role.karpenter_node)
  # so its trust principal is ec2.amazonaws.com rather than the module's
  # ec2.${dns_suffix} = ec2.amazonaws.eu (rejected by ESC IAM). All node policies
  # — including AmazonSSMManagedInstanceCore and the optional ECR pull-through
  # import policy — are attached there via aws_iam_role_policy_attachment.karpenter_node.
  create_node_iam_role = false
  node_iam_role_arn    = one(aws_iam_role.karpenter_node[*].arn)

  iam_role_name            = "KarpenterController-${module.eks.cluster_name}"
  iam_role_use_name_prefix = false

  node_iam_role_name            = "KarpenterNode-${module.eks.cluster_name}"
  node_iam_role_use_name_prefix = false

  tags = local.tags

  depends_on = [
    module.eks
  ]
}

################################################################################
# Karpenter Helm chart deployment
################################################################################
locals {
  # One pin for the controller and its CRDs.
  karpenter_chart_version = "1.15.4"
}

# Karpenter's CRDs, rendered from the same chart version and applied BEFORE the
# chart. Helm installs a chart's crds/ only on the first install and never
# updates them, so without this an upgraded cluster keeps the CRDs it was born
# with (a v1.14-style CRD change would break the controller). Server-side apply
# takes over the Helm-installed CRDs in place; apply_only means Terraform never
# deletes a CRD (that would delete every NodePool/NodeClaim); they go with the
# cluster on `down`.
data "helm_template" "karpenter_crds" {
  count = local.capabilities.autoscaling ? 1 : 0

  name         = "karpenter"
  namespace    = "kube-system"
  repository   = "oci://public.ecr.aws/karpenter"
  chart        = "karpenter"
  version      = local.karpenter_chart_version
  include_crds = true
  set          = [{ name = "settings.clusterName", value = module.eks.cluster_name }]
}

resource "kubectl_manifest" "karpenter_crds" {
  for_each = local.capabilities.autoscaling ? local.karpenter_crd_docs : {}

  yaml_body         = each.value
  server_side_apply = true
  force_conflicts   = true
  apply_only        = true

  depends_on = [module.eks]
}

locals {
  karpenter_crd_docs = local.capabilities.autoscaling ? {
    for d in flatten([for f in data.helm_template.karpenter_crds[0].crds : split("\n---", f)]) :
    yamldecode(d).metadata.name => d
    if length(regexall("(?m)^kind:\\s*CustomResourceDefinition", d)) > 0
  } : {}
}

resource "helm_release" "karpenter" {
  count = local.capabilities.autoscaling ? 1 : 0

  namespace  = "kube-system"
  name       = "karpenter"
  repository = "oci://public.ecr.aws/karpenter"
  chart      = "karpenter"
  # CRDs: applied from the same chart version by kubectl_manifest.karpenter_crds
  # above, before this release (Helm itself never upgrades a chart's crds/).
  # NOTE (DRA): Dynamic Resource Allocation is enabled by default in v1.14.
  # `IGNORE_DRA_REQUESTS` is the escape hatch to opt back out. It is harmless
  # for this cluster (no DRA-based scheduling in use), so left at the default.
  version = local.karpenter_chart_version
  wait    = false

  values = [
    yamlencode({
      tolerations = local.critical_addons_tolerations.tolerations,
      dnsPolicy : "Default",
      settings = {
        clusterName : module.eks.cluster_name
        clusterEndpoint : module.eks.cluster_endpoint
        interruptionQueue : module.karpenter.queue_name
        featureGates = {
          nodeOverlay = true
        }
      },
      controller = {
        resources = {
          requests = {
            cpu    = "1"
            memory = "1Gi"
          },
          limits = {
            cpu    = "1"
            memory = "1Gi"
          }
        }
      }
    })
  ]

  depends_on = [
    module.karpenter,
    kubectl_manifest.karpenter_crds,
  ]
}
################################################################################
# Karpenter default NodePool & NodeClass
# Create NodePools for both self-managed Karpenter and EKS Auto Mode (managed Karpenter)
################################################################################

locals {
  # --- GPU capacity reservations (ODCRs / Capacity Blocks) -------------------
  # Rendered as a complete YAML block for the gpu-inference EC2NodeClass when
  # reservations are configured, or an empty string (→ blank line) when not.
  # The placeholder sits at the NodeClass
  # spec indent (2 spaces); continuation lines carry their own indent.
  gpu_capacity_reservation_selector = length(var.gpu_capacity_reservation_ids) == 0 ? "" : join("\n", concat(
    ["capacityReservationSelectorTerms:"],
    [for id in var.gpu_capacity_reservation_ids : "    - id: ${id}"],
  ))
  # NodePool karpenter.sh/capacity-type values. "reserved" is only valid when
  # the NodeClass actually selects reservations (Karpenter rejects it
  # otherwise); when present, Karpenter prioritizes reserved capacity before
  # falling back to on-demand/spot.
  # Instance families the GPU NodePools refuse. g7 (RTX PRO 4500 Blackwell) needs
  # NVIDIA driver 595, which the Bottlerocket NVIDIA AMIs ship for Kubernetes 1.37
  # and later only; on 1.36 a g7 node joins but its GPU never comes up, so it is
  # refused there (g7e uses driver 580 and runs on every version). See
  # docs.aws.amazon.com/eks/latest/userguide/ml-eks-optimized-ami.html.
  # ops/lib/recommend_instance/catalog.py mirrors these lists.
  gpu_needs_driver_595                 = ["g7"]
  gpu_driver_595_ok                    = tonumber(split(".", local.cluster_version)[1]) >= 37
  gpu_inference_excluded_families_base = ["g4dn", "g4ad", "p3", "p3dn", "p2"]
  gpu_shared_excluded_families_base    = ["g4dn", "g4ad"]
  gpu_refused_for_driver               = local.gpu_driver_595_ok ? [] : local.gpu_needs_driver_595
  # The largest GPU nodes have a pool of their own (karpenter/large-gpu.yaml,
  # local NVMe as scratch); gpu-inference no longer launches them.
  gpu_large_family_list           = ["p5", "p5e", "p5en", "p6-b200", "p6-b300"]
  gpu_large_families              = jsonencode(local.gpu_large_family_list)
  gpu_inference_excluded_families = jsonencode(concat(local.gpu_inference_excluded_families_base, local.gpu_large_family_list, local.gpu_refused_for_driver))
  gpu_shared_excluded_families    = jsonencode(concat(local.gpu_shared_excluded_families_base, local.gpu_refused_for_driver))

  gpu_capacity_types = join(", ", [
    for t in concat(
      length(var.gpu_capacity_reservation_ids) > 0 ? ["reserved"] : [],
      ["spot", "on-demand"],
    ) : format("%q", t)
  ])

  # GPU data volume size — 200 GiB by default (container images and the model
  # weights), or the operator override for very large models (weights land on
  # this volume via the hf-cache emptyDir; Kimi-K3-class checkpoints need ~2 TiB).
  gpu_node_volume_default_gib = 200
  gpu_node_volume_gib         = var.gpu_node_volume_size_gib > 0 ? var.gpu_node_volume_size_gib : local.gpu_node_volume_default_gib
}

data "kubectl_path_documents" "karpenter_manifests" {
  count   = (local.capabilities.autoscaling || local.eks_auto_mode) ? 1 : 0
  pattern = "${path.module}/karpenter/*.yaml"
  vars = {
    role         = local.capabilities.autoscaling ? aws_iam_role.karpenter_node[0].name : "KarpenterNodeInstanceProfile-${local.cluster_name}"
    cluster_name = local.cluster_name
    environment  = terraform.workspace
    # GPU data volume size (overridable via gpu_node_volume_size_gib for very
    # large models).
    gpu_volume_size = local.gpu_node_volume_gib
    # Capacity Blocks / ODCRs for GPU inference nodes (empty = disabled).
    gpu_capacity_reservation_selector = local.gpu_capacity_reservation_selector
    gpu_capacity_types                = local.gpu_capacity_types
    gpu_inference_excluded_families   = local.gpu_inference_excluded_families
    gpu_shared_excluded_families      = local.gpu_shared_excluded_families
    gpu_large_families                = local.gpu_large_families
  }
  depends_on = [
    module.eks
  ]
}

# Count-stabilization workaround (kubectl provider issue #58). The real
# kubectl_path_documents above interpolates values only known at apply
# (module.karpenter role, ...), so its `.documents`
# length is unknown at plan and can't drive the kubectl_manifest `count`. This
# "dummy" renders the SAME files with empty vars: the document COUNT is
# identical and plan-time-known, while the real content comes from the resource
# above. Deliberately NOT factored into a shared module with the auto-mode twin
# in main.tf — the call-sites differ in vars, and a module would change these
# resources' addresses, forcing destroy/recreate of the live Karpenter
# NodePools/NodeClasses. Fileset counting can't replace it (a file may hold
# multiple YAML documents). Revisit if the provider fixes unknown-count support.
# https://github.com/gavinbunney/terraform-provider-kubectl/issues/58
data "kubectl_path_documents" "karpenter_manifests_dummy" {
  count   = (local.capabilities.autoscaling || local.eks_auto_mode) ? 1 : 0
  pattern = "${path.module}/karpenter/*.yaml"
  vars = {
    role            = ""
    cluster_name    = ""
    environment     = terraform.workspace
    gpu_volume_size = local.gpu_node_volume_gib
    # Plan-time-known (pure function of tfvars) — same values as the real
    # block, but they only need to keep the document COUNT stable.
    gpu_capacity_reservation_selector = local.gpu_capacity_reservation_selector
    gpu_capacity_types                = local.gpu_capacity_types
    gpu_inference_excluded_families   = local.gpu_inference_excluded_families
    gpu_shared_excluded_families      = local.gpu_shared_excluded_families
    gpu_large_families                = local.gpu_large_families
  }
}

resource "kubectl_manifest" "karpenter_manifests" {
  count     = (local.capabilities.autoscaling || local.eks_auto_mode) ? length(data.kubectl_path_documents.karpenter_manifests_dummy[0].documents) : 0
  yaml_body = element(data.kubectl_path_documents.karpenter_manifests[0].documents, count.index)

  depends_on = [helm_release.karpenter]
}
