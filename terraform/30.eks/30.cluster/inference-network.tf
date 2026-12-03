################################################################################
# Who may connect to the pods of the `inference` namespace.
#
# The model servers there need no key: LiteLLM in front of them holds the keys,
# budgets, rate limits and each team's model list. A team can start pods in its
# own namespace, and without this policy every model server (and the autoscaling
# Prometheus) was reachable from there, past all of that.
#
# Admitted: every namespace EXCEPT the team namespaces. A team namespace carries
# the label `ai-platform/team` (set by the AITeam resource graph; a team cannot
# change its namespace's labels). The platform's namespaces, KEDA, and any
# namespace an operator adds have no such label and connect as before, so
# nothing has to be listed here when a component is added.
#
# Also admitted, by address: the dedicated control-plane subnets. The managed
# Prometheus scraper of the optional observability stack
# (40.observability/45.aws-oss-observability) is not a pod: its network
# interfaces are in those subnets and a namespace rule cannot match it. No pod
# has an address there, so admitting the range admits no team workload. When
# the control plane shares the node subnets (cluster_config.use_intra_subnets =
# false) every pod has an address in them: no range is added then, and that
# scraper no longer collects from pods in `inference`.
#
# Ingress only. Egress stays open (model pods pull weights and images), and
# connections from a node to its own pods (kubelet probes, port-forward) are
# not subject to NetworkPolicy.
#
# Created here, not through GitOps: it needs the subnets' address ranges, and
# it must exist as soon as the namespace does. Enforcement is the VPC CNI's
# network policy agent (enableNetworkPolicy in main.tf) or, in Auto Mode, the
# NodeClass networkPolicy setting — the same that enforces each team's own
# ingress policy.
################################################################################

locals {
  control_plane_only_subnet_ids = try(var.cluster_config.use_intra_subnets, true) ? toset(data.terraform_remote_state.vpc.outputs.intra_subnet_ids) : toset([])
}

data "aws_subnet" "control_plane_only" {
  for_each = local.control_plane_only_subnet_ids
  id       = each.value
}

resource "kubernetes_network_policy_v1" "inference_ingress" {
  count = local.capabilities.gitops ? 1 : 0

  metadata {
    name      = "platform-and-operators-only"
    namespace = "inference"
    labels    = { "app.kubernetes.io/part-of" = "ai-platform" }
  }

  spec {
    pod_selector {}
    policy_types = ["Ingress"]

    ingress {
      from {
        namespace_selector {
          match_expressions {
            key      = "ai-platform/team"
            operator = "DoesNotExist"
          }
        }
      }

      dynamic "from" {
        for_each = data.aws_subnet.control_plane_only
        content {
          ip_block {
            cidr = from.value.cidr_block
          }
        }
      }
    }
  }

  depends_on = [kubernetes_namespace.inference]
}
