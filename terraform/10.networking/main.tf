
data "aws_availability_zones" "available" {
  # exclude zones where EKS control plane can't reside in: https://docs.aws.amazon.com/eks/latest/userguide/network_reqs.html#network-requirements-subnets
  exclude_zone_ids = ["use1-az3", "usw1-az2", "cac1-az3"]
}

locals {
  name = "${var.shared_config.resources_prefix}-${terraform.workspace}"
  # Use up to var.num_azs zones, but never more than the region actually exposes.
  # ESC (eusc-de-east-1) launched with 2 AZs, while commercial regions have 3+.
  #
  # We select by AZ *ID* (e.g. euscdee1-az1), not name. The terraform-aws-modules/vpc
  # module decides name-vs-id with regexall("^[a-z]{2}-", az): ESC's 4-letter region
  # prefix ("eusc-") fails that test, so an AZ *name* like "eusc-de-east-1a" is
  # misrouted into availability_zone_id and rejected by EC2. AZ IDs never match that
  # regex (in any partition), so they are correctly placed in availability_zone_id.
  azs                   = slice(data.aws_availability_zones.available.zone_ids, 0, min(var.num_azs, length(data.aws_availability_zones.available.zone_ids)))
  private_subnets       = [for k, v in module.subnets.network_cidr_blocks : v if endswith(k, "/private")]
  public_subnets        = [for k, v in module.subnets.network_cidr_blocks : v if endswith(k, "/public")]
  control_plane_subnets = [for k, v in module.subnets.network_cidr_blocks : v if endswith(k, "/controlplane")]

  vpc_cidr_prefix = tonumber(split("/", var.vpc_cidr)[1])

  tags = merge(
    var.tags,
    {
      "Name" : local.name,
      "Environment" : terraform.workspace
      "provisioned-by" : "aws-solutions-library-samples/guidance-for-automated-provisioning-of-application-ready-amazon-eks-clusters"
    }
  )
}

module "subnets" {
  source  = "hashicorp/subnets/cidr"
  version = "1.0.0"

  base_cidr_block = var.vpc_cidr
  networks = concat(
    [for k, v in local.azs : tomap({ "name" = "${v}/private", "new_bits" = var.private_subnets_cidr_prefix - local.vpc_cidr_prefix })],
    [for k, v in local.azs : tomap({ "name" = "${v}/public", "new_bits" = var.public_subnets_cidr_prefix - local.vpc_cidr_prefix })],
    [for k, v in local.azs : tomap({ "name" = "${v}/controlplane", "new_bits" = var.control_plane_subnets_cidr_prefix - local.vpc_cidr_prefix })]
  )
}


module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "6.9.0"

  name = local.name
  cidr = var.vpc_cidr
  azs  = local.azs

  private_subnets = local.private_subnets
  public_subnets  = local.public_subnets
  intra_subnets   = local.control_plane_subnets

  public_subnet_tags = {
    "kubernetes.io/role/elb" = 1
  }

  private_subnet_tags = {
    "kubernetes.io/role/internal-elb" = 1
    # Tags subnets for Karpenter auto-discovery
    "karpenter.sh/discovery" = local.name
  }

  enable_nat_gateway = true
}

# S3 gateway endpoint, for every cluster. S3 traffic from the private subnets
# (the model cache, cached weights streamed into GPU memory, ECR image layers)
# then stays on the AWS network instead of going through the NAT gateways, which
# bill $0.045-0.05 per GB processed. A gateway endpoint itself is free. It was
# created only for private clusters (in module.endpoints below), so on a default
# cluster one 626 GB model load through NAT cost about $230 (2026-12-03).
module "s3_endpoint" {
  source  = "terraform-aws-modules/vpc/aws//modules/vpc-endpoints"
  version = "6.9.0"

  vpc_id = module.vpc.vpc_id
  endpoints = {
    s3 = {
      service         = "s3"
      service_type    = "Gateway"
      route_table_ids = module.vpc.private_route_table_ids
    }
  }

  tags = local.tags
}

# A private cluster created it in module.endpoints: keep that endpoint, do not
# replace it. (No-op on a cluster that never had one.)
moved {
  from = module.endpoints[0].aws_vpc_endpoint.this["s3"]
  to   = module.s3_endpoint.aws_vpc_endpoint.this["s3"]
}

# Interface endpoints, for a private-only API endpoint cluster.
module "endpoints" {
  source  = "terraform-aws-modules/vpc/aws//modules/vpc-endpoints"
  version = "6.9.0"
  # Tolerates a cluster_config without private_eks_cluster, with the default
  # 30.eks/30.cluster applies to the same omission: there
  # endpoint_public_access = try(!var.cluster_config.private_eks_cluster, false),
  # i.e. a missing key means a PRIVATE-only API endpoint, so the VPC endpoints
  # are created here too. Unchanged for any tfvars that sets the key.
  count = try(var.cluster_config.private_eks_cluster, true) ? 1 : 0

  vpc_id                     = module.vpc.vpc_id
  create_security_group      = true
  security_group_name        = "${local.name}-vpc-endpoints"
  security_group_description = "VPC Endpoint Security Group - ${local.name}"
  security_group_rules = {
    ingress_https = {
      description = "HTTPS from VPC - ${local.name}"
      cidr_blocks = [module.vpc.vpc_cidr_block]
    }
  }
  endpoints = {
    aps = {
      service             = "aps"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    aps-workspaces = {
      service             = "aps-workspaces"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    grafana = {
      service             = "grafana"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    grafana-workspace = {
      service             = "grafana-workspace"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    eks-auth = {
      service             = "eks-auth"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    eks = {
      service             = "eks"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    ec2 = {
      service             = "ec2"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    ecr_api = {
      service             = "ecr.api"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    ecr_dkr = {
      service             = "ecr.dkr"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
      # policy              = data.aws_iam_policy_document.generic_endpoint_policy.json
    },
    autoscaling = {
      service             = "autoscaling"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    ebs = {
      service             = "ebs"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    kms = {
      service             = "kms"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    ssm = {
      service             = "ssm"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    ssmmessages = {
      service             = "ssmmessages"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    ec2messages = {
      service             = "ec2messages"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    logs = {
      service             = "logs"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    },
    # Bedrock runtime — lets LiteLLM reach Bedrock models (e.g. Claude Sonnet)
    # without egress to the public Bedrock endpoint. Only relevant on private
    # clusters; public clusters use the default public endpoint (no entry needed).
    bedrock-runtime = {
      service             = "bedrock-runtime"
      private_dns_enabled = true
      subnet_ids          = module.vpc.private_subnets
    }
  }
}

#--------------------------------------------------------------
# Adding guidance solution ID via AWS CloudFormation resource
#--------------------------------------------------------------
resource "random_bytes" "this" {
  length = 2
}
resource "aws_cloudformation_stack" "guidance_deployment_metrics" {
  name          = "tracking-stack-${random_bytes.this.hex}"
  on_failure    = "DO_NOTHING"
  template_body = <<STACK
    {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": "This is Guidance for Automated Provisioning of Application-Ready Amazon EKS Clusters (SO9530)",
        "Resources": {
            "EmptyResource": {
                "Type": "AWS::CloudFormation::WaitConditionHandle"
            }
        }
    }
    STACK
}
