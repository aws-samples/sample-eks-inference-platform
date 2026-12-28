"""gpuNames are Karpenter's karpenter.k8s.aws/instance-gpu-name values.

Karpenter labels a GPU with EC2's GpuInfo name, lower case, spaces as dashes
(karpenter-provider-aws pkg/providers/instancetype/types.go, lowerKabobCase).
Until 2026-12-20 new-model took the first word of the catalog's label: both
RTX PRO cards became "rtx", a label no node has, so a manifest with
gpuNames: [rtx] (NemoChonk-Nano on g7e) would stay Pending forever.
"""
from __future__ import annotations

import pytest

from recommend_instance import catalog
from recommend_instance.recipes import gpu_name

# EC2 DescribeInstanceTypes GpuInfo.Gpus[0].Name, us-west-2, 2026-12-20.
EC2_GPU_NAME = {
    "p4d.24xlarge": "A100", "p4de.24xlarge": "A100", "g5.xlarge": "A10G", "p6-b200.48xlarge": "B200",
    "p6-b300.48xlarge": "B300", "p5.4xlarge": "H100", "p5e.48xlarge": "H200", "p5en.48xlarge": "H200",
    "g6.xlarge": "L4", "g6e.xlarge": "L40S", "g7.8xlarge": "RTX PRO 4500", "g7e.4xlarge": "RTX PRO Server 6000",
    "g4dn.xlarge": "T4",
}


def karpenter_label(ec2_name: str) -> str:
    return ec2_name.replace(" ", "-").lower()


@pytest.mark.parametrize("instance, ec2_name", sorted(EC2_GPU_NAME.items()))
def test_the_label_karpenter_puts_on_the_node(instance, ec2_name):
    inst = next(i for i in catalog.INSTANCES if i.name == instance)
    assert gpu_name(inst.gpu) == karpenter_label(ec2_name)


def test_every_catalog_gpu_is_checked():
    checked = {next(i for i in catalog.INSTANCES if i.name == n).gpu for n in EC2_GPU_NAME}
    assert {i.gpu for i in catalog.INSTANCES} <= checked


def test_the_two_rtx_cards_differ():
    assert gpu_name("RTX PRO 6000") == "rtx-pro-server-6000"
    assert gpu_name("RTX PRO 4500") == "rtx-pro-4500"
