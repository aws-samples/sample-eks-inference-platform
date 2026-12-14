"""Can this AWS account launch the recommended GPU nodes? Its EC2 vCPU quotas.

EC2 limits the vCPUs of running G and P instances per account and region,
On-Demand and Spot separately (Service Quotas, service code ec2). A new
account often has 0 to 64 vCPUs of each, and Karpenter cannot launch a node
past the quota: the model's pod stays Pending, and only Karpenter's log and
the NodeClaim say why. new-model asks before it writes the manifest.

The GPU NodePools allow Spot and On-Demand (karpenter/gpu-*.yaml), so a node
can launch when either quota has room for it. Read-only: the quotas
(servicequotas:GetServiceQuota) and the G/P instances already running
(ec2:DescribeInstances). Without credentials or permission nothing is known
and nothing is said (with --verbose, why).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

# (category, purchase option) -> Service Quotas code (vCPUs).
QUOTA_CODES = {
    ("g", "on-demand"): "L-DB2E81BA",   # Running On-Demand G and VT instances
    ("p", "on-demand"): "L-417A185B",   # Running On-Demand P instances
    ("g", "spot"):      "L-3819A6DF",   # All G and VT Spot Instance Requests
    ("p", "spot"):      "L-7212CCBC",   # All P Spot Instance Requests
}
QUOTA_NAMES = {"g": "G and VT", "p": "P"}


@dataclass(frozen=True)
class QuotaCheck:
    category:  str        # "g" | "p"
    needed:    int        # vCPUs of the nodes the manifest runs at most
    on_demand: int        # the account's quota (vCPUs)
    spot:      int
    used_on_demand: int   # vCPUs of the category's instances running now (counted against On-Demand)
    used_spot: int

    @property
    def room(self) -> int:
        """vCPUs either purchase option can still launch."""
        return max(self.on_demand - self.used_on_demand, self.spot - self.used_spot, 0)

    @property
    def short(self) -> bool:
        return self.needed > self.room


def _quota(client, code: str) -> int:
    try:
        return int(client.get_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"]["Value"])
    except Exception as e:   # noqa: BLE001: an account without the quota applied answers NoSuchResource
        if "NoSuchResource" in type(e).__name__ or "NoSuchResource" in str(e):
            return int(client.get_aws_default_service_quota(ServiceCode="ec2", QuotaCode=code)["Quota"]["Value"])
        raise


def _running_vcpus(ec2, category: str) -> tuple[int, int]:
    """(On-Demand, Spot) vCPUs of the category's instances pending or running."""
    on_demand = spot = 0
    pages = ec2.get_paginator("describe_instances").paginate(Filters=[
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
        {"Name": "instance-type", "Values": [f"{category}*"]},
    ])
    for page in pages:
        for res in page.get("Reservations") or []:
            for inst in res.get("Instances") or []:
                cpu = inst.get("CpuOptions") or {}
                vcpus = int(cpu.get("CoreCount", 0)) * int(cpu.get("ThreadsPerCore", 1))
                if inst.get("InstanceLifecycle") == "spot":
                    spot += vcpus
                else:
                    on_demand += vcpus
    return on_demand, spot


def check(instance, count: int, region: str, *, verbose: bool = False,
          session=None) -> QuotaCheck | None:
    """The quota check for `count` nodes of `instance` in `region`; None when
    it cannot be read (no boto3, credentials or permission)."""
    category = instance.category
    if (category, "on-demand") not in QUOTA_CODES:
        return None
    try:
        if session is None:
            import boto3  # type: ignore
            session = boto3.session.Session(region_name=region)
        sq = session.client("service-quotas", region_name=region)
        ec2 = session.client("ec2", region_name=region)
        on_demand = _quota(sq, QUOTA_CODES[(category, "on-demand")])
        spot = _quota(sq, QUOTA_CODES[(category, "spot")])
        used_od, used_spot = _running_vcpus(ec2, category)
    except Exception as e:   # noqa: BLE001: unknown is not a reason to stop the recommendation
        if verbose:
            print(f"  ! could not read the account's EC2 vCPU quotas in {region} ({e}); "
                  f"needs servicequotas:GetServiceQuota and ec2:DescribeInstances.", file=sys.stderr)
        return None
    return QuotaCheck(category, instance.vcpu * max(1, count), on_demand, spot, used_od, used_spot)


def warning(q: QuotaCheck | None, instance, count: int, region: str) -> str:
    """What to do when the account cannot launch the nodes ("" when it can,
    or when that is not known)."""
    if q is None or not q.short:
        return ""
    name = QUOTA_NAMES[q.category]
    nodes = f"{count}× {instance.name}" if count > 1 else instance.name
    code = QUOTA_CODES[(q.category, "on-demand")]
    want = q.used_on_demand + q.needed
    return (f"This account cannot launch {nodes} in {region}: it needs {q.needed:,} vCPUs, and the EC2 quotas "
            f"for {name} instances leave {q.room:,} (On-Demand {q.on_demand:,}, {q.used_on_demand:,} in use; "
            f"Spot {q.spot:,}, {q.used_spot:,} in use). The pod would stay Pending. Ask for at least "
            f"{math.ceil(want / 4) * 4:,}: aws service-quotas request-service-quota-increase --region {region} "
            f"--service-code ec2 --quota-code {code} --desired-value {math.ceil(want / 4) * 4}")


def as_json(q: QuotaCheck | None) -> dict | None:
    if q is None:
        return None
    return {"category": q.category, "needed_vcpus": q.needed, "on_demand_quota": q.on_demand,
            "spot_quota": q.spot, "on_demand_in_use": q.used_on_demand, "spot_in_use": q.used_spot,
            "launchable": not q.short}
