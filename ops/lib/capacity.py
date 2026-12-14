#!/usr/bin/env python3
"""Where the largest GPU nodes can come from: EC2 Capacity Blocks.

  capacity.py <instance-type> [--count N] [--hours H] [--ends-within-days D]
              --region REGION --cluster CLUSTER

Lists the Capacity Block offerings for the type (cheapest first), marking those
in an Availability Zone where the cluster has no private subnet (Karpenter
could never launch a node there), and the reservations the account already has
for it, with what to do next. Read-only: buying a Capacity Block charges its fee
at once, so the purchase is printed as a command for the operator to run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys

_INSTANCE_TYPE = re.compile(r"\A[a-z][a-z0-9]*(-[a-z0-9]+)?\.[a-z0-9]+\Z")
_CLUSTER = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,99}\Z")
_REGION = re.compile(r"\A[a-z]{2,4}(-[a-z]+){1,3}-[0-9]{1,2}\Z")
RESERVATION_STATES = ["active", "scheduled", "payment-pending", "pending"]


def valid_duration(hours: int) -> bool:
    """Whole days up to 14 days, then whole weeks up to 182 days (EC2's rule)."""
    if 24 <= hours <= 14 * 24:
        return hours % 24 == 0
    return 14 * 24 < hours <= 182 * 24 and hours % (7 * 24) == 0


def _fee(o: dict) -> float:
    try:
        return float(o.get("UpfrontFee") or "inf")
    except ValueError:
        return float("inf")


def _when(t) -> str:
    return t.strftime("%Y-%m-%d %H:%M UTC") if isinstance(t, dt.datetime) else str(t or "?")


def cluster_zones(ec2, cluster: str) -> set[str]:
    subnets = ec2.describe_subnets(Filters=[
        {"Name": "tag:Name", "Values": [f"{cluster}-private-*"]},
        {"Name": "tag:karpenter.sh/discovery", "Values": [cluster]},
    ]).get("Subnets") or []
    return {s["AvailabilityZone"] for s in subnets}


def _api_error(e: Exception) -> tuple[str, str]:
    err = (getattr(e, "response", None) or {}).get("Error") or {}
    return str(err.get("Code") or ""), str(err.get("Message") or e)


def report(ec2, instance_type: str, *, count: int, hours: int, ends_within_days: int | None, cluster: str,
           region: str, now: dt.datetime | None = None) -> str:
    """`ends_within_days`: the block must have ended by then (EC2's
    EndDateRange, which EC2 caps); None asks for whatever EC2 offers."""
    now = now or dt.datetime.now(dt.timezone.utc)
    zones = cluster_zones(ec2, cluster)
    search = {"InstanceType": instance_type, "InstanceCount": count, "CapacityDurationHours": hours}
    if ends_within_days is not None:
        search.update(StartDateRange=now, EndDateRange=now + dt.timedelta(days=ends_within_days))
    offer_problem = ""
    try:
        offers = ec2.describe_capacity_block_offerings(**search).get("CapacityBlockOfferings") or []
    except Exception as e:  # noqa: BLE001 — reported in the output; the reservations are still listed
        code, message = _api_error(e)
        offers = []
        offer_problem = (f"Capacity Blocks are not offered in {region} (EC2 does not know the call there)."
                         if code in ("InvalidAction", "UnsupportedOperation") else f"EC2 answered: {message}")
    offers = sorted(offers, key=lambda o: (_fee(o), str(o.get("StartDate"))))
    held = ec2.describe_capacity_reservations(Filters=[
        {"Name": "instance-type", "Values": [instance_type]},
        {"Name": "state", "Values": RESERVATION_STATES},
    ]).get("CapacityReservations") or []

    window = f", ending within {ends_within_days} days" if ends_within_days is not None else ""
    out = [f"Capacity for {count}x {instance_type} in {region}, {hours} h{window}",
           (f"Cluster {cluster}: private subnets in {', '.join(sorted(zones))}" if zones else
            f"Cluster {cluster}: no private subnets found (is it running in {region}?); every zone is marked"), ""]
    if held:
        out.append("Reservations you have:")
        for r in held:
            out.append(f"  {r['CapacityReservationId']}  {r.get('AvailabilityZone', '?')}  {r.get('State', '?')}  "
                       f"{r.get('AvailableInstanceCount', '?')}/{r.get('TotalInstanceCount', '?')} free  "
                       f"{_when(r.get('StartDate'))} -> {_when(r.get('EndDate'))}  "
                       f"{r.get('ReservationType', '')}".rstrip())
        out += ["  To use one: add its id to gpu_capacity_reservation_ids in terraform/00.global/vars/<env>.tfvars",
                "  and run ./platformctl up <env>; the gpu-large and gpu-inference pools then launch into it.", ""]
    if offer_problem:
        out.append(offer_problem)
        return "\n".join(out) + "\n"
    if not offers:
        out.append(f"There is no Capacity Block offering for {count}x {instance_type} of {hours} h{window} "
                   f"right now. Try another duration or count, later, or another region.")
        return "\n".join(out) + "\n"
    out.append("Capacity Block offerings (cheapest first):")
    for o in offers:
        az = o.get("AvailabilityZone", "?")
        mark = "" if az in zones else "  <- no cluster subnet in this zone: Karpenter cannot use it"
        out.append(f"  {o['CapacityBlockOfferingId']}  {az}  {_when(o.get('StartDate'))} -> {_when(o.get('EndDate'))}  "
                   f"${_fee(o):,.2f} {o.get('CurrencyCode', 'USD')} upfront{mark}")
    usable = next((o for o in offers if o.get("AvailabilityZone") in zones), None)
    if usable:
        out += ["", "To buy one (this charges the upfront fee at once; nothing here buys it for you):",
                f"  aws ec2 purchase-capacity-block --capacity-block-offering-id {usable['CapacityBlockOfferingId']} "
                f"--instance-platform Linux/UNIX --region {region}",
                "Then add the reservation id it returns to gpu_capacity_reservation_ids in your tfvars and run "
                "./platformctl up <env>."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="platformctl capacity")
    p.add_argument("instance_type")
    p.add_argument("--count", type=int, default=1, help="instances (default 1)")
    p.add_argument("--hours", type=int, default=24,
                   help="duration: whole days up to 14 days, then whole weeks up to 182 days (default 24)")
    p.add_argument("--ends-within-days", type=int, default=None,
                   help="only blocks that end within this many days (EC2 caps how far ahead; default: whatever "
                        "EC2 offers)")
    p.add_argument("--region", required=True)
    p.add_argument("--cluster", required=True)
    a = p.parse_args(argv)
    problems = []
    if not _INSTANCE_TYPE.match(a.instance_type):
        problems.append(f"not an EC2 instance type: {a.instance_type!r}")
    if not valid_duration(a.hours):
        problems.append(f"--hours {a.hours}: whole days up to 14 days (24-336), then whole weeks up to 182 days")
    if not 1 <= a.count <= 64:
        problems.append(f"--count {a.count}: 1 to 64")
    if a.ends_within_days is not None and not 1 <= a.ends_within_days <= 182:
        problems.append(f"--ends-within-days {a.ends_within_days}: 1 to 182")
    if not _REGION.match(a.region) or not _CLUSTER.match(a.cluster):
        problems.append("region or cluster name not recognised")
    if problems:
        print("error: " + "; ".join(problems), file=sys.stderr)
        return 2
    import boto3
    ec2 = boto3.client("ec2", region_name=a.region)
    try:
        sys.stdout.write(report(ec2, a.instance_type, count=a.count, hours=a.hours,
                                ends_within_days=a.ends_within_days, cluster=a.cluster, region=a.region))
    except Exception as e:  # noqa: BLE001 — subnets or reservations could not be read
        print(f"error: {_api_error(e)[1]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
