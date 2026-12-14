"""`platformctl capacity <instance-type>`: where the largest GPU nodes can come from.

p5en and p6 nodes are usually only available through EC2 Capacity Blocks.
The command lists the offerings for a type (cheapest first), the reservations
the account already has for it, and what to do with one. It only reads: buying
a Capacity Block charges its fee at once, so the purchase is a command the
operator runs. An offering in an Availability Zone where the cluster has no
private subnet is marked: Karpenter could never launch a node there.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
from pathlib import Path

import pytest

import capacity

ROOT = Path(__file__).resolve().parents[1]
T0 = dt.datetime(2026, 12, 10, 11, 30, tzinfo=dt.timezone.utc)


def api_error(code: str, message: str) -> Exception:
    e = Exception(message)
    e.response = {"Error": {"Code": code, "Message": message}}
    return e


class EC2:
    def __init__(self, offerings=(), reservations=(), subnet_azs=("eu-central-1a", "eu-central-1b"), offer_error=None):
        self._offerings, self._reservations, self._azs = list(offerings), list(reservations), list(subnet_azs)
        self._offer_error = offer_error
        self.calls: list[tuple[str, dict]] = []

    def describe_capacity_block_offerings(self, **kw):
        self.calls.append(("offerings", kw))
        if self._offer_error is not None:
            raise self._offer_error
        return {"CapacityBlockOfferings": self._offerings}

    def describe_capacity_reservations(self, **kw):
        self.calls.append(("reservations", kw))
        return {"CapacityReservations": self._reservations}

    def describe_subnets(self, **kw):
        self.calls.append(("subnets", kw))
        return {"Subnets": [{"AvailabilityZone": az} for az in self._azs]}


def offering(oid, az, fee, start=T0, hours=24):
    return {"CapacityBlockOfferingId": oid, "InstanceType": "p5en.48xlarge", "AvailabilityZone": az,
            "InstanceCount": 1, "StartDate": start, "EndDate": start + dt.timedelta(hours=hours),
            "CapacityBlockDurationHours": hours, "UpfrontFee": fee, "CurrencyCode": "USD"}


class TestDuration:
    @pytest.mark.parametrize("hours", [24, 48, 336, 504, 4368])
    def test_whole_days_to_two_weeks_then_whole_weeks_to_182_days(self, hours):
        assert capacity.valid_duration(hours)

    @pytest.mark.parametrize("hours", [0, 12, 25, 360, 4536, -24])
    def test_anything_else_is_refused(self, hours):
        assert not capacity.valid_duration(hours)


class TestReport:
    def test_offerings_are_listed_cheapest_first_and_marked_by_zone(self):
        ec2 = EC2(offerings=[offering("cb-2", "eu-central-1a", "900.00"), offering("cb-1", "eu-central-1c", "700.00"),
                             offering("cb-3", "eu-central-1b", "800.00")])
        text = capacity.report(ec2, "p5en.48xlarge", count=1, hours=24, ends_within_days=None, cluster="ai-platform-dev",
                               region="eu-central-1", now=T0)
        rows = [ln for ln in text.splitlines() if re.search(r"\bcb-\d\b", ln) and "$" in ln]
        assert [re.search(r"cb-\d", r).group(0) for r in rows] == ["cb-1", "cb-3", "cb-2"]
        assert "no cluster subnet" in rows[0] and "no cluster subnet" not in rows[1]

    def test_by_default_it_asks_for_the_type_count_and_duration_only(self):
        ec2 = EC2()
        capacity.report(ec2, "p5en.48xlarge", count=2, hours=48, ends_within_days=None, cluster="c", region="r", now=T0)
        assert dict(ec2.calls)["offerings"] == {"InstanceType": "p5en.48xlarge", "InstanceCount": 2,
                                                "CapacityDurationHours": 48}

    def test_a_window_is_the_latest_end_of_the_block(self):
        # EndDateRange is when the block must have ended (EC2 caps how far ahead).
        ec2 = EC2()
        capacity.report(ec2, "p5en.48xlarge", count=1, hours=48, ends_within_days=7, cluster="c", region="r", now=T0)
        kw = dict(ec2.calls)["offerings"]
        assert kw["StartDateRange"] == T0 and kw["EndDateRange"] == T0 + dt.timedelta(days=7)

    def test_a_region_without_capacity_blocks_says_so_and_still_lists_reservations(self):
        ec2 = EC2(offer_error=api_error("InvalidAction", "The action DescribeCapacityBlockOfferings is not valid"),
                  reservations=[{"CapacityReservationId": "cr-1", "AvailabilityZone": "eu-central-1a",
                                 "State": "active", "TotalInstanceCount": 1, "AvailableInstanceCount": 1}])
        text = capacity.report(ec2, "p5en.48xlarge", count=1, hours=48, ends_within_days=None, cluster="c",
                               region="eu-central-1", now=T0)
        assert "Capacity Blocks are not offered in eu-central-1" in text and "cr-1" in text

    def test_another_api_answer_is_reported_as_it_is(self):
        ec2 = EC2(offer_error=api_error("InvalidParameterValue", "End date must not be later than Sat Dec 12"))
        text = capacity.report(ec2, "p5en.48xlarge", count=1, hours=48, ends_within_days=30, cluster="c",
                               region="us-east-1", now=T0)
        assert "End date must not be later than Sat Dec 12" in text

    def test_the_cluster_zones_come_from_its_private_subnets(self):
        ec2 = EC2()
        capacity.report(ec2, "p5en.48xlarge", count=1, hours=24, ends_within_days=None, cluster="ai-platform-dev",
                        region="r", now=T0)
        filters = {f["Name"]: f["Values"] for f in dict(ec2.calls)["subnets"]["Filters"]}
        assert filters == {"tag:Name": ["ai-platform-dev-private-*"], "tag:karpenter.sh/discovery": ["ai-platform-dev"]}

    def test_existing_reservations_are_shown_with_how_to_use_them(self):
        ec2 = EC2(reservations=[{"CapacityReservationId": "cr-0abc", "AvailabilityZone": "eu-central-1a",
                                 "State": "scheduled", "TotalInstanceCount": 1, "AvailableInstanceCount": 1,
                                 "StartDate": T0, "EndDate": T0 + dt.timedelta(days=1),
                                 "ReservationType": "capacity-block"}])
        text = capacity.report(ec2, "p5en.48xlarge", count=1, hours=24, ends_within_days=None, cluster="c",
                               region="eu-central-1", now=T0)
        assert "cr-0abc" in text and "scheduled" in text
        assert "gpu_capacity_reservation_ids" in text
        res_kw = dict(ec2.calls)["reservations"]
        filters = {f["Name"]: f["Values"] for f in res_kw["Filters"]}
        assert filters["instance-type"] == ["p5en.48xlarge"]
        assert set(filters["state"]) >= {"active", "scheduled"}

    def test_the_purchase_is_a_command_for_the_operator_and_never_run(self):
        ec2 = EC2(offerings=[offering("cb-1", "eu-central-1a", "700.00")])
        text = capacity.report(ec2, "p5en.48xlarge", count=1, hours=24, ends_within_days=None, cluster="c",
                               region="eu-central-1", now=T0)
        assert "aws ec2 purchase-capacity-block --capacity-block-offering-id cb-1 --instance-platform Linux/UNIX " \
               "--region eu-central-1" in text
        assert "charges" in text.lower()
        assert not any(name.startswith("purchase") for name, _ in ec2.calls)

    def test_no_offering_says_so(self):
        text = capacity.report(EC2(), "p5en.48xlarge", count=1, hours=24, ends_within_days=None, cluster="c",
                               region="r", now=T0)
        assert "no Capacity Block offering" in text


class TestCli:
    @pytest.mark.parametrize("argv", [["not a type"], ["p5en.48xlarge", "--hours", "25"],
                                      ["p5en.48xlarge", "--count", "0"], ["p5en.48xlarge", "--ends-within-days", "0"]])
    def test_bad_input_is_refused(self, argv, capsys):
        assert capacity.main([*argv, "--region", "eu-central-1", "--cluster", "c"]) == 2

    def test_platformctl_passes_the_envs_region_and_cluster(self, tmp_path):
        fake = tmp_path / "capacity.py"
        fake.write_text('import sys\nprint("ARGS=" + " ".join(sys.argv[1:]))\n')
        text = (ROOT / "platformctl").read_text(encoding="utf-8")
        fn = re.search(r"^cmd_capacity\(\) \{\n.*?^\}\n", text, flags=re.S | re.M).group(0)
        script = (f'set -euo pipefail\nLIB_DIR="{tmp_path}"\nneed(){{ :; }}\ndie(){{ echo "DIE $*"; exit 1; }}\n'
                  'resolve_env(){ echo dev; }\npin_region(){ export AWS_REGION=eu-central-1; }\n'
                  'cluster_of(){ echo ai-platform-dev; }\n' + fn + "cmd_capacity p5en.48xlarge --hours 48\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                           env={**os.environ, "AWS_REGION": ""})
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ARGS=p5en.48xlarge --hours 48 --region eu-central-1 --cluster ai-platform-dev" in r.stdout

    def test_it_is_listed_in_the_help(self):
        text = (ROOT / "platformctl").read_text(encoding="utf-8")
        assert "./platformctl capacity" in text.split("set -euo pipefail", 1)[0]
        assert re.search(r"^\s+capacity\) cmd_capacity", text, flags=re.M)
