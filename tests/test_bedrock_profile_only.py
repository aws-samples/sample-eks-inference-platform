"""A Bedrock model offered only through an inference profile is listed and enrollable.

Amazon Ergo is served as global.amazon.ergo-1.0 / us.amazon.ergo-1.0, and
ListFoundationModels does not return amazon.ergo-1.0 in the region (2026-12-03):
new-model --source bedrock said "no Bedrock model matches".
"""
from __future__ import annotations

from recommend_instance import bedrock

FMS = [{"modelId": "amazon.nova-lite-v1:0", "modelName": "Nova Lite", "providerName": "Amazon"}]
PROFILES = {"amazon.nova-lite-v1:0": ["eu.amazon.nova-lite-v1:0"],
            "amazon.ergo-1.0": ["global.amazon.ergo-1.0"],
            "cohere.embed-v4:0": ["global.cohere.embed-v4:0"]}


def test_a_profile_only_model_is_added():
    added = bedrock.profile_only_models(FMS, PROFILES)
    assert [m["modelId"] for m in added] == ["amazon.ergo-1.0"], "an embedding model is not a chat model"
    assert added[0]["profileOnly"] is True


def test_it_resolves_to_its_profile():
    fms = [*FMS, *bedrock.profile_only_models(FMS, PROFILES)]
    for query in ("amazon.ergo-1.0", "global.amazon.ergo-1.0", "ergo"):
        fm, invocation, used_profile = bedrock.resolve("eu-north-1", query, fms, PROFILES)
        assert (fm["modelId"], invocation, used_profile) == ("amazon.ergo-1.0", "global.amazon.ergo-1.0", True)


def test_a_model_the_region_lists_is_not_added_twice():
    assert not [m for m in bedrock.profile_only_models(FMS, PROFILES) if m["modelId"] == "amazon.nova-lite-v1:0"]
