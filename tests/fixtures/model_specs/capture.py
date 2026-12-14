"""Snapshot of what new-model reads for a model (ModelSpec), for the
validation test (tests/test_recommender_validation.py), which runs offline.

    PYTHONPATH=ops/lib python3 tests/fixtures/model_specs/capture.py <hf-model-id> ...
"""
import dataclasses
import json
import sys
from pathlib import Path

from recommend_instance.model import fetch_model

HERE = Path(__file__).resolve().parent

for model_id in sys.argv[1:]:
    spec = fetch_model(model_id, None)
    doc = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(spec).items()}
    (HERE / (model_id.replace("/", "__") + ".json")).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(model_id, "->", model_id.replace("/", "__") + ".json")
