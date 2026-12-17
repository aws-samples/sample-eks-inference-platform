#!/usr/bin/env bash
# probe-image.sh <image>: record what one vLLM build's `vllm serve` accepts.
#
# Resolves <image> (a tag or a digest) to the build it points to, runs
# ops/image/probe_vllm_flags.py in that build in one pod on a CPU node of the
# current cluster (no GPU; the image is pulled once, ~10 GB), and writes
# ops/lib/recommend_instance/image_flags/<digest>.json. new-model then removes
# a recipe's options that this build rejects (image_check.py).
#
#   ops/image/probe-image.sh vllm/vllm-openai:amazon-fmr-ergo
set -euo pipefail

image=${1:?usage: probe-image.sh <image>}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out_dir="$root/ops/lib/recommend_instance/image_flags"
namespace=${PROBE_NAMESPACE:-ai-platform}

digest=$(PYTHONPATH="$root/ops/lib" python3 - "$image" <<'PY'
import sys
from recommend_instance import image_registry
info = image_registry.resolve(sys.argv[1])
if info is None:
    sys.exit(f"could not resolve {sys.argv[1]} in its registry")
print(info.digest)
PY
)
repo=${image%@*}
repo_no_tag=$repo
case ${repo##*/} in *:*) repo_no_tag=${repo%:*} ;; esac
pinned="$repo_no_tag@$digest"
pod="vllm-probe-${digest:7:12}"
echo "probing $image = $pinned (pod $namespace/$pod)"

overrides=$(python3 - "$pod" "$pinned" "$here/probe_vllm_flags.py" <<'PY'
import json, sys
pod, image, script = sys.argv[1], sys.argv[2], open(sys.argv[3], encoding="utf-8").read()
print(json.dumps({"spec": {
    "restartPolicy": "Never",
    "nodeSelector": {"karpenter.sh/nodepool": "default"},
    "containers": [{
        "name": pod, "image": image, "command": ["python3", "-c", script],
        "env": [{"name": "CUDA_VISIBLE_DEVICES", "value": ""}],
        "resources": {"requests": {"cpu": "1", "memory": "4Gi", "ephemeral-storage": "40Gi"},
                      "limits": {"memory": "8Gi"}},
    }],
}}))
PY
)
kubectl -n "$namespace" delete pod "$pod" --ignore-not-found >/dev/null
kubectl -n "$namespace" run "$pod" --image="$pinned" --restart=Never --overrides="$overrides" >/dev/null
trap 'kubectl -n "$namespace" delete pod "$pod" --ignore-not-found --wait=false >/dev/null; [ -z "${out:-}" ] || rm -f "$out.tmp"' EXIT

for _ in $(seq 1 120); do
  phase=$(kubectl -n "$namespace" get pod "$pod" -o jsonpath='{.status.phase}' 2>/dev/null || true)
  case $phase in Succeeded|Failed) break ;; esac
  sleep 10
done
[ "$phase" = Succeeded ] || { kubectl -n "$namespace" logs "$pod" --tail=30 || true; echo "probe pod ended: ${phase:-not started}" >&2; exit 1; }

mkdir -p "$out_dir"
out="$out_dir/${digest#sha256:}.json"
# The result is the probe's one PROBE_RESULT line (vLLM logs to the same
# stream); written to a temporary file first, so a failed probe never
# replaces a saved one.
kubectl -n "$namespace" logs "$pod" | python3 -c '
import json, sys
image, digest = sys.argv[1], sys.argv[2]
lines = [ln for ln in sys.stdin.read().splitlines() if ln.startswith("PROBE_RESULT ")]
if not lines:
    sys.exit("the probe printed no PROBE_RESULT line")
doc = json.loads(lines[-1].split(" ", 1)[1])
print(json.dumps({"image": image, "digest": digest, **doc}, indent=1, sort_keys=True))
' "$image" "$digest" > "$out.tmp"
mv "$out.tmp" "$out"
echo "wrote $out ($(python3 -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["options"]))' "$out") options)"
