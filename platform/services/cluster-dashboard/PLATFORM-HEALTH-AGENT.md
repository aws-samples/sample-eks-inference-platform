# Platform Health Agent

> **Packaging:** the agent ships as a **component of the cluster-dashboard app**,
> not as a standalone service. Its manifests live alongside the dashboard's
> (`platform/services/cluster-dashboard/pha-*.yaml`, wired via that directory's
> `kustomization.yaml`) and **everything runs in the `ai-platform` namespace** —
> no dedicated namespace, no separate ArgoCD Application.

EKS-native platform capability. Watches the cluster for actionable
incidents (CrashLoopBackOff, OOMKilled, FailedScheduling, NodeNotReady, …),
investigates with `kiro-cli`, surfaces the proposed fix in the existing
**cluster-dashboard** with `[Approve]` / `[Dismiss]` buttons, and applies
the fix only after you click Approve.

The agent's `event-watcher` Deployment is **always synced** with the dashboard,
but **idles gracefully** until a Kiro API key is present: with no key it boots,
serves a healthy endpoint, and watches nothing (no investigations, no Jobs), so a
default cluster stays green. Creating the key Secret (one `kubectl` command,
below) activates it — no Terraform, no GitOps change.

---

## Approvals UX

Approvals happen entirely **inside the cluster-dashboard** (`http://localhost:9090`
over `./platformctl tunnel`, or its CloudFront URL when the edge is on; both sit
behind the Cognito sign-in). When the agent finishes an investigation,
the dashboard's topbar shows a `🔔 N pending` badge. Click it to open a panel
listing each proposed fix with its severity, root cause, fix commands, and
`[Approve]` / `[Dismiss]` buttons.

**No external messaging system required** — no Slack app, no email. Approving
or dismissing a fix runs commands against the cluster, so it requires a
signed-in admin (see [SECURITY.md](../../../SECURITY.md)); everyone else sees
the proposals read-only.

---

## Enable / disable

The agent's manifests are **always deployed** (they're part of the always-synced
cluster-dashboard app). What gates it is a single Secret holding your Kiro API
key — exactly like the `hf-token` Secret for gated HuggingFace models, it's an
external credential you create with `kubectl`, not Terraform.

**Enable** — first set `CLUSTER_NAME` and `AWS_REGION` in `pha-config.yaml`
(step 2 below), then create the Secret and restart the watcher to pick it up:

```bash
kubectl create secret generic platform-health-agent-secrets \
  -n ai-platform --from-literal=KIRO_API_KEY='kr-xxxxxxxxxxxxxxxxxxxxxxxx'
kubectl rollout restart deployment event-watcher -n ai-platform
```

The event-watcher reads `KIRO_API_KEY` (mounted `optional: true`); present → it
activates and begins investigating; absent → it idles. The DB credentials it
needs (`platform-db-credentials`) already exist in `ai-platform`, so the pod
never CrashLoops either way. No `terraform apply`, no tfvar, no ApplicationSet
edit.

**Disable** — delete the Secret + restart:

```bash
kubectl delete secret platform-health-agent-secrets -n ai-platform
kubectl rollout restart deployment event-watcher -n ai-platform
```

It returns to idle. The `platform_health_agent` postgres database persists
(intentional — re-enabling resumes from the same state). The dashboard's top
bar then reads **Health Agent: off**, with the reason in its tooltip.

---

## One-time setup

### 1. Get the Kiro API key

1. <https://kiro.dev/> → log in → API keys → create a key with headless-mode scope.
2. Copy the key value (one-time view).

### 2. Tell the agent which cluster it is on

In `platform/services/cluster-dashboard/pha-config.yaml` set `CLUSTER_NAME` to your
cluster (`<resources_prefix>-<environment>`, for example `ai-platform-dev`) and
`AWS_REGION` to its region, then commit and push. The shipped values are
placeholders; with them the agent's AWS calls fail.

### 3. Create the Secret + activate the watcher

```bash
kubectl create secret generic platform-health-agent-secrets \
  -n ai-platform --from-literal=KIRO_API_KEY='kr-xxxxxxxxxxxxxxxxxxxxxxxx'
kubectl rollout restart deployment event-watcher -n ai-platform

# Verify the Secret landed:
kubectl -n ai-platform get secret platform-health-agent-secrets \
  -o jsonpath='{.data}' | python3 -c "import sys,json; print(list(json.loads(sys.stdin.read()).keys()))"
# Expected: ['KIRO_API_KEY']

kubectl get pods -n ai-platform -l app.kubernetes.io/name=event-watcher -w
```

No Slack tokens, no signing secrets, no domain — the only secret you supply is
the Kiro API key (the DB credentials already live in `ai-platform`).

Expected:
1. `event-watcher-…` Pod comes up Ready 1/1 within 60s and logs
   `event-watcher started: …` (instead of the `Platform Health Agent DISABLED` idle line).
2. cluster-dashboard auto-detects investigations; refresh the dashboard (`http://localhost:9090` over `./platformctl tunnel`) and the topbar shows `🔔 0 pending`.

> **Tip:** to keep the key out of shell history / make it reproducible, you can
> store it in AWS Secrets Manager and sync it with an `ExternalSecret` instead of
> `kubectl create secret`. The External Secrets Operator is installed only when
> `observability_configuration.aws_oss_tooling = true`.

---

## Architecture

```
                        ┌────────────────────────┐
                        │  event-watcher (1)     │
                        │  Watches K8s API       │ — platform-health-agent-reader SA
                        │  Spawns Investigator   │   (cluster-wide get/list/watch)
                        └────────────┬───────────┘
                                     │ creates Job
                                     ▼
                        ┌────────────────────────┐
                        │ Investigator Job       │
                        │ kiro-cli + kubectl     │ — platform-health-agent-reader SA
                        │ → /results/findings.   │   (read-only, RBAC-enforced)
                        │   json                 │
                        └────────────┬───────────┘
                                     │ persist_findings.py investigation
                                     ▼
                        ┌────────────────────────┐
                        │ platform_health_agent DB        │ ◄── poll every 2s
                        │  (on platform-db-0)    │     by cluster-dashboard
                        └────────────────────────┘     backend
                                     ▲
                                     │ click [Approve]
                                     │ in cluster-dashboard topbar
                        ┌────────────┴───────────┐
                        │ cluster-dashboard      │ — cluster-dashboard SA
                        │ topbar approvals UI    │   + create-jobs in
                        │ POST /api/v1/          │     ai-platform ns
                        │   investigations/      │
                        │   <id>/approve         │
                        │ Spawns Remediator      │
                        └────────────┬───────────┘
                                     │ creates Job
                                     ▼
                        ┌────────────────────────┐
                        │ Remediator Job         │ — platform-health-agent-writer SA
                        │ kiro-cli + kubectl     │   (RoleBinding scoped to:
                        │ Applies, verifies,     │    `inference` and each
                        │ → /results/result.json │    `team-*` namespace)
                        └────────────┬───────────┘
                                     │ persist_findings.py remediation
                                     ▼
                        ┌────────────────────────┐
                        │ platform_health_agent DB        │
                        │ status='done'          │
                        └────────────────────────┘
```

### Code

The event watcher (`scripts/event_watcher.py`) is the entry point: settings
from the environment, idle mode without a key, one thread per loop. The
logic lives in the shared `pha` package (ConfigMap
`platform-health-agent-scripts`, keys `pha__<file>`, projected to
`/opt/lib/pha/` by the `pha-lib` volumes):

| Module | Content |
|---|---|
| `pha/triggers.py` | Trigger rules as pure functions on Kubernetes objects in their JSON shape: pods, Warning events, nodes, stuck kro resources; owner key for debounce; own workloads and namespace filters |
| `pha/loading.py` | Whether a model pod is still loading (container started, no restart, within its engine timeout, `VLLM_ENGINE_READY_TIMEOUT_S`, default 600 s, + 120 s). The agent investigates no loading pod; the dashboard shows it as a state, not an alert (shared with the dashboard backend) |
| `pha/watch.py` | Watch loops for pods, events and nodes, the stuck-resource scan, and spawning an investigation (throttle, row, Job, debounce) |
| `pha/rbac.py` | Writer RoleBindings in `inference` and `team-*` (every 5 minutes) |
| `pha/health.py` | Health endpoint on port 8080 for the probes (Kubernetes API and database reachable) |
| `pha/db.py` | Agent database: throttle, counters, investigation rows, approvals, and the `agent_status` heartbeat (on / off and why, written every minute, also while idle) |
| `pha/jobs.py` | Investigator and Remediator Job specs (shared with the dashboard backend) |
| `pha/log.py` | JSON logs |

The dashboard backend imports `pha/db.py`, `pha/jobs.py` and `pha/log.py`. It
mounts them from its own ConfigMap (`cluster-dashboard-backend`, whose name
carries a content hash), so a change to one of them restarts the dashboard on
the next sync. The event watcher reads the fixed-name ConfigMap and needs
`kubectl rollout restart deployment event-watcher -n ai-platform` after a
change to its scripts.

Tests run without a cluster or database:
`python3 -m pytest -q platform/services/cluster-dashboard/tests/test_pha_*.py`.
The trigger cases are in `tests/pha_cases.py`; with the `kubernetes` package
on `PYTHONPATH` they also run through the real client models.

---

## Configuration

Most useful settings of [`pha-config.yaml`](./pha-config.yaml):

| Key | Effect |
|-----|--------|
| `CLUSTER_NAME`, `AWS_REGION` | The cluster the agent runs on (set these first) |
| `WATCH_NAMESPACES` | `*` = all (minus excludes), or comma list |
| `EXCLUDE_NAMESPACES` | Never investigate events in these namespaces |
| `TRIGGER_*` | Toggle each trigger type (`true`/`false`) |
| `MAX_CONCURRENT_INVESTIGATIONS` | Cluster-wide cap (default 3) |
| `MAX_INVESTIGATIONS_PER_DAY` | Daily budget (default 50) |
| `KIRO_MODEL_INVESTIGATE` | Model used for investigation prompts |
| `KIRO_CLI_VERSION` | Kiro CLI release the Jobs install (`latest` = the newest) |
| `DEBOUNCE_WINDOW_SEC` | Suppress repeat investigations for the same resource |

The approval settings (`APPROVAL_EXPIRY_HOURS`, `MAX_REMEDIATIONS_PER_DAY`) and the
remediation model (`KIRO_MODEL_REMEDIATE`) are environment values of the dashboard, in
[`manifests.yaml`](./manifests.yaml).

The ConfigMap keeps its name (kustomize adds no hash suffix to it), so editing it and pushing restarts nothing: the event watcher and the dashboard read it when they start. Apply a change with `kubectl rollout restart deployment event-watcher cluster-dashboard -n ai-platform`. In-flight Jobs keep their original env.

## Where your data goes

The agent is off until you create its API-key Secret. Once it is on:

- **What an investigation reads.** The event that triggered it, and through the
  Kubernetes API (read-only, cluster-wide): pods and their logs, events, nodes,
  services, deployments and other workload objects, jobs, autoscalers, the
  platform's model and team resources. It cannot read Secrets or ConfigMaps.
  If its pod has AWS credentials, the EKS tools can also read EKS and
  CloudWatch data of the cluster; the platform grants it none.
- **What leaves your AWS account.** `kiro-cli` sends the prompt and what the
  tools returned (the items above, including log lines your workloads wrote) to
  the Kiro service, which runs the models. That service is outside your account
  and your cluster's region; how it stores and uses the data is set by Kiro's
  terms: <https://kiro.dev/docs/privacy-and-security/data-protection/>. Limit
  what can be sent with `WATCH_NAMESPACES` and `EXCLUDE_NAMESPACES`.
- **What stays in the cluster.** Each finding (summary, severity, proposed
  commands, who approved it) is stored in the platform's Postgres, database
  `platform_health_agent`, and shown in the dashboard to signed-in admins and
  developers. A Job's pod and its log are deleted an hour after it ends. The
  Kiro API key stays in the Secret `platform-health-agent-secrets`.
- **What the Jobs download.** Every Job fetches kubectl from `dl.k8s.io`, its
  Python packages from PyPI, and the Kiro CLI installer and release from
  `cli.kiro.dev` (and its download host). The versions are pinned
  (`KUBECTL_VERSION`, the package pins, `KIRO_CLI_VERSION`); the installer
  script itself is not checked against a checksum. A cluster without internet
  egress to these hosts and to the Kiro service cannot run the agent.
- **What a remediation can change.** Proposed commands are checked against a
  fixed allowlist before anyone sees them, nothing runs without an admin's
  approval, and the Job that applies a fix can write only to the `inference`
  and `team-*` namespaces.

---

## Operations

### Read the audit trail

```bash
# All investigations, newest first:
kubectl exec -n ai-platform platform-db-0 -- \
  psql -U platform -d platform_health_agent -c \
  "SELECT id, created_at, status, trigger_kind, resource_namespace, resource_name FROM investigations ORDER BY created_at DESC LIMIT 20"

# Today's counters:
kubectl exec -n ai-platform platform-db-0 -- \
  psql -U platform -d platform_health_agent -c "SELECT * FROM today_counters"

# Pending approvals (also visible in the dashboard):
kubectl exec -n ai-platform platform-db-0 -- \
  psql -U platform -d platform_health_agent -c \
  "SELECT id, trigger_kind, resource_namespace, resource_name, created_at FROM investigations WHERE status='awaiting_approval'"
```

### Pause without disabling

```bash
kubectl scale deployment event-watcher -n ai-platform --replicas=0
# Resume:
kubectl scale deployment event-watcher -n ai-platform --replicas=1
```

ArgoCD will revert this within ~3 min because of `selfHeal: true`. For a longer pause, set all `TRIGGER_*=false` in the ConfigMap, push, and restart the event-watcher (`kubectl rollout restart deployment event-watcher -n ai-platform`).

### Inspect a running investigation

```bash
kubectl get jobs -n ai-platform
kubectl logs -n ai-platform job/investigator-<8-char-hex>
```

---

## Troubleshooting

### "The top bar says Health Agent: off, stale or unknown"

The chip reads the watcher's `agent_status` heartbeat: **off** (the watcher
runs but has no Kiro key; the tooltip says why), **stale** (no heartbeat for
5 minutes: the watcher is down or cannot reach the database), **unknown** (the
dashboard cannot reach the agent database, or the watcher has not written its
first heartbeat yet), **on**, or **N fixes to approve**.

1. `kubectl logs -n ai-platform deploy/cluster-dashboard --tail=50` — should show successful `db_health` polls. If `connection refused` or `database does not exist`, the watcher's `db-init` initContainer didn't run.
2. `kubectl logs -n ai-platform deploy/event-watcher -c db-init` — the DB-provisioning initContainer; check it completed without error.
3. `kubectl logs -n ai-platform deploy/event-watcher --tail=20` — should log `event-watcher started: …`. If it logs `Platform Health Agent DISABLED — no KIRO_API_KEY`, the agent is idle (no Kiro key — see Enable / disable).

### "The agent investigated something silly"

- Tighten `EXCLUDE_NAMESPACES`: add the namespace.
- Toggle off the noisy trigger via `TRIGGER_*=false`.
- If a specific resource keeps re-triggering: check the `debounce` table:
  ```sql
  SELECT * FROM debounce ORDER BY last_seen DESC LIMIT 10;
  ```

### "Approve button does nothing"

- Open browser dev tools → Network tab → click Approve again. The POST should return 200.
- Possible non-200 reasons:
  - `409 expired` — investigation older than `APPROVAL_EXPIRY_HOURS`.
  - `429 budget exceeded` — daily remediation budget hit.
  - `503 db unavailable` — postgres/agent connectivity broken.

### "Remediator gets 403"

- The target namespace doesn't have a `platform-health-agent-writer` RoleBinding.
- The reconciler runs every 5 min for `team-*` namespaces. If you just created a team and clicked Approve before the next sweep, the binding doesn't exist yet.
- Force a sweep: `kubectl rollout restart deployment event-watcher -n ai-platform`.
- Check: `kubectl get rolebinding platform-health-agent-writer -n team-yourteam -o yaml`.

---

## Cost notes

The agent uses Kiro CLI hosted models. `KIRO_MODEL_*` in `pha-config.yaml` selects
them (default `auto`); the daily budgets in the same file bound the spend. Typical
use is 5-30K tokens per investigation and 5-15K per remediation.

---

## Future work

- ESO-backed secret rotation
- Webhook-style remediation that opens a PR instead of applying imperatively
- ARM64 image variants
- Prometheus metrics + Grafana dashboard
