"""GitOps deploy / undeploy: write (or delete) a model's serving endpoint YAML
and commit + push it, so ArgoCD applies (or prunes) the change.

Both paths are surgical: they stage ONLY the one model file (never a blanket
`git add`), so an unrelated dirty working tree is left untouched. A push failure
leaves a local commit behind — reported, not hidden — so the user can retry.

After a successful push we trigger an *explicit* ArgoCD sync of the `models`
app pinned to the pushed commit (best-effort, via kubectl). This does two things
the plain push could not: it applies the change in seconds instead of waiting
for ArgoCD's ~3-minute git poll, and — crucially for --undeploy — an explicit
sync bypasses ArgoCD's automated-sync guard that REFUSES to prune an app down to
zero resources. That guard is why deleting the *last* model's YAML used to leave
its serving endpoint stranded: the dir rendered no manifests, so auto-sync
skipped the prune. A manual sync has no such restriction.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys

from .paths import (
    MODELS_ROOT,
    SCALE_MODELS_DIR,
    find_model_files,
    is_valid_model_name,
    list_deployed_models,
)
from .ux import _palette, _should_use_colour

# ArgoCD Application naming for deploy/undeploy sync targets. Models are served
# from workloads/models/inference/ by the Application "models-inference" (the
# workloads-models ApplicationSet, one fixed element); the name is derived from
# the path in _app_for_path, and this constant is its prefix.
ARGOCD_NAMESPACE = "argocd"
ARGOCD_MODELS_APP = "models"
# The llm-d scale tier lives in a separate dir owned by its own ArgoCD app.
ARGOCD_SCALE_MODELS_APP = "scale-models"
# Git keeps no empty directory, and an Argo CD application whose directory is
# not in git reports "app path does not exist" and syncs nothing: the last
# model removed would keep running. The platform's repository ships this file
# in workloads/models/inference/; --undeploy writes it where it is missing (a
# separate workloads repository). Argo CD reads .yaml, .yml and .json only.
KEEP_FILE = "README.md"
KEEP_FILE_TEXT = """# Models served by this environment

One YAML file per model. Keep this file: it keeps the directory in git when no
model is deployed, and Argo CD reports "app path does not exist" for a directory
that is not in git. Argo CD ignores the file itself.
"""


def _app_for_path(yaml_path: str) -> str:
    # Scale tier (workloads/scale-models/) is a single list-generator app.
    if yaml_path.startswith(SCALE_MODELS_DIR):
        return ARGOCD_SCALE_MODELS_APP
    # vLLM tier: workloads/models/inference/<name>.yaml -> "models-inference".
    ns = os.path.relpath(yaml_path, MODELS_ROOT).split(os.sep)[0]
    return f"{ARGOCD_MODELS_APP}-{ns}"


def _run(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True)


def _repo_root() -> str:
    """Resolve the git repo root from this file's location (works regardless of
    the caller's CWD)."""
    here = os.path.dirname(os.path.abspath(__file__))
    r = _run(["git", "rev-parse", "--show-toplevel"], cwd=here)
    if r.returncode != 0:
        sys.exit(f"error: not inside a git repository ({r.stderr.strip()})")
    return r.stdout.strip()


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        # Non-interactive without --yes → refuse rather than act silently.
        sys.stderr.write("refusing to proceed without a TTY; pass --yes to confirm.\n")
        return False
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _keep_dir_in_git(root: str, rel_path: str) -> str | None:
    """Called after the model file `rel_path` is removed: when nothing else is
    left in its directory, write KEEP_FILE there and return its path (to commit
    with the removal). None when the directory still has a file."""
    rel_dir = os.path.dirname(rel_path)
    abs_dir = os.path.join(root, rel_dir)
    if os.path.isdir(abs_dir) and os.listdir(abs_dir):
        return None
    os.makedirs(abs_dir, exist_ok=True)
    with open(os.path.join(abs_dir, KEEP_FILE), "w", encoding="utf-8") as f:
        f.write(KEEP_FILE_TEXT)
    return os.path.join(rel_dir, KEEP_FILE)


def _commit_paths(rel_path: str, also: str | None) -> list[str]:
    """The paths one deploy/undeploy commit is limited to."""
    return [rel_path, also] if also else [rel_path]


def _git_commit_push(root: str, rel_path: str, commit_msg: str, C: type, also: str | None = None) -> int:
    """Stage exactly `rel_path` (a create, modify, OR delete) and `also` when
    given, commit, and push. Returns a process exit code. `-A` is required so a
    deletion stages cleanly — a plain `git add -- <path>` errors with 'pathspec
    did not match' once the file is gone, which is what silently broke --undeploy."""
    paths = _commit_paths(rel_path, also)
    add = _run(["git", "add", "-A", "--", *paths], cwd=root)
    if add.returncode != 0:
        print(f"{C.RED}git add failed:{C.RESET} {add.stderr.strip()}", file=sys.stderr)
        return 1

    # Nothing staged (e.g. file content identical / already absent) → no-op.
    staged = _run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=root)
    if staged.returncode == 0:
        print(f"{C.YELLOW}No change to commit{C.RESET} — {rel_path} already in the "
              f"desired state. Nothing pushed.")
        return 0

    commit = _run(["git", "commit", "-m", commit_msg, "--", *paths], cwd=root)
    if commit.returncode != 0:
        print(f"{C.RED}git commit failed:{C.RESET} {commit.stderr.strip()}", file=sys.stderr)
        return 1
    print(f"{C.GREEN}✓ committed{C.RESET} {commit_msg}")

    push = _run(["git", "push"], cwd=root)
    if push.returncode != 0:
        print(f"{C.RED}git push failed:{C.RESET} {push.stderr.strip()}", file=sys.stderr)
        print(f"{C.DIM}The commit is saved locally — fix the remote/auth and "
              f"`git push` to apply it.{C.RESET}", file=sys.stderr)
        return 1
    print(f"{C.GREEN}✓ pushed{C.RESET}")
    return 0


def _pushed_sha(root: str) -> str | None:
    """Resolve the commit just pushed, so the ArgoCD sync can be pinned to it
    (avoids a race where ArgoCD syncs a stale cached HEAD)."""
    r = _run(["git", "rev-parse", "HEAD"], cwd=root)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _argocd_sync(root: str, C: type, app: str = ARGOCD_MODELS_APP) -> None:
    """Best-effort: trigger an explicit ArgoCD sync of the `models` app, pinned to
    the just-pushed commit, via `kubectl patch ... operation`.

    Why this exists: speed. It skips ArgoCD's ~3-minute git poll, so the change
    lands in seconds. Automated sync applies the same commit by itself when this
    request is missed (the models app allows a sync to zero resources, so the
    last model is removed too).

    This is advisory, never fatal: the push already succeeded (git is the source
    of truth). If kubectl is missing or the cluster is unreachable, we say so and
    fall back to ArgoCD's own polling — the command still returns success."""
    if shutil.which("kubectl") is None:
        print(f"{C.DIM}kubectl not found — ArgoCD will reconcile on its next "
              f"git poll (~3 min).{C.RESET}")
        return

    sha = _pushed_sha(root)
    # prune=true is mandatory for --undeploy (the resource must be removed).
    # Pin to the pushed SHA when known so ArgoCD doesn't sync a stale cached HEAD;
    # otherwise let it resolve the target branch's HEAD itself.
    sync_spec = {"prune": True}
    if sha:
        sync_spec["revision"] = sha
    operation = {"operation": {
        "initiatedBy": {"username": "recommend-instance"},
        "sync": sync_spec,
    }}

    patch = _run(
        ["kubectl", "patch", "application", app,
         "-n", ARGOCD_NAMESPACE, "--type", "merge", "-p", json.dumps(operation)],
        cwd=root,
    )
    if patch.returncode != 0:
        err = patch.stderr.strip()
        if "NotFound" in err or "not found" in err:
            # The workloads ApplicationSets make this app when the platform is
            # installed; it is missing only while Argo CD is still starting.
            print(f"{C.YELLOW}ArgoCD app '{app}' does not exist{C.RESET} — the commit is "
                  f"pushed, and Argo CD applies it once the app is there.")
            print(f"{C.DIM}Check the platform's apps: ./platformctl status{C.RESET}")
        else:
            print(f"{C.YELLOW}Could not trigger an ArgoCD sync{C.RESET} "
                  f"({err or 'kubectl failed'}).")
            print(f"{C.DIM}Not fatal — ArgoCD reconciles on its next git poll "
                  f"(~3 min), or run: "
                  f"argocd app sync {app} --prune{C.RESET}")
        return

    pin = f" @ {sha[:7]}" if sha else ""
    print(f"{C.GREEN}✓ ArgoCD sync triggered{C.RESET} ({app}{pin}, "
          f"prune) — applies in seconds.")


def _ensure_hf_token_secret(namespace: str, token: str, root: str, C: type) -> None:
    """Create/update the namespace-scoped `hf-token` Secret (key `token`) that the
    serving pod reads via `secretKeyRef` (env HF_TOKEN). Without it the pod pulls
    HuggingFace unauthenticated (rate-limited/slow, and gated models fail).

    The secret is a credential and must NOT be committed to git, so it lives
    outside the GitOps flow. We build the Secret manifest IN-PROCESS (the token is
    base64-encoded in memory) and pipe it to `kubectl apply -f -`, so the token
    never appears on any argv — it would otherwise be readable in
    /proc/<pid>/cmdline by a co-tenant on a shared operator/CI host and could leak
    into shell history or CI logs. Idempotent (apply creates or updates).
    Best-effort — a failure here does not undo the push (git remains the source of
    truth); we print a manual fallback."""
    manual = (f'  printf %s "$HF_TOKEN" | kubectl create secret generic hf-token '
              f'-n {namespace} --from-file=token=/dev/stdin')
    if shutil.which("kubectl") is None:
        print(f"{C.YELLOW}kubectl not found{C.RESET} — could not create the hf-token "
              f"secret; the pod will pull HuggingFace unauthenticated. Create it with:\n{manual}")
        return
    # Manifest built here (not via `kubectl create secret --from-literal`, which
    # puts the token on argv). base64(data) is the Secret wire format; apply reads
    # it from stdin only.
    manifest = json.dumps({
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "hf-token", "namespace": namespace},
        "type": "Opaque",
        "data": {"token": base64.b64encode(token.encode()).decode()},
    })
    apply = subprocess.run(["kubectl", "apply", "-n", namespace, "-f", "-"],
                           input=manifest, capture_output=True, text=True, cwd=root)
    if apply.returncode != 0:
        print(f"{C.YELLOW}Could not apply the hf-token secret{C.RESET} "
              f"({apply.stderr.strip() or 'kubectl failed'}).")
        print(f"{C.DIM}Create it manually:\n{manual}{C.RESET}")
        return
    print(f"{C.GREEN}✓ hf-token secret ensured{C.RESET} in namespace '{namespace}' — "
          f"the pod authenticates to HuggingFace. (An already-running pod must be "
          f"restarted to pick it up: kubectl rollout restart deploy -n {namespace} -l app.kubernetes.io/instance)")


def deploy_model(name: str, yaml_path: str, yaml_body: str, commit_msg: str,
                 args) -> int:
    """Write the model YAML to the repo and commit + push it."""
    C = _palette(_should_use_colour(args))
    root = _repo_root()
    abs_path = os.path.join(root, yaml_path)

    action = "Overwrite" if os.path.exists(abs_path) else "Create"
    print(f"\n{C.BOLD}{action} {yaml_path}{C.RESET} → git push → ArgoCD deploys "
          f"{C.BOLD}{name}{C.RESET}.")

    # Show exactly what will be written (or, on overwrite, what changes) so the
    # user confirms with full sight of the manifest — not a blind [y/N].
    if os.path.exists(abs_path):
        import difflib
        with open(abs_path) as f:
            old = f.read()
        diff = list(difflib.unified_diff(
            old.splitlines(), yaml_body.splitlines(),
            fromfile="current", tofile="new", lineterm="",
        ))
        if diff:
            print(f"\n  {C.DIM}Changes vs the current manifest:{C.RESET}")
            for ln in diff[2:]:   # skip the ---/+++ file headers
                if ln.startswith("+"):
                    print(f"  {C.GREEN}{ln}{C.RESET}")
                elif ln.startswith("-"):
                    print(f"  {C.RED}{ln}{C.RESET}")
                else:
                    print(f"  {C.DIM}{ln}{C.RESET}")
        else:
            print(f"\n  {C.DIM}(identical to the current file — nothing would change){C.RESET}")
    else:
        from .summary_parts import manifest_block
        print()
        for ln in manifest_block(yaml_path, yaml_body, C):
            print(ln)

    if not _confirm("\nProceed?", args.yes):
        print("Aborted — nothing written.")
        return 1

    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w") as f:
        f.write(yaml_body)
    print(f"{C.GREEN}✓ wrote{C.RESET} {yaml_path}")

    rc = _git_commit_push(root, yaml_path, commit_msg, C)
    if rc == 0:
        # If a token was supplied (--hf-token or $HF_TOKEN), ensure the pod's
        # hf-token Secret exists in the target namespace BEFORE the sync creates
        # the pod (secretKeyRef is read at pod start; it's optional, so a missing
        # secret silently yields unauthenticated HF pulls). Namespace is read
        # from the manifest so it works for inference/ and team-<name>/ alike.
        token = getattr(args, "hf_token", None)
        if token:
            m = re.search(r"^\s*namespace:\s*(\S+)", yaml_body, re.M)
            ns = m.group(1) if m else "inference"
            _ensure_hf_token_secret(ns, token, root, C)
        _argocd_sync(root, C, _app_for_path(yaml_path))
        if should_follow(args):
            from . import rollout
            return rollout.follow(name, _app_for_path(yaml_path), sha=_pushed_sha(root),
                                  expected_s=int(getattr(args, "expected_start_s", 0) or 0),
                                  scale_to_zero=bool(re.search(r"^\s*minReplicas:\s*0\b", yaml_body, re.M)),
                                  replacing=action == "Overwrite", C=C)
        print(f"\n{C.DIM}Watch it come up:{C.RESET} ./platformctl new-model --status {name}")
        print(f"{C.DIM}Remove it later:{C.RESET} "
              f"./platformctl new-model --undeploy {name}")
    return rc


def should_follow(args) -> bool:
    """--wait / --no-wait; by default only in a terminal (a script gets its exit code at once).

    A BedrockModel has no serving pod or rollout to follow: its CR is the whole
    deployment. Never follow one, even when --wait was passed."""
    if getattr(args, "source", "") == "bedrock":
        return False
    wait = getattr(args, "wait", None)
    if wait is not None:
        return bool(wait)
    return sys.stdout.isatty() and not getattr(args, "json", False)


def status_model(name: str, args) -> int:
    """Follow a deployed model (by its manifest's name) to its first answer."""
    C = _palette(_should_use_colour(args))
    if not is_valid_model_name(name):
        print(f"{C.RED}Invalid model name:{C.RESET} {name!r}", file=sys.stderr)
        return 2
    root = _repo_root()
    matches = find_model_files(root, name)
    if len(matches) != 1:
        print(f"{C.RED}{'No' if not matches else 'More than one'} manifest named {name}.yaml{C.RESET} "
              f"under {MODELS_ROOT}/ or {SCALE_MODELS_DIR}/", file=sys.stderr)
        return 2
    with open(os.path.join(root, matches[0])) as f:
        body = f.read()
    if re.search(r"^kind:\s*BedrockModel\s*$", body, re.M):
        m = re.search(r"^\s*namespace:\s*(\S+)", body, re.M)
        ns = m.group(1) if m else "inference"
        print(f"{name} is a BedrockModel: there is no serving rollout to follow.")
        print(f"  {C.DIM}Check the CR and its LiteLLM registration:{C.RESET}")
        print(f"    kubectl get bedrockmodel {name} -n {ns}")
        print(f"    kubectl get application models-{ns} -n argocd")
        return 0
    from . import rollout
    return rollout.follow(name, _app_for_path(matches[0]), sha=None, expected_s=0,
                          scale_to_zero=bool(re.search(r"^\s*minReplicas:\s*0\b", body, re.M)), C=C)


def undeploy_model(name: str, args) -> int:
    """Delete a model's YAML from the repo and commit + push so ArgoCD prunes the
    serving endpoint (which also deregisters it from LiteLLM via the finalizer).
    Needs no model lookup — operates purely on the file by name."""
    C = _palette(_should_use_colour(args))

    # Validate before touching the filesystem: `name` is an RFC 1123 label, which
    # also blocks path traversal (a "name" like ../../terraform/main can't escape
    # the workloads tree and get committed/pushed as a deletion).
    if not is_valid_model_name(name):
        print(f"{C.RED}Invalid model name:{C.RESET} {name!r} — must be a lowercase "
              f"DNS-1123 label (letters, digits, '-'), e.g. 'qwen3-32b'.", file=sys.stderr)
        return 2

    root = _repo_root()
    # Recursive search: matches the platform-default inference/ placement AND team
    # team-<name>/ placements (the deploy directory is shared via .paths.KIND_DIR).
    matches = find_model_files(root, name)
    if not matches:
        print(f"{C.RED}No such model file:{C.RESET} {name}.yaml "
              f"(searched {MODELS_ROOT}/ recursively and {SCALE_MODELS_DIR}/)")
        deployed = list_deployed_models(root)
        if deployed:
            print(f"{C.DIM}Deployed models:{C.RESET}")
            for m, rel in deployed:
                print(f"  {m}  {C.DIM}({rel}){C.RESET}")
        return 2
    if len(matches) > 1:
        print(f"{C.RED}Ambiguous:{C.RESET} '{name}' matches multiple manifests — "
              f"remove the specific file manually:", file=sys.stderr)
        for rel in matches:
            print(f"  {rel}", file=sys.stderr)
        return 2
    rel_path = matches[0]
    abs_path = os.path.join(root, rel_path)

    print(f"\n{C.BOLD}Delete {rel_path}{C.RESET} and push so ArgoCD removes "
          f"{C.BOLD}{name}{C.RESET} (the serving endpoint is pruned and LiteLLM "
          f"deregisters it).")
    if not _confirm("Proceed?", args.yes):
        print("Aborted — file left in place.")
        return 1

    # Remove the file on disk only — staging is handled uniformly by
    # _git_commit_push (`git add -A`). Do NOT `git rm` here: that pre-stages the
    # deletion, and the subsequent add then had nothing to match → the commit was
    # skipped and the file was left deleted-but-not-committed (the bug this fixes).
    try:
        os.remove(abs_path)
    except OSError as e:
        print(f"{C.RED}could not remove {rel_path}:{C.RESET} {e}", file=sys.stderr)
        return 1

    # The last model of the directory: keep the directory in git (KEEP_FILE).
    rc = _git_commit_push(root, rel_path, f"chore: undeploy {name}", C, _keep_dir_in_git(root, rel_path))
    if rc == 0:
        # Asks Argo CD to remove the endpoint now; automated sync would do it on
        # its next poll.
        _argocd_sync(root, C, _app_for_path(rel_path))
        print(f"\n{C.DIM}Confirm removal:{C.RESET} "
              f"kubectl get vllmendpoints,llmdendpoints,llmddisaggendpoints,multinodeendpoints -n inference")
    return rc
