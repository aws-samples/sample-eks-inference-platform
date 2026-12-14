"""What this repository ships is the product, and only the product.

The tree is published as it is. It must not name the tooling or the private
repository that maintain it, and must not carry an AWS account id or an
internal hostname. Checked on
every tracked text file, so a stray comment fails here and not in public.
"""

import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

FORBIDDEN = {
    "update tooling": re.compile("re" + "novate", re.I),
    # Built from parts, so this file does not name them either.
    "private repository": re.compile("|".join(("radu" + "dobrinescu", "ai-platform" + r"-eks\b")), re.I),
    "private CI run": re.compile(r"\bruns?\s+[0-9]{10,}\b|actions/runs/[0-9]+"),
    "AWS account id": re.compile(r"(?<![0-9A-Za-z_.-])[0-9]{12}(?![0-9A-Za-z_-])"),
    "internal hostname": re.compile(r"[A-Za-z0-9.-]+\.(?:corp\.amazon\.com|a2z\.com|aws\.dev|amazon\.dev)\b", re.I),
}
# Provider lock files and recorded Terraform plans hold hashes and sample ids; this file names the words.
SKIP = re.compile(r"(\.terraform\.lock\.hcl$|^tests/fixtures/|^THIRD-PARTY-LICENSES$)")
# Documentation examples that are not real accounts.
EXAMPLE_IDS = {"123456789012", "111122223333", "000000000000"}


def tracked_files():
    out = subprocess.run(["git", "-C", REPO, "ls-files"], stdout=subprocess.PIPE, universal_newlines=True, check=True)
    return [f for f in out.stdout.splitlines() if f and not SKIP.search(f)]


def test_the_tree_names_no_tooling_no_private_repository_and_no_account():
    found = []
    for rel in tracked_files():
        try:
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                text = fh.read()
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue  # binary, a submodule path, or deleted in the working tree
        for what, rx in FORBIDDEN.items():
            for m in rx.finditer(text):
                if what == "AWS account id" and m.group(0) in EXAMPLE_IDS:
                    continue
                line = text.count("\n", 0, m.start()) + 1
                found.append("{}:{}: {} ({!r})".format(rel, line, what, m.group(0)))
    assert not found, "not fit for the public tree:\n  " + "\n  ".join(found[:40])


# A benchmark viewer the prefix-cache demo no longer uses; the demo reports its
# results itself. Built from pieces so this file does not contain the word, and
# checked on every tracked file (no SKIP). LiteLLM's ORM, the same letters plus
# a trailing "a", is a different word and allowed.
REMOVED_VIEWER = re.compile("pr" + "ism(?!a)", re.I)


def test_the_tree_does_not_name_the_removed_benchmark_viewer():
    out = subprocess.run(["git", "-C", REPO, "ls-files"], stdout=subprocess.PIPE, universal_newlines=True, check=True)
    found = []
    for rel in filter(None, out.stdout.splitlines()):
        if REMOVED_VIEWER.search(rel):
            found.append(rel)
        try:
            with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
                text = fh.read()
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        for m in REMOVED_VIEWER.finditer(text):
            found.append("{}:{}: {!r}".format(rel, text.count("\n", 0, m.start()) + 1, m.group(0)))
    assert not found, "the removed benchmark viewer is still named:\n  " + "\n  ".join(found[:40])
