"""Pieces of new-model's default output, shared by every path (one node, a
fleet, several nodes, Amazon Bedrock).

The shape is always the same. What is read sits in titled sections with a
rail on the left; what is copied (commands, the manifest) never does, so it
pastes as it is. The last lines on the screen are the decision and the next
command.

    <model> · <params> · <precision> · <window>

    ┌─ Recommendation  for <the load> ──────────────────────────
    │  ✓ <what is deployed> · <GPUs> · <layout> · <price>
    │    Speed    ...
    │    Context  ...
    │    Serving  ...
    │    Weights  ...
    │    ⚠ only what the operator must act on or know before deploying
    └───────────────────────────────────────────────────────────

    ┌─ Options  <n> fit · layouts from <model>'s recipe ─────────
    │       Instance  GPUs  Layout  tok/s  $/hr  $/mo
    │    →  ...                                     [recommended]
    │       ...                                     [Capacity Block likely]
    └───────────────────────────────────────────────────────────

    › tips: the other tiers, how to size for a load, a cheaper checkpoint

    Summary: <pick> · <price> · <speed> · <n> warnings

    deploy  ./platformctl new-model ... --deploy
            --show-manifest prints the manifest · --verbose shows how it was sized

The manifest is printed with --show-manifest, and by --deploy before it asks.
Colour is never the only signal: each tag is a word and each line a glyph.
"""

from __future__ import annotations

import re
import textwrap

from .throughput import SPEED_UNCERTAINTY

WIDTH = 100
LABEL = 9                      # "Context  "
INDENT = 2                     # rows under the pick, inside a section
RAIL = 3                       # "│  " before every line of a section
HOURS_PER_MONTH = 730
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def short_count(n: float) -> str:
    """1.11T, 684B, 30.5B, 8.19B, 56B: three significant digits."""
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return f"{n:,.0f}"


def window_text(tokens: int) -> str:
    """1,048,576 -> 1M; 131,072 -> 131,072."""
    if tokens >= 2 ** 20 and tokens % 2 ** 20 == 0:
        return f"{tokens // 2 ** 20}M"
    return f"{tokens:,}"


# The memory these GPUs are sold with, where it differs from what EC2 reports
# (catalog.Instance.vram_gb): shown, not computed with.
MARKETED_GB = {"A10G": 24, "L4": 24, "L40S": 48}


def gpu_label(inst) -> str:
    """"H200 141 GB", "L40S 48 GB": the catalog's name with the memory per GPU."""
    name = re.sub(r"(\d+)GB$", r"\1 GB", inst.gpu)
    return name if name.endswith(" GB") else f"{name} {MARKETED_GB.get(inst.gpu, inst.vram_gb)} GB"


def gpus_text(inst, count: int) -> str:
    return f"{count}× {gpu_label(inst)}"


def money(usd_h: float) -> str:
    return f"${usd_h:,.2f}/hr"


def monthly(usd_h: float) -> str:
    return f"~${usd_h * HOURS_PER_MONTH:,.0f}/mo"


def price_origin(price_src: str, region: str) -> str:
    """Where the price comes from, in a few words."""
    if price_src.startswith(("cache (", "AWS Pricing API (")):
        return f"on demand in {region}"
    m = re.search(r"static catalog \((\S+?)[,)]", price_src)
    return f"{m.group(1)} list price" if m else price_src


def band() -> str:
    return f"estimated, ±{SPEED_UNCERTAINTY:.0%}"


def headline(model, quant: str) -> str:
    """The model in one line: its id, size, precision and context window."""
    size = f"{short_count(model.params)} params"
    tags = []
    if any("multi-modal" in w for w in model.warnings):
        tags.append("multi-modal")
    if model.is_moe:
        active = model.active_params or (model.params * model.active_experts / model.num_experts
                                         if model.num_experts else 0)
        tags.append(f"MoE, {short_count(active)} active" if active else "MoE")
    if tags:
        size += f" ({', '.join(tags)})"
    return f"{model.model_id} · {size} · {quant} · {window_text(model.max_position)}-token window"


def headline_line(model, quant: str, C: type) -> str:
    """The headline with the model's id in bold and the rest dimmed."""
    mid, _, rest = headline(model, quant).partition(" · ")
    return f"{C.BOLD}{mid}{C.RESET}{C.DIM} · {rest}{C.RESET}" if rest else f"{C.BOLD}{mid}{C.RESET}"


def visible(text: str) -> int:
    """The width a line takes on screen, without its colour codes."""
    return len(ANSI.sub("", text))


def screen_width() -> int:
    """The width of the rules: the terminal's, at most WIDTH (WIDTH when the
    output is not a terminal, so tests and logs do not depend on it)."""
    import shutil
    import sys
    if not sys.stdout.isatty():
        return WIDTH
    return max(60, min(WIDTH, shutil.get_terminal_size((WIDTH, 24)).columns))


def section(title: str, note: str, body: list[str], C: type) -> list[str]:
    """A titled block with a rail on its left; open on the right, so a narrow
    terminal or a wide character never breaks its border."""
    w = screen_width()
    head = f"┌─ {title}" + (f"  {note}" if note else "") + " "
    top = (f"{C.DIM}┌─{C.RESET} {C.BOLD}{title}{C.RESET}" + (f"  {C.DIM}{note}{C.RESET}" if note else "")
           + f" {C.DIM}{'─' * max(3, w - len(head))}{C.RESET}")
    rail = f"{C.DIM}│{C.RESET}"
    return [top, *[f"{rail}  {ln}" if ln else rail for ln in body], f"{C.DIM}└{'─' * (w - 1)}{C.RESET}"]


def detail(label: str, text: str, C: type) -> list[str]:
    """One row under the pick, wrapped with the continuation under the text."""
    lead = " " * INDENT + f"{C.BLUE}{label:<{LABEL}}{C.RESET}"
    wrapped = textwrap.wrap(text, width=WIDTH - RAIL - INDENT - LABEL, break_on_hyphens=False) or [""]
    return [lead + wrapped[0]] + [" " * (INDENT + LABEL) + w for w in wrapped[1:]]


def warning_lines(warnings: list[str], C: type) -> list[str]:
    """⚠ rows under the pick, inside its section."""
    out: list[str] = []
    for text in dict.fromkeys(w for w in warnings if w):        # each once, in order
        wrapped = textwrap.wrap(text, width=WIDTH - RAIL - INDENT - 2, break_on_hyphens=False) or [""]
        out.append(" " * INDENT + f"{C.YELLOW}⚠ {wrapped[0]}{C.RESET}")
        out += [" " * (INDENT + 2) + f"{C.YELLOW}{w}{C.RESET}" for w in wrapped[1:]]
    return out


def warning_count(lines: list[str]) -> int:
    return sum(1 for ln in lines if ANSI.sub("", ln).lstrip().startswith("⚠"))


def tip(text: str, C: type) -> list[str]:
    """› one suggestion, outside the sections, wrapped under its text. A
    command in it goes on a line of its own, never wrapped, so it copies whole."""
    words, sep, command = text.partition("./platformctl ")
    wrapped = textwrap.wrap(words.rstrip(), width=WIDTH - 2, break_on_hyphens=False) or [""]
    out = [f"{C.BLUE}›{C.RESET} {wrapped[0]}"] + [f"  {w}" for w in wrapped[1:]]
    return out + ([f"  {C.CYAN}{sep}{command}{C.RESET}"] if sep else [])


def tone(note: str, C: type) -> str:
    """The colour of a tag: green for the pick, red for what cannot launch,
    amber for what to check first, blue for information."""
    n = note.lower()
    if n == "recommended":
        return C.GREEN
    if "cannot launch" in n:
        return C.RED
    if any(k in n for k in ("capacity block", "over --max-price", "under ", "no price", "no native kernels",
                            "does not reach", "not the recipe's gpu")):
        return C.YELLOW
    return C.BLUE


def tags(note: str, C: type) -> str:
    """"recommended · Capacity Block likely" -> "[recommended] [Capacity Block likely]"."""
    return " ".join(f"{tone(t, C)}[{t}]{C.RESET}" for t in note.split(" · ") if t)


def table(header: tuple[str, ...], rows: list[tuple[str, ...]], right: set[int], C: type,
          highlight: int | None = None, strong: frozenset[int] | set[int] = frozenset()) -> list[str]:
    """A small aligned table; the last column (a note) is shown as tags and not
    padded. Row `highlight` (the pick) is bold with a green marker; in the
    other rows the `strong` columns (the prices) are bold. Widths come from the
    plain text, so colour never shifts a column."""
    cols = len(header)
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(cols - 1)]

    def cell(i: int, text: str, style: str) -> str:
        gap = " " * (widths[i] - len(text))
        shown = f"{style}{text}{C.RESET}" if style and text else text
        return gap + shown if i in right else shown + gap

    def line(r: tuple[str, ...], styles: dict[int, str], note: str) -> str:
        cells = [cell(i, r[i], styles.get(i, "")) for i in range(cols - 1)]
        return ("  ".join(cells) + ("  " + note if note else "")).rstrip()

    out = [f"{C.DIM}{line(header, {}, '')}{C.RESET}"]
    for n, r in enumerate(rows):
        if n == highlight:
            styles = {i: C.BOLD for i in range(1, cols - 1)} | {0: C.GREEN + C.BOLD}
        else:
            styles = {i: C.BOLD for i in strong}
        out.append(line(r, styles, tags(r[-1], C)))
    return out


def manifest_block(path: str, body: str, C: type) -> list[str]:
    """The manifest between two rules, its lines as they are (so it copies
    and pastes as YAML), comments dimmed."""
    w = screen_width()
    head = f"── {path} "
    out = [f"{C.DIM}──{C.RESET} {C.BOLD}{path}{C.RESET} {C.DIM}{'─' * max(3, w - len(head))}{C.RESET}"]
    for ln in body.rstrip().splitlines():
        code, sep, comment = ln.partition("   # ")
        out.append(f"{code}{C.DIM}{sep}{comment}{C.RESET}" if sep else ln)
    return out + [f"{C.DIM}{'─' * w}{C.RESET}"]


def summary_line(parts: list[str], warnings: int, C: type) -> str:
    """"Summary: p5e.48xlarge · $63.30/hr · ~89 tok/s for one user · 1 warning"."""
    dot = f"{C.DIM} · {C.RESET}"
    shown = [f"{C.GREEN}{parts[0]}{C.RESET}", *parts[1:]]
    if warnings:
        shown.append(f"{C.YELLOW}{warnings} warning{'s' if warnings > 1 else ''}{C.RESET}")
    return f"{C.DIM}Summary:{C.RESET} " + dot.join(shown)


def placement_note(kind: str, instance: str, pinned: bool, nodes: int = 1, gpus: tuple[str, ...] = (),
                   max_gpus: int = 0) -> str:
    """Whether the deploy launches the instance type the recommendation
    names: pinned (--instance-type on a VLLMEndpoint, or a group of nodes,
    whose manifest always names its type), or not, and then how to pin it."""
    if not kind:
        return ""
    if kind == "MultiNodeEndpoint":
        return (f"The deploy pins {instance}: the manifest names it (instanceType), and all {nodes} nodes of "
                f"the group are that type.")
    if pinned:
        return f"The deploy pins {instance} (--instance-type): the manifest names it (instanceType)."
    if gpus:
        return (f"The deploy does not pin {instance}: Karpenter launches the cheapest available node with one of "
                f"the GPU types the manifest runs on as written ({', '.join(gpus)}), {instance} when it has "
                f"capacity" + (f"; --max-price: no node with more than {max_gpus} GPU{'s' if max_gpus > 1 else ''}"
                               if max_gpus else "") + ".")
    how = ("the llm-d tiers cannot pin one" if kind in ("LLMDEndpoint", "LLMDDisaggEndpoint")
           else f"to pin it, add --instance-type {instance} to the --deploy command")
    return (f"The deploy does not pin {instance}: Karpenter launches a node that meets the manifest's GPU "
            f"requirements, by availability and price, and it may be another type; {how}.")


def _note_lines(note: str, C: type) -> list[str]:
    return [f"        {C.DIM}{ln}{C.RESET}" for ln in textwrap.wrap(note, width=WIDTH - 8)] if note else []


def next_lines(command: str, C: type, *, manifest_shown: bool = False,
               verbose_hint: str = "how it was sized", placement: str = "") -> list[str]:
    """The command that deploys this, how to see more, and what the deploy
    does not pin (placement_note)."""
    hints = ([] if manifest_shown else ["--show-manifest prints the manifest"]) + \
            ([f"--verbose shows {verbose_hint}"] if verbose_hint else [])
    out = [f"{C.BOLD}deploy{C.RESET}  {C.CYAN}./platformctl new-model {command} --deploy{C.RESET}"]
    if hints:
        out.append(f"        {C.DIM}{' · '.join(hints)}{C.RESET}")
    return out + _note_lines(placement, C)


def ending(summary: str, command: str, args, C: type, manifest: tuple[str, str] | None,
           verbose_hint: str = "how it was sized", placement: str = "") -> list[str]:
    """What closes every default output: the summary, then (with
    --show-manifest) the manifest, then the deploy command and what it does
    not pin. With --deploy the deploy itself follows: it shows the manifest
    and asks."""
    out = ["", summary]
    if getattr(args, "deploy", False):
        return out + ([""] + _note_lines(placement, C) if placement else [])
    shown = bool(getattr(args, "show_manifest", False) and manifest)
    if shown:
        out += [""] + manifest_block(*manifest, C)
    return out + [""] + next_lines(command, C, manifest_shown=shown, verbose_hint=verbose_hint,
                                   placement=placement)


def recipe_words(recipe, model_id: str) -> str:
    """"Ergo's recipe": the recipe a model is served with, in words (a
    fine-tune's: its base model's, vllm_recipes.page_of)."""
    from .vllm_recipes import page_of
    return f"{page_of(model_id).split('/')[-1]}'s recipe" if recipe is not None else ""


def documented_gpus(recipe) -> str:
    """"H200, H100, B200 and B300": the GPU types a recipe documents layouts for."""
    names = list(dict.fromkeys(re.sub(r"\s+\d+GB$", "", gpu) for gpu in recipe.layouts))
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " and " + names[-1]


def follows_documented_engine(recipe, lay) -> bool:
    """On a GPU type the recipe does not document, the deployed layout
    (layout.Deployed) still runs an engine it documents for another (1 GPU,
    TP8, ...): only the GPU type is new to the recipe."""
    return lay.pp == 1 and any(doc.tp == lay.tp for doc in recipe.layouts.values())


def speculative_words(recipe) -> str:
    from .speculative import SPECULATIVE_FLAG, draft_model
    import json
    if recipe is None or SPECULATIVE_FLAG not in getattr(recipe, "speculative", ()):
        return "speculative decoding"
    draft = draft_model(recipe.speculative)
    if draft:
        return f"speculative decoding with {draft}"
    method = json.loads(recipe.speculative[recipe.speculative.index(SPECULATIVE_FLAG) + 1]).get("method", "")
    return f"speculative decoding ({method})" if method else "speculative decoding"


def print_lines(lines: list[str]) -> None:
    for ln in lines:
        print(ln)
