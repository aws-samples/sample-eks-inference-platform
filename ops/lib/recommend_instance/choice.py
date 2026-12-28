"""What new-model recommends: every way to serve the model in the region, the
facts that decide between them, the pick, and the alternatives shown with it.

One process for every model, region and load (until 2026-12-09 a filter for
recipes with their own image, a multi-node fallback used only when no single
node held the model, and the fleet sizing each chose by rules of their own,
and the output showed alternatives for one of them):

1. Candidates (candidates): one node of each instance type that holds the
   model, on the layout its manifest carries (recommend.find_options,
   apply_deployed_layouts), with --users the replicas each needs
   (scaling.compute_scaling); and groups of 2 to 8 nodes (multinode.options)
   whenever a MultiNodeEndpoint can serve the request, not only when no
   single node holds the model.
2. What cannot work is gone before this: it does not fit, the region does not
   offer it, or the recipe marks its GPU unsupported (recipes.drop_unsupported).
   What can work but is hard to use stays and sorts last (blocked): the
   cluster cannot launch it, it has no price in the region, no native kernels
   for the precision, or it is over --max-price.
3. Facts: how close the GPU is to the ones the model's recipe was published
   for (closeness), the speed for one user and at the load, the price, and
   what makes it hard to get (several nodes, a Capacity Block).
4. The pick (choose). A recipe with its own vLLM image ties the model to the
   hardware its kernels were built for (pins_hardware): its own GPUs come
   first, then those with their compute capability, unless the own GPUs cost
   far more (_pins_own_gpus: a model one H100 holds is not put on 8 x H200).
   Then one node before a group, a group that runs the recipe's own
   multi-node layout before one that does not, and the cheapest at a usable
   speed. A recipe on the platform's image keeps the cheapest usable choice;
   closeness is only shown.
5. The alternatives (alternatives): the pick, the cheapest of each closeness,
   the cheapest and the fastest overall, the cheapest group; at most
   ALTERNATIVES rows, by price.

The output never calls a choice tested: a recommendation is an estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .catalog import INSTANCES, region_offers
from .scaling import MAX_FLOOR_PREMIUM
from .throughput import per_user_tok_s

RECIPE_GPU, RECIPE_ARCHITECTURE, OTHER_GPU = 0, 1, 2
# How each closeness reads in the options table.
CLOSENESS_WORDS = {RECIPE_GPU: "recipe's GPU", RECIPE_ARCHITECTURE: "recipe's GPU architecture",
                   OTHER_GPU: "not the recipe's GPU"}
ALTERNATIVES = 5

# A catalog GPU label -> its CUDA compute capability: GPUs with the same one
# run the same kernels (H100 and H200 9.0, B200 and B300 10.0; the RTX PRO
# Blackwell cards are 12.0, not B300's).
_CAPABILITY = {i.gpu: i.compute_capability for i in INSTANCES}


def pins_hardware(recipe) -> bool:
    """Whether the recipe ties the model to its GPUs: its own vLLM image (a
    model-day build whose kernels were built for the GPUs it lists)."""
    return recipe is not None and bool(getattr(recipe, "image", ""))


def recipe_gpus(recipe) -> tuple[str, ...]:
    """The catalog GPU labels the recipe was published for: the site's
    "verified" hardware that EC2 offers (H200, B300, ...)."""
    from .vllm_recipes import HARDWARE_GPU
    if recipe is None:
        return ()
    return tuple(dict.fromkeys(HARDWARE_GPU[h] for h in getattr(recipe, "verified_hardware", ()) if h in HARDWARE_GPU))


def closeness(recipe, gpu: str) -> int | None:
    """RECIPE_GPU: a GPU the recipe was published for. RECIPE_ARCHITECTURE:
    one it renders a command for, or with the compute capability of one of
    those. OTHER_GPU: any other. None without a recipe."""
    if recipe is None:
        return None
    listed = set(recipe_gpus(recipe))
    if gpu in listed:
        return RECIPE_GPU
    near = listed | set(recipe.layouts)
    if gpu in near or _CAPABILITY.get(gpu) in {_CAPABILITY.get(g) for g in near} - {None, ""}:
        return RECIPE_ARCHITECTURE
    return OTHER_GPU


@dataclass(frozen=True)
class Candidate:
    """One way to serve the model: one node (option, with its fleet when
    --users asks for replicas) or a group of nodes (group)."""
    option: object = None        # recommend.Option
    fleet: object = None         # scaling.ScalingRecommendation
    group: object = None         # multinode.MultiNodeOption
    closeness: int | None = None
    one_user: float = 0.0        # tok/s for one user
    at_load: float = 0.0         # tok/s each at the users asked (a fleet: spread over its replicas)
    usable: bool = True          # each user gets the speed floor
    follows_recipe: bool = True  # a group: runs the recipe's own multi-node layout (or it has none)
    recipe_layout: bool = False  # runs a layout the recipe documents (one node: for its GPU; a group: across nodes)
    blocked: tuple = (False, False, False, False)   # cannot launch, no regional price, no native kernels, over --max-price
    layout: str = ""             # "TP4 × DP2", "PP2 × TP8"

    @property
    def instance(self):
        return self.group.instance if self.group is not None else self.option.instance

    @property
    def nodes(self) -> int:
        return self.group.nodes if self.group is not None else 1

    @property
    def replicas(self) -> int:
        return self.fleet.replicas if self.fleet is not None else 1

    @property
    def gpus(self) -> int:
        """GPUs of one replica."""
        return self.group.total_gpus if self.group is not None else self.option.total_gpus

    @property
    def price_usd_h(self) -> float:
        if self.group is not None:
            return self.group.price_usd_h
        return self.fleet.fleet_cost_usd_h if self.fleet is not None else self.option.price_usd_h

    @property
    def hard_to_get(self) -> bool:
        return any(self.blocked) or self.instance.needs_capacity_block

    def key(self) -> tuple:
        """Distinct rows: the same GPU, node count and layout once (the cheapest)."""
        return (self.instance.gpu, self.instance.num_gpus, self.nodes, self.layout)


def useful_groups(groups, opts) -> list:
    """The groups worth a look: per instance type the fewest nodes that hold
    the model (more add cost, not speed), and none of a type one node of
    which holds it (the node serves it faster for less)."""
    single = {o.instance.name for o in opts}
    seen: set[str] = set()
    out = []
    for g in sorted(groups, key=lambda g: (g.instance.name, g.nodes)):
        if g.instance.name not in single and g.instance.name not in seen:
            seen.add(g.instance.name)
            out.append(g)
    return sorted(out, key=lambda g: (g.price_usd_h, g.nodes))


def candidates(model, recipe, opts, fleets, groups, args, prices=None) -> list[Candidate]:
    """Every option and group (useful_groups) as a Candidate. `fleets`: the
    replicas for --users (one per option, scaling.compute_scaling), or None."""
    groups = useful_groups(groups, opts)
    from .multinode import deployed, follows_recipe, group_step, label
    users = max(1, getattr(args, "users", 1))
    floor = getattr(args, "speed_floor", 0.0) or 0.0
    by_option = {id(s.option): s for s in fleets or ()}
    out: list[Candidate] = []
    for o in opts:
        s = by_option.get(id(o))
        if fleets is not None and s is None:
            continue                  # no concurrency at all on it (compute_scaling)
        one = per_user_tok_s(o.single_stream_tok_s, 1, o.step)
        load = s.estimated_tok_s_per_user if s is not None else per_user_tok_s(o.single_stream_tok_s, users, o.step)
        usable = (not s.slo_unmet) if s is not None else (floor <= 0 or load >= floor)
        out.append(Candidate(option=o, fleet=s, closeness=closeness(recipe, o.instance.gpu), one_user=one,
                             at_load=load, usable=usable, layout=o.layout.label if o.total_gpus > 1 else "1 GPU",
                             recipe_layout=o.layout.recipe_layout is not None,
                             blocked=(not o.in_cluster, o.no_regional_price, o.quant_warning is not None,
                                      o.over_price_ceiling)))
    for g in groups:
        step = group_step(g, model, args)
        one, load = per_user_tok_s(0.0, 1, step), per_user_tok_s(0.0, users, step)
        no_price = prices is not None and g.instance.name in prices and prices[g.instance.name] is None
        follows = _follows(model, recipe, g, follows_recipe)
        out.append(Candidate(group=g, closeness=closeness(recipe, g.instance.gpu), one_user=one, at_load=load,
                             usable=floor <= 0 or load >= floor, follows_recipe=follows,
                             recipe_layout=follows and bool(getattr(recipe, "multi_node_strategies", ())),
                             layout=label(deployed(g, model, args)),
                             blocked=(False, no_price, False, g.price_usd_h > getattr(args, "max_price", math.inf))))
    return out


def _follows(model, recipe, group, follows_recipe) -> bool:
    """A group runs the recipe's own multi-node layout, or the recipe has none
    to follow (then every group is alike)."""
    if recipe is None or not getattr(recipe, "multi_node_strategies", ()):
        return True
    return follows_recipe(model, group)


def _rank(c: Candidate, pins: bool, own_first: bool = True) -> tuple:
    """A pinning recipe: its own GPUs first, then those with their compute
    capability (the same kernels), then the rest. `own_first` False: the first
    two alike (see _pins_own_gpus)."""
    if not pins or c.closeness is None:
        return (*c.blocked, 0)
    level = c.closeness if own_first or c.closeness != RECIPE_GPU else RECIPE_ARCHITECTURE
    return (*c.blocked, level)


def _pins_own_gpus(cands: list[Candidate]) -> bool:
    """Whether the recipe's own GPUs keep first place: yes, unless the cheapest
    of them that is usable costs more than MAX_FLOOR_PREMIUM times a usable
    one with their compute capability. EC2 sells H200 only as 8 GPUs: ZAYA1.5-8B
    and NemoChonk-Nano, which one H100 holds, were put on 8 x H200 ($63/h
    against $6.88/h; until 2026-12-19)."""
    def cheapest(level):
        return min((c.price_usd_h for c in cands if c.closeness == level and c.usable and not any(c.blocked)),
                   default=None)
    own, near = cheapest(RECIPE_GPU), cheapest(RECIPE_ARCHITECTURE)
    return own is None or near is None or own <= near * MAX_FLOOR_PREMIUM


def choose(cands: list[Candidate], *, pins: bool) -> Candidate | None:
    """The recommendation: among the candidates nothing blocks (else all) and,
    when the recipe pins the hardware, the closest to it; one node at a
    usable speed, the cheapest unless that costs more than MAX_FLOOR_PREMIUM
    times the cheapest node; else a group at a usable speed (one following
    the recipe's multi-node layout first), the cheapest; else the cheapest."""
    if not cands:
        return None
    own_first = _pins_own_gpus(cands)
    best = min(_rank(c, pins, own_first) for c in cands)
    pool = sorted((c for c in cands if _rank(c, pins, own_first) == best), key=lambda c: (c.price_usd_h, c.gpus))
    nodes = [c for c in pool if c.group is None]
    groups = sorted((c for c in pool if c.group is not None), key=lambda c: (not c.follows_recipe, c.price_usd_h))
    usable = [c for c in nodes if c.usable]
    if usable:
        return usable[0] if usable[0].price_usd_h <= nodes[0].price_usd_h * MAX_FLOOR_PREMIUM else nodes[0]
    usable_groups = [c for c in groups if c.usable]
    if usable_groups:
        return usable_groups[0]
    return nodes[0] if nodes else groups[0]


def alternatives(cands: list[Candidate], pick: Candidate, *, pins: bool, limit: int = ALTERNATIVES,
                 everything: bool = False, over_price: bool = False) -> list[Candidate]:
    """The rows of the options table, by price: the pick; when the recipe pins
    the hardware, the pick of each closeness and the fastest on the recipe's
    GPUs; the cheapest and the fastest; the cheapest group; then, cheapest
    first, each one faster than every cheaper row. A row another row beats on
    both price and speed is left out (not the pick, nor a closeness's).
    `everything` (--verbose): every distinct one, blocked ones included, up
    to `limit`; `over_price` (a --max-price was set): those above it too."""
    distinct: list[Candidate] = []
    seen = {pick.key()}
    for c in sorted(cands, key=lambda c: (_rank(c, pins), c.price_usd_h)):
        if c.key() not in seen:
            seen.add(c.key())
            distinct.append(c)
    if everything:
        return sorted([pick, *distinct][:limit], key=lambda c: c.price_usd_h)
    everyone = [pick, *(c for c in distinct if not any(c.blocked[:3]) and (over_price or not c.blocked[3]))]
    rows, kept = [pick], {id(pick)}

    def add(c, keep: bool = False):
        if c is not None and c not in rows and len(rows) < limit:
            rows.append(c)
        if c is not None and keep:
            kept.add(id(c))

    def fastest(group):
        return max(group, key=lambda c: (c.at_load, -c.price_usd_h), default=None)

    if pins:
        for level in (RECIPE_GPU, RECIPE_ARCHITECTURE, OTHER_GPU):
            add(choose([c for c in everyone if c.closeness == level], pins=False), keep=True)
        add(fastest([c for c in everyone if c.closeness == RECIPE_GPU]), keep=True)
    add(min(everyone, key=lambda c: c.price_usd_h))
    add(fastest(everyone))
    add(min((c for c in everyone if c.group is not None and c.usable), key=lambda c: c.price_usd_h, default=None))
    for c in sorted(everyone, key=lambda c: c.price_usd_h):
        if c.at_load > max((r.at_load for r in rows if r.price_usd_h <= c.price_usd_h), default=0.0):
            add(c)

    def beaten(c) -> bool:
        return any(r is not c and r.price_usd_h <= c.price_usd_h and r.at_load >= c.at_load
                   and (r.price_usd_h < c.price_usd_h or r.at_load > c.at_load) for r in rows)
    return sorted((c for c in rows if id(c) in kept or not beaten(c)), key=lambda c: c.price_usd_h)


def recipe_gpu_warning(model, recipe, pick: Candidate, region: str, manifest_gpus: tuple[str, ...] = ()) -> str:
    """When the recipe pins the hardware and the pick is not one of its GPUs:
    which GPUs the recipe lists, whether the region offers them (another
    region may: availability varies; no region is named), and how close the
    pick is. When a recipe GPU is among the manifest's GPU types
    (gpu_list.py), the pick is there because it costs less: said so."""
    if not pins_hardware(recipe) or pick.closeness in (None, RECIPE_GPU):
        return ""
    listed = recipe_gpus(recipe) or tuple(recipe.layouts)
    if not listed:
        return ""
    names = _and([g.split()[0] for g in listed])
    from .recipes import gpu_name
    also = [g.split()[0] for g in listed if gpu_name(g) in manifest_gpus]
    if also:
        gpu = pick.instance.gpu.split()[0]
        return (f"{gpu} costs less here than the recipe's {_and(also)} and runs the same manifest: Karpenter "
                f"launches it first. Its settings are the recipe's, not tuned for {gpu}.")
    if any(region_offers(i) for i in INSTANCES if i.gpu in listed):
        where = "none of them fits here as asked"
    else:
        where = (f"{region} offers {'neither' if len(listed) == 2 else 'none of them'} (availability varies by "
                 f"region: try another)")
    gpu = pick.instance.gpu.split()[0]
    same = [g.split()[0] for g in listed if _CAPABILITY.get(g) == _CAPABILITY.get(pick.instance.gpu)]
    how = (f"{gpu} has the same GPU architecture as the recipe's {same[0]}" if same
           else f"{gpu} is not a GPU the recipe was written for")
    from .vllm_recipes import page_of
    return (f"{page_of(model.model_id).split('/')[-1]}'s recipe was published for {names}; {where}. {how}: its settings "
            f"may need changes on this GPU.")


def group_warning(pick: Candidate) -> str:
    """A group's nodes must all launch at once."""
    if pick.group is None or pick.instance.needs_capacity_block:
        return ""
    name = pick.instance.name
    which = f"both {name} nodes" if pick.nodes == 2 else f"all {pick.nodes} {name} nodes"
    return (f"{which} must launch at once; if EC2 cannot supply them on demand, reserve them "
            f"(./platformctl capacity {name} --count {pick.nodes}).")


def as_json(rows: list[Candidate], pick: Candidate, pins: bool) -> list[dict]:
    """The options table's rows for --json."""
    out = []
    for c in rows:
        out.append({
            "instance":        c.instance.name,
            "nodes":           c.nodes,
            "replicas":        c.replicas,
            "gpus_per_node":   c.instance.num_gpus,
            "layout":          c.layout,
            "tok_s_one_user":  round(c.one_user, 1),
            "tok_s_per_user":  round(c.at_load, 1),
            "price_usd_h":     round(c.price_usd_h, 4),
            "recipe_gpu":      {RECIPE_GPU: "recipe_gpu", RECIPE_ARCHITECTURE: "recipe_gpu_architecture",
                                OTHER_GPU: "other_gpu"}.get(c.closeness),
            "recipe_layout":   c.recipe_layout,
            "usable":          c.usable,
            "hard_to_get":     c.hard_to_get,
            "recommended":     c is pick,
        })
    return out


def _and(words) -> str:
    words = list(words)
    return " and ".join(words) if len(words) < 3 else ", ".join(words[:-1]) + " and " + words[-1]
