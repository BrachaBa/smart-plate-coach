"""RAG (nutrition-facts lookup), Web-Search, and Code-Exec (deterministic scoring/delta) tools.

These are the only place numbers get computed in the agent. The LLM decides *which*
food was seen or *which* change to simulate; it never computes a score, calorie count,
or delta itself -- that would mean trusting free-text LLM arithmetic for a numeric
result the spec requires to be precise and reproducible. Every node that needs a
number calls into this module instead.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

NUTRITION_DB_PATH = Path(__file__).resolve().parent / "data" / "nutrition_facts.json"
# Approved writes land in the working directory (next to agent.exe when run there).
HISTORY_PATH = Path("plate_coach_history.json")

# Per-meal reference thresholds used by the scoring formula below. These are general
# per-meal guidance figures, not a personalized medical/caloric prescription -- the
# agent never tailors these to an individual's body/health data.
PROTEIN_TARGET_G = 25.0
SUGAR_LIMIT_G = 25.0
SATFAT_LIMIT_G = 10.0
CARB_LIMIT_G = 75.0

PORTION_MULTIPLIER = {"small": 0.75, "medium": 1.0, "large": 1.4}

_MACRO_FIELDS = (
    "calories_per_100g",
    "protein_g",
    "carbs_g",
    "fat_g",
    "saturated_fat_g",
    "sugar_g",
)

_NEUTRAL_DEFAULT = {
    "calories_per_100g": 150.0,
    "protein_g": 5.0,
    "carbs_g": 15.0,
    "fat_g": 6.0,
    "saturated_fat_g": 2.0,
    "sugar_g": 3.0,
    "veg_score": 0.1,
    "serving_g": 200,
}


_ARTICLES = ("a ", "an ", "the ", "some ", "extra ", "more ")


def normalize_food_name(name: str) -> str:
    """Canonical lookup key: lowercase, articles dropped, spaces/hyphens -> underscores.

    "A Side Salad" -> "side_salad", "french-fries" -> "french_fries".
    """
    key = (name or "").lower().strip()
    for article in _ARTICLES:
        if key.startswith(article):
            key = key[len(article):]
    return "_".join(key.replace("-", " ").split())


@lru_cache(maxsize=1)
def load_nutrition_db(path: Path = NUTRITION_DB_PATH) -> dict:
    """Load the nutrition-facts JSON once per process, keyed by normalized name and alias.

    Multiple keys (name + every alias) point at the same record dict.
    """
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    db = {}
    for record in records:
        db[normalize_food_name(record["name"])] = record
        for alias in record.get("aliases", []):
            db[normalize_food_name(alias)] = record
    return db


def find_food(name: str, extra: dict | None = None) -> dict | None:
    """Exact lookup on the normalized name, also trying the singular form.

    Deliberately no substring matching: "apple_pie" used to match "apple" (the
    fruit) and silently score a pie as fruit. A food that is not in the table is
    reported as unmatched instead of being matched to something it merely contains.

    extra: web-retrieved records for this run ({normalized name: record}, see
    web_records_index). The database wins over them on a shared name.
    """
    db = {**(extra or {}), **load_nutrition_db()}
    key = normalize_food_name(name)
    if key in db:
        return db[key]
    if key.endswith("es") and key[:-2] in db:
        return db[key[:-2]]
    if key.endswith("s") and key[:-1] in db:
        return db[key[:-1]]
    return None


def lookup_nutrition(food_names: list, extra: dict | None = None) -> dict:
    """Resolve a list of food names to nutrition records (the RAG retrieval step).

    Returns {"matched": [{"query": str, **record}], "unmatched": [str, ...]}.
    Unmatched foods get a neutral default profile merged in (flagged via
    "is_default": True) rather than the LLM inventing plausible-looking numbers.
    """
    matched = []
    unmatched = []

    for query in food_names:
        record = find_food(query, extra)
        if record is not None:
            matched.append({"query": query, "is_default": False, **record})
        else:
            unmatched.append(query)
            matched.append({"query": query, "is_default": True, **_NEUTRAL_DEFAULT})

    return {"matched": matched, "unmatched": unmatched}


def aggregate_profile(matched_records: list, portion_size: str = "medium") -> dict:
    """Sum matched nutrition records into one meal-level profile, scaled by portion size.

    veg_score is averaged (it's a 0-1 qualitative proxy, not additive like grams).
    """
    multiplier = PORTION_MULTIPLIER.get(portion_size, 1.0)
    if not matched_records:
        return {field: 0.0 for field in _MACRO_FIELDS} | {"veg_score": 0.0}

    totals = {field: 0.0 for field in _MACRO_FIELDS}
    veg_scores = []
    for record in matched_records:
        serving_scale = record.get("serving_g", 200) / 100.0
        for field in _MACRO_FIELDS:
            totals[field] += record.get(field, 0.0) * serving_scale
        # Drinks carry nutrients (a soda's sugar counts) but are not part of the
        # plate: averaging water's veg_score of 0 in made "add water" lower the score.
        if not record.get("is_drink"):
            veg_scores.append(record.get("veg_score", 0.0))

    for field in _MACRO_FIELDS:
        totals[field] *= multiplier

    totals["calories"] = totals.pop("calories_per_100g")
    totals["veg_score"] = sum(veg_scores) / len(veg_scores) if veg_scores else 0.0
    return totals


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def compute_healthy_score(profile: dict) -> dict:
    """Deterministic weighted Healthy Score (0-100, higher = healthier).

    profile: {"protein_g", "carbs_g", "fat_g", "saturated_fat_g", "sugar_g",
              "veg_score", "calories"} -- as produced by aggregate_profile().

    Weights: protein 0.25, vegetable content 0.20, carb-excess penalty 0.15,
    sugar penalty 0.20, saturated-fat penalty 0.20. Each sub-score is clipped to
    [0, 100] before weighting so no single extreme macro can push the total
    score out of range.
    """
    protein_score = _clip(profile.get("protein_g", 0.0) / PROTEIN_TARGET_G * 100)
    veg_score_pts = _clip(profile.get("veg_score", 0.0) * 100)

    carbs = profile.get("carbs_g", 0.0)
    excess_carbs_ratio = max(0.0, (carbs - CARB_LIMIT_G) / CARB_LIMIT_G)
    carb_score = _clip(100 - excess_carbs_ratio * 100)

    sugar_score = _clip(100 - profile.get("sugar_g", 0.0) / SUGAR_LIMIT_G * 100)
    satfat_score = _clip(100 - profile.get("saturated_fat_g", 0.0) / SATFAT_LIMIT_G * 100)

    score = (
        0.25 * protein_score
        + 0.20 * veg_score_pts
        + 0.15 * carb_score
        + 0.20 * sugar_score
        + 0.20 * satfat_score
    )

    return {
        "score": round(score),
        "breakdown": {
            "protein": round(protein_score),
            "veg": round(veg_score_pts),
            "carbs": round(carb_score),
            "sugar": round(sugar_score),
            "sat_fat": round(satfat_score),
        },
    }


def _profile_summary(profile: dict, score_result: dict) -> dict:
    return {
        "score": score_result["score"],
        "calories": round(profile.get("calories", 0.0), 1),
        "protein_g": round(profile.get("protein_g", 0.0), 1),
        "carbs_g": round(profile.get("carbs_g", 0.0), 1),
        "sugar_g": round(profile.get("sugar_g", 0.0), 1),
        "saturated_fat_g": round(profile.get("saturated_fat_g", 0.0), 1),
    }


def compute_delta(meal_records: list, change: dict, portion_size: str = "medium", extra: dict | None = None) -> dict:
    """Recompute the Healthy Score after a hypothetical "what if" change.

    meal_records: the list of matched nutrition records for the *current* meal
    (i.e. lookup_nutrition(...)["matched"]), not an already-aggregated profile --
    veg_score is a weighted average across components, not a scalar that can be
    incrementally patched, so this recomputes the aggregate from the component
    list before and after applying the change.

    change: {"action": "remove"|"add"|"swap", "food": str, "replacement": str|None}.
    "remove" drops `food` from meal_records. "add" appends `replacement` (or `food`
    if replacement is absent). "swap" drops `food` and appends `replacement`.

    Returns {"before": {...}, "after": {...}, "delta": {...}} where each of
    before/after is {"score": int, "calories": float, "protein_g": float, ...}
    and delta = after - before (signed) for score + every macro field.
    """
    before_profile = aggregate_profile(meal_records, portion_size)
    before_summary = _profile_summary(before_profile, compute_healthy_score(before_profile))

    action = change.get("action")
    food = change.get("food") or ""
    replacement = change.get("replacement")

    after_records = list(meal_records)
    if action in ("remove", "swap") and food:
        after_records = [r for r in after_records if not same_food(food, r)]
    used_default = False
    web_source = None
    if action in ("add", "swap") and replacement:
        added = lookup_nutrition([replacement], extra)["matched"][0]
        used_default = added["is_default"]
        if added.get("source") == "web":
            web_source = added.get("source_url")
        after_records.append(added)

    # A change that leaves no food on the plate (removing the only dish, or
    # swapping it for a drink) has no meaningful score: an empty profile scores
    # 55 from the absence of penalties alone. Callers show no number for it.
    empty_plate = not any(not r.get("is_drink") for r in after_records)

    after_profile = aggregate_profile(after_records, portion_size)
    after_summary = _profile_summary(after_profile, compute_healthy_score(after_profile))

    delta = {key: round(after_summary[key] - before_summary[key], 1) for key in before_summary}

    # used_default: the added food is not in the database, so "after" rests on the
    # neutral default profile -- callers show no projected number in that case.
    return {
        "before": before_summary,
        "after": after_summary,
        "delta": delta,
        "used_default": used_default,
        "web_source": web_source,  # the added food's values came from this web page
        "empty_plate": empty_plate,
    }


def same_food(name: str, record: dict, extra: dict | None = None) -> bool:
    """Does `name` refer to the food in `record`?

    Resolved through the database (aliases and plurals included), so "fries"
    and "hot dogs" match the meal's french_fries / hot_dog records; falls back
    to comparing normalized names for a food that is not in the database.
    """
    found = find_food(name, extra)
    if found is not None and not record.get("is_default"):
        return found["name"] == record.get("name")
    key = normalize_food_name(name)
    return key in (normalize_food_name(record.get("query", "")), normalize_food_name(record.get("name", "")))


def find_foods_in_text(text: str) -> list:
    """Retrieval for free-text questions: every database food (name or alias)
    that appears in the text as whole words, longest match first, so
    "chocolate cake" wins over a bare "cake"-like alias."""
    db = load_nutrition_db()
    normalized = "_" + normalize_food_name(text.replace("?", " ").replace(",", " ").replace(".", " ")) + "_"
    found, taken = [], []
    for key in sorted(db, key=len, reverse=True):
        # also accept plural forms ("donuts" for "donut", "tomatoes" for "tomato")
        for needle in (f"_{key}_", f"_{key}s_", f"_{key}es_"):
            start = normalized.find(needle)
            if start != -1:
                break
        if start == -1:
            continue
        span = (start, start + len(needle))
        if any(a < span[1] and span[0] < b for a, b in taken):
            continue
        taken.append(span)
        name = db[key]["name"]
        if name not in found:
            found.append(name)
    return found


# ------------------------------------------------------------------ Web-Search
#
# Used when a food is not in the nutrition database: search the web, have the
# LLM read the per-100 g values off the results (agent.nodes.web_search_node),
# and accept them only if validate_web_nutrition() finds every number in the
# source text. Backends, the first one that returns results wins:
#   1. Tavily (https://tavily.com), a search API built for agents -- used when
#      TAVILY_API_KEY is set;
#   2. Wikipedia's search API (no key needed) -- food articles carry a
#      "Nutritional value per 100 g" table, read from the article's wikitext.

WEB_TIMEOUT_S = 15
WEB_USER_AGENT = "PlateCoach/1.1 (educational nutrition agent; https://github.com/BrachaBa/smart-plate-coach)"
MAX_SOURCE_CHARS = 2500

# A web food's veg_score, serving size and drink flag come from its category,
# which the LLM classifies -- the numbers themselves are fixed here, in code.
WEB_CATEGORY_DEFAULTS = {
    "vegetable": {"veg_score": 0.9, "serving_g": 150},
    "fruit": {"veg_score": 0.6, "serving_g": 150},
    "legume": {"veg_score": 0.5, "serving_g": 150},
    "grain": {"veg_score": 0.1, "serving_g": 150},
    "protein": {"veg_score": 0.0, "serving_g": 150},
    "dairy": {"veg_score": 0.0, "serving_g": 150},
    "dish": {"veg_score": 0.3, "serving_g": 300},
    "snack": {"veg_score": 0.0, "serving_g": 50},
    "condiment": {"veg_score": 0.0, "serving_g": 15},  # sauces, spreads, oils, dressings
    "sweet": {"veg_score": 0.0, "serving_g": 80},
    "drink": {"veg_score": 0.0, "serving_g": 250, "is_drink": True},
    "other": {"veg_score": 0.1, "serving_g": 150},
}

# {{Nutritional value | ... }} or {{nutritionalvalue|...}}, one level of nested templates allowed.
_NUTRITION_TEMPLATE_RE = re.compile(r"\{\{\s*nutritional\s*value(?:[^{}]|\{\{[^{}]*\}\})*\}\}", re.IGNORECASE)
# A prose paragraph with per-100 g figures ("a 100-gram reference amount provides 166 calories").
_PER_100G_RE = re.compile(r"100[- ]?(?:g\b|gram)", re.IGNORECASE)
_ENERGY_WORD_RE = re.compile(r"calori|kcal|kJ", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_DRY_FORM_RE = re.compile(r"\b(uncooked|dry|dried|raw)\b", re.IGNORECASE)
DRY_SERVING_G = 50  # dry weight of a ~150 g cooked side of a grain or legume


def _web_client():
    # Imported here so the database-only paths never build an HTTP client; the
    # same OS-trust-store client the LLM calls use (see agent.llm).
    from agent.llm import _build_http_client

    return _build_http_client()


def _search_tavily(food: str, max_results: int) -> list:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    with _web_client() as client:
        response = client.post(
            "https://api.tavily.com/search",
            json={"query": f"{food} nutrition facts per 100 g", "max_results": max_results, "search_depth": "basic"},
            headers={"Authorization": f"Bearer {key}"},
            timeout=WEB_TIMEOUT_S,
        )
        response.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:MAX_SOURCE_CHARS]}
        for r in response.json().get("results", [])
        if r.get("content")
    ]


def _search_wikipedia(food: str, max_results: int) -> list:
    api = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": WEB_USER_AGENT}
    results = []
    with _web_client() as client:
        hits = client.get(
            api,
            params={"action": "query", "list": "search", "srsearch": food, "format": "json", "srlimit": max_results},
            headers=headers,
            timeout=WEB_TIMEOUT_S,
        )
        hits.raise_for_status()
        for hit in hits.json().get("query", {}).get("search", [])[:max_results]:
            title = hit["title"]
            page = client.get(
                api,
                params={"action": "parse", "page": title, "prop": "wikitext", "format": "json", "redirects": 1},
                headers=headers,
                timeout=WEB_TIMEOUT_S,
            )
            if page.status_code != 200:
                continue  # one unreachable article (e.g. blocked by a network filter) is not the end of the search
            wikitext = (page.json().get("parse", {}).get("wikitext") or {}).get("*", "")
            content = _wikipedia_nutrition_text(wikitext)
            if not content:
                continue  # an article with no per-100 g figures has no numbers to give
            results.append({
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                "content": content[:MAX_SOURCE_CHARS],
            })
    return results


def _wikipedia_nutrition_text(wikitext: str) -> str:
    """The article's nutrition table, else its first paragraph that gives per-100 g energy."""
    table = _NUTRITION_TEMPLATE_RE.search(wikitext)
    if table:
        return table.group(0)
    for paragraph in wikitext.split("\n\n"):
        if _PER_100G_RE.search(paragraph) and _ENERGY_WORD_RE.search(paragraph):
            return paragraph.strip()
    return ""


WEB_BACKENDS = (("tavily", _search_tavily), ("wikipedia", _search_wikipedia))


def web_search(food: str, max_results: int = 3) -> dict:
    """Search the web for the nutrition facts of `food`. Never raises: a backend that fails is recorded
    in "errors" and the next one is tried.

    Returns {"backend": str | None, "results": [{"title", "url", "content"}], "errors": [str]}.
    """
    errors = []
    for name, backend in WEB_BACKENDS:
        try:
            results = backend(food, max_results)
        except Exception as exc:  # offline, blocked, bad key, changed API: try the next one
            errors.append(f"{name}: {type(exc).__name__}")
            continue
        if results:
            return {"backend": name, "results": results, "errors": errors}
    return {"backend": None, "results": [], "errors": errors}


def _numbers_in(text: str) -> list:
    return [float(n.replace(",", ".")) for n in _NUMBER_RE.findall(text or "")]


def validate_web_nutrition(extracted: dict, source_text: str) -> tuple[dict | None, str]:
    """Code-side check of the LLM's reading of a web page (a data-reliability guardrail).

    Every value must appear in the source text -- a number the LLM made up is
    rejected -- and the per-100 g values must be physically possible. Energy is
    converted from kJ here, in code, when the source gives only kJ. Saturated
    fat and sugar may be missing from a source; they are then filled from the
    neutral default and listed in "estimated_fields".

    Returns (record, "") on success, or (None, reason).
    """
    if not isinstance(extracted, dict) or not extracted.get("found"):
        return None, "no nutrition values in the search results"

    numbers = _numbers_in(source_text)
    values, unsupported = {}, []
    for field in ("energy_kcal", "energy_kj", "protein_g", "carbs_g", "fat_g", "saturated_fat_g", "sugar_g"):
        raw = extracted.get(field)
        if raw is None or isinstance(raw, bool):
            values[field] = None
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            values[field] = None
            continue
        if not any(abs(value - n) <= 0.051 for n in numbers):
            unsupported.append(field)
        values[field] = value
    if unsupported:
        return None, f"value(s) not found in the source: {', '.join(unsupported)}"

    kcal = values["energy_kcal"]
    if kcal is None and values["energy_kj"] is not None:
        kcal = round(values["energy_kj"] / 4.184, 1)
    record = {"calories_per_100g": kcal, "protein_g": values["protein_g"],
              "carbs_g": values["carbs_g"], "fat_g": values["fat_g"]}
    missing = [field for field, value in record.items() if value is None]
    if missing:
        return None, f"the source does not give: {', '.join(missing)}"

    estimated = []
    for field in ("saturated_fat_g", "sugar_g"):
        if values[field] is None:
            record[field] = _NEUTRAL_DEFAULT[field]
            estimated.append(field)
        else:
            record[field] = values[field]

    if not 0 <= record["calories_per_100g"] <= 900:
        return None, "energy per 100 g is out of range"
    if min(record.values()) < 0 or record["protein_g"] + record["carbs_g"] + record["fat_g"] > 101:
        return None, "the macros per 100 g are not physically possible"
    for part, total in (("saturated_fat_g", "fat_g"), ("sugar_g", "carbs_g")):
        if record[part] > record[total] + 0.1:
            if part not in estimated:
                return None, f"{part} exceeds {total}"
            record[part] = record[total]  # a filled-in default can't exceed the real total

    category = extracted.get("category") if extracted.get("category") in WEB_CATEGORY_DEFAULTS else "other"
    record.update(WEB_CATEGORY_DEFAULTS[category])
    record["category"] = category
    record["estimated_fields"] = estimated

    # Which form of the food the values are for, kept only if the source really says it.
    label = extracted.get("source_food")
    source_food = label.strip() if isinstance(label, str) and label.strip().lower() in source_text.lower() else None
    record["source_food"] = source_food
    # Grains and legumes are often listed dry ("Quinoa, uncooked"): values per 100 g
    # dry, while a served side is ~150 g cooked, i.e. ~50 g dry. Serving the dry
    # values at 150 g would triple the meal's calories, so the serving is the dry weight.
    if category in ("grain", "legume") and source_food and _DRY_FORM_RE.search(source_food):
        record["serving_g"] = DRY_SERVING_G
    return record, ""


def web_records_index(web_records: list | None) -> dict:
    """{normalized name: record} -- the `extra` argument of find_food / lookup_nutrition."""
    index = {}
    for record in web_records or []:
        for key in (record.get("query"), record.get("name")):
            if key:
                index[normalize_food_name(key)] = record
    return index


def perform_write(pending_write: dict) -> Path:
    """Execute an approved write (called only from the HITL node, after a yes).

    pending_write: {"target": str, "mode": "append_json" | "text", "content": ...}
    """
    target = Path(pending_write["target"]).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    if pending_write.get("mode") == "append_json":
        entries = []
        if target.exists():
            # Never overwrite a history file we cannot read: a hand-edited file
            # with one bad comma would otherwise lose every saved meal.
            try:
                entries = json.loads(target.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{target} is not valid JSON ({exc}); nothing was written. "
                    "Fix the file or move it away, then save again."
                ) from exc
            if not isinstance(entries, list):
                raise ValueError(f"{target} does not contain a list of meals; nothing was written.")
        entries.append(pending_write["content"])
        target.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        target.write_text(str(pending_write["content"]), encoding="utf-8")
    return target.resolve()
