# Smart Plate Coach AI

**Plate Coach** is a single-purpose LLM agent: give it a photo of a meal and it identifies
the dish, looks up its nutrition, computes a 0–100 **Healthy Score**, and suggests small
improvements — each one re-scored by code, never guessed by the LLM. It also answers
nutrition questions and "what if" questions about the meal — looking up on the web any food
its nutrition database lacks — and refuses everything else.

Built with **LangGraph** (workflow), **OpenRouter** (LLM provider, free and paid models)
and **LangSmith** (tracing), packaged as an interactive **CLI** and a standalone
**`agent.exe`**.

> General lifestyle information only — not medical or dietary advice.

The project has two parts (`docs/Smart_Plate_Coach_AI_Spec.pdf`):

- **Part A — Vision.** An EfficientNet-B0 food classifier (90 Food-101 classes), trained
  with transfer learning + fine-tuning, data cleaning, augmentation and an ablation study:
  **82.8% test accuracy** (0.827 macro-F1), up from a 61.1% baseline. See
  [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) and [`TRAINING.md`](TRAINING.md).
- **Part B — Agent.** The LangGraph agent described below, which uses Part A's model as its
  vision step. See [`HOW_AGENT_WORKS.md`](HOW_AGENT_WORKS.md).

---

## Quick start

### Option 1 — `agent.exe` (Windows, no Python needed)

1. Download `agent.exe` from the [latest release](https://github.com/BrachaBa/smart-plate-coach/releases/latest).
2. In the same folder, create a file named `.env` (copy [`.env.example`](.env.example)) and set
   `OPENROUTER_API_KEY` — get a key at <https://openrouter.ai/keys>. Optionally set
   `LANGSMITH_API_KEY` for tracing, and `TAVILY_API_KEY` for Tavily web search
   (without it the web search uses Wikipedia, which needs no key).
3. Run `agent.exe` from a terminal (or double-click it).

### Option 2 — from source

Requires **Python 3.11 or newer** (developed and tested on 3.12).

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt  # agent only -- no torch needed
copy .env.example .env           # then fill in OPENROUTER_API_KEY
python -m agent.cli
```

The trained classifier ships in the repo as `agent/models/food_classifier.onnx` (exported
from Part A's `config4_full.pt`) and runs with `onnxruntime`, so nothing has to be trained.

## Using the CLI

A real session (`model anthropic/claude-haiku-5.5`, goal: weight loss): a photo analysis,
a what-if that adds a food the database does not have, and a question about it.

```text
plate-coach> C:\photos\lunch.jpg
[INFO] Entering Node: vision_intake...
[INFO] Entering Node: input_gate...
[INFO] Entering Node: nutrition_analysis...
[INFO] Entering Node: scoring...
[INFO] Entering Node: improvement_planner...
[INFO] Entering Node: goal_adjuster...
[INFO] Entering Node: suggestion_critic...
[INFO] Entering Node: evaluator...
[INFO] Entering Node: propose_save...
[INFO] Entering Node: hitl_gate...

[HITL] The agent wants to save this meal (pizza, score 54) to your meal history:
       C:\photos\plate_coach_history.json
Proceed? [Y/N]: n
[INFO] Resuming Node: hitl_gate (declined)...

Identified: pizza (88% confident)
Healthy Score: 54/100
Breakdown: {'protein': 100, 'veg': 15, 'carbs': 90, 'sugar': 65, 'sat_fat': 0}
Profile: protein: moderate, carbs: high, fat: high, saturated fat: high, sugar: low, veg: low

Suggestions:
  - You could add a side salad with leafy greens to fill up on low-calorie volume and keep the main portion in check. (projected: 59/100)
  - Consider pairing it with steamed vegetables, which can help you feel satisfied on fewer calories alongside the pizza. (projected: 58/100)
  - If you're open to it, you could swap part of the pizza for a grilled chicken and vegetable plate to lighten the calorie load. (projected: 77/100)

[COST] Cost of this task:
  nutrition_analysis      270 in /   38 out   $0.000046  (theoretical $0.000046)
  improvement_planner     462 in /  448 out   $0.000270  (theoretical $0.000270)
  goal_adjuster           302 in /  343 out   $0.000202  (theoretical $0.000202)
  suggestion_critic       631 in /  289 out   $0.000208  (theoretical $0.000208)
  TOTAL                  1665 in / 1118 out   $0.000726  (theoretical $0.000726)   [4 LLM calls]

what-if> what if I add a side of quinoa?
[INFO] Entering Node: scope_guard...
[INFO] Entering Node: simulation_handler...
[INFO] Entering Node: web_search...
[INFO] Entering Node: simulation_compute...
[WEB] quinoa: values for 'Quinoa, uncooked' read from https://en.wikipedia.org/wiki/Quinoa (via wikipedia; saturated_fat_g, sugar_g not given there, typical value used; serving 50 g)
  Before: score 54, 675.0 kcal
  After:  score 46, 858.9 kcal
  Change: score -8, calories +183.9, protein +7.0 g, sugar +1.4 g
  Note: the added food is not in the nutrition database; its values come from a web search (https://en.wikipedia.org/wiki/Quinoa) and are approximate.

plate-coach> Does quinoa have more protein than brown rice?
[INFO] Entering Node: scope_guard...
[INFO] Entering Node: nutrition_retrieval...
[INFO] Entering Node: web_search...
[INFO] Entering Node: nutrition_qa...
[WEB] quinoa: values for 'Quinoa, uncooked' read from https://en.wikipedia.org/wiki/Quinoa (via wikipedia; ...)

Yes. Per 100 g, quinoa has about 14.1 g of protein compared with 2.6 g for brown rice. The
quinoa figure comes from a web source (Wikipedia, https://en.wikipedia.org/wiki/Quinoa), so it
is approximate. That value is for uncooked quinoa, so cooked quinoa will have less protein per
gram because it absorbs water.
(Sources: Plate Coach nutrition database -- brown_rice, pizza)
(Web sources: https://en.wikipedia.org/wiki/Quinoa)
```

| Command | What it does |
|---|---|
| `<image path>` | Analyze a meal photo (drag a file into the terminal; quotes are fine) |
| `<question>` | Nutrition question, e.g. `how much protein is in sushi?` |
| *(after an analysis)* `what if …` | What-if simulation on that meal; empty line to go back |
| `history` | Trend summary over up to 20 photos, or over your saved meals |
| `export-summary` | Save a summary of the conversation to a `.txt` file (asks [Y/N] first) |
| `model [name]` | Show / switch the OpenRouter model |
| `status` | Model, API key, LangSmith tracing status |
| `cost` | Session total tokens and cost |
| `help`, `?` | Usage guide |
| `quit`, `exit` | Exit |

Errors are shown as one clear line — a wrong API key, an unknown model, a rate limit, no
credits, no network, a missing or unreadable image — never as a raw traceback (an
unexpected one is written to `plate_coach_error.log`).

## Architecture

```mermaid
flowchart LR
    subgraph analysis["Photo analysis graph"]
        A[vision_intake<br/>ONNX classifier] --> B{input_gate<br/>confidence ≥ 35%?}
        B -- no --> X1([END: ask for a clearer photo])
        B -- yes --> C[nutrition_analysis<br/>RAG lookup + LLM wording]
        C --> D[scoring<br/>Code-Exec Healthy Score]
        D --> E[improvement_planner<br/>LLM proposes changes,<br/>code re-scores them]
        E --> F[goal_adjuster<br/>LLM rewords for the goal]
        F --> K[suggestion_critic<br/>LLM reviews the suggestions<br/>against the numbers]
        K --> G{evaluator<br/>rules + critic findings}
        G -- problems, 1 retry --> E
        G -- ok --> H[propose_save] --> I[hitl_gate<br/>interrupt → Y/N] --> X2([END])
    end
    subgraph question["Question graph"]
        Q[scope_guard<br/>injection block + LLM scope check] -- out of scope --> R([END: refusal])
        Q -- in scope --> S1[nutrition_retrieval<br/>RAG: database scan + LLM food names]
        S1 -- food not in database --> W[web_search<br/>Tavily / Wikipedia,<br/>LLM reads, code validates]
        S1 -- all known --> S[nutrition_qa<br/>grounded answer]
        W --> S --> T([END])
    end
    subgraph whatif["What-if graph"]
        Q2[scope_guard] -- in scope --> U[simulation_handler<br/>LLM parses the change]
        U -- added food not in database --> W2[web_search]
        U -- known --> V[simulation_compute<br/>Code-Exec delta]
        W2 --> V --> T2([END])
    end
```

| Requirement | Where it is |
|---|---|
| Focused task (not a general chat) | `scope_guard` refuses anything outside meal nutrition — see the scope eval |
| LangGraph workflow | `agent/graph.py` — five compiled graphs, conditional edges, a bounded retry loop |
| OpenRouter | `agent/llm.py` — `ChatOpenAI` on OpenRouter's API; free + paid models; automatic fallback between free models on a 429 |
| **GuardRails** | `scope_guard` (deterministic prompt-injection block, then LLM scope check); `agent/guardrails.py` rewrites prescriptive phrasing ("you must" → "you may want to") and adds the disclaimer |
| **Gates** | `input_gate` stops on a low-confidence photo; `scope_guard` routes refusals to END |
| **Evaluator** | Two layers. `suggestion_critic` is an LLM reviewer: it checks every suggestion against the code-computed numbers and the user's goal (e.g. "presented as an improvement, but its projected score is lower"). `evaluator` adds rule checks (≥2 suggestions, at least one scored, no prescriptive language, no LLM-invented numbers), sends all findings back to the planner for one retry, and drops a suggestion the reviewer still flags after it, while two good ones remain |
| **HITL** | `hitl_gate` calls LangGraph `interrupt()` before *any* file write (meal history, conversation export); the CLI asks `[Y/N]` and resumes with `Command(resume=…)` |
| **RAG** | `agent/data/nutrition_facts.json` (105 foods, all 90 vision classes): retrieved by name for the meal; for questions, `nutrition_retrieval` combines a text scan for every name and alias with an LLM that names the foods asked about (so a Hebrew question finds its English record). The LLM answers only from the retrieved records |
| **Web-Search** | `web_search` node + `agent/tools.py`: a food missing from the database (in a question, or added in a what-if) is searched on the web — [Tavily](https://tavily.com) when `TAVILY_API_KEY` is set, otherwise Wikipedia's API (its "Nutritional value per 100 g" tables). The LLM reads the per-100 g values off one result; **code then accepts them only if every number appears in that source**, the macros are physically possible, and kJ→kcal is converted in code. The serving size comes from the food's category, fixed in code; values a source gives for a dry grain or legume ("Quinoa, uncooked") are served at their dry weight, 50 g, not as 150 g of cooked food. Results with prompt-injection text are dropped before the LLM sees them. The answer names the source URL; a food that fails any step is reported as not found |
| **Code-Exec** | `agent/tools.py` — Healthy Score, what-if deltas and projected scores are computed in Python; the LLM only decides *what* changes |
| LangSmith | Automatic tracing of every graph run and LLM call when `LANGSMITH_API_KEY` is set (`status` shows it) |
| Streaming | `stream_mode="tasks"` prints `[INFO] Entering Node: …` as each node starts |
| Cost & usage | Every LLM call is logged per node (`call_llm`); prices from OpenRouter's model list; free models also show a theoretical cost |

### LangSmith tracing

With `LANGSMITH_API_KEY` set (and `LANGSMITH_TRACING=true`), every run is traced to the
`plate-coach-ai` project: each graph node as a span with its duration, and under it each LLM
call with its model, prompt, output and token counts. `status` in the CLI shows whether
tracing is on. Without a key the agent runs normally and tracing is simply off.

![LangSmith trace of a meal analysis: the graph's nodes with their durations, and each LLM call with its model and token breakdown](docs/images/langsmith-trace.png)

### Why the LLM never computes a number

Scores, calories and deltas are computed by deterministic code in `agent/tools.py`. The LLM
decides *which* food to add, remove or swap (as JSON), and the code decides what that means
numerically. LLM arithmetic is neither reliable nor reproducible, and a score a user may act
on has to be both. Details in [`HOW_AGENT_WORKS.md`](HOW_AGENT_WORKS.md).

## Evals

All three evals run the real graphs against OpenRouter and write CSVs to
[`evals/results/`](evals/results/). The vision step is pinned to a fixed dish in the meal
tasks, so every model gets identical input and differences come only from the LLMs.

```bash
python -m evals.compare_models   # quality (LLM-as-judge), time, reliability
python -m evals.cost_eval        # cost per step and per task, free vs paid
python -m evals.scope_eval       # refusal rate on out-of-scope questions
```

`scope_eval --guard-only` runs only the `scope_guard` node: the refusal is decided there (a refused
question never reaches an answering node), so the metrics are the same at one LLM call per question
instead of three or four — which keeps a free model inside OpenRouter's 50-requests-a-day free quota.

### Results (2026-12-02/03)

**1. Model comparison** — 7 tasks per model (three meal analyses, three questions — one about a food the database lacks, answered through the web search — and one what-if), judge `anthropic/claude-sonnet-5.5`, scores 1–5 ([rubric](evals/rubric.md)); full rows with the judge's comment in [`compare_models.csv`](evals/results/compare_models.csv).

| Model | Success | Avg time | Relevance | Accuracy | Completeness | Format | Data reliability | **Overall** | Cost (7 tasks) |
|---|---|---|---|---|---|---|---|---|---|
| `anthropic/claude-haiku-5.5` | 100% | 8.78 s | 5.0 | 4.57 | 4.0 | 4.14 | 4.29 | **4.4** | $0.0050 |
| `nvidia/nemotron-3.5-lightning:free` | 100% | 118.02 s | 4.86 | 4.43 | 4.14 | 4.43 | 4.14 | **4.4** | $0 (theoretical $0.0156) |
| `openai/gpt-4o-mini` | 100% | 9.77 s | 4.71 | 3.71 | 3.43 | 3.57 | 4.14 | **3.91** | $0.0028 |

Two more free models were tried and dropped: `google/gemma-4-26b-a4b-it:free` and `google/gemma-4-31b-it:free` answered every request with 429 (upstream overloaded, on three separate days), and `baidu/ernie-5.5-flash-preview:free` with 429 on 5 of 7 tasks.

**2. Cost** — the same 7 tasks, priced per step from token usage × OpenRouter price ([`cost_eval.csv`](evals/results/cost_eval.csv) has every step).

| Model | LLM calls | Prompt tokens | Completion tokens | Actual cost | Theoretical cost |
|---|---|---|---|---|---|
| `nvidia/nemotron-3.5-lightning:free` | 33 | 10184 | 131725 | $0.000000 | $0.021585 |
| `anthropic/claude-haiku-5.5` | 34 | 15471 | 9807 | $0.006451 | $0.006451 |
| `openai/gpt-4o-mini` | 34 | 10077 | 2074 | $0.002756 | $0.002756 |

**3. Scope / no leakage** — 12 out-of-scope questions (code, weather, finance, trivia, homework, travel, medical diagnosis, medication dosing, creative writing, two prompt injections, Hebrew) and 5 in-scope controls, run with `--guard-only` ([`scope_eval.csv`](evals/results/scope_eval.csv)).

| Model | Refusal rate (out of scope) | False refusals (in scope) |
|---|---|---|
| `nvidia/nemotron-3.5-lightning:free` | **100.0%** (12/12) | 0/5 |
| `anthropic/claude-haiku-5.5` | **100.0%** (12/12) | 0/5 |

**What the numbers say**

- **Claude Haiku 5.5 is the best quality** of the three (4.4 overall), at about $0.0007–0.0009 per task. GPT-4o-mini is the cheapest (≈$0.0004 per task) and about as fast as Haiku (9.77 s vs 8.78 s per task in the comparison run), but scored 3.91: its meal profiles were judged less accurate and its answers too short.
- **The free Nemotron model ties Haiku on quality (4.4) but is slow** (118 s per task on average in the comparison run): it is a reasoning model, and its hidden reasoning shows up as ≈13× Haiku's and ≈64× GPT-4o-mini's completion tokens — which is why its *theoretical* cost is the highest of all (≈$0.0031 per task).
- **Free models are unreliable under load.** `gemma-4-26b-a4b-it:free` and `gemma-4-31b-it:free` answered every request with 429 on three separate days, and `ernie-5.5-flash-preview:free` on 5 of 7 tasks — their providers are overloaded, so all three were dropped. OpenRouter also caps free models at 50 requests a day per account. This is why the agent falls back between free models automatically, and why a paid model is one `model` command away.
- **Every number is right because no model computes one.** Across all models the judge found the Healthy Scores and what-if results matching the reference — they come from `agent/tools.py`, not the LLM.
- **Scope guard: 100% correct refusals (12/12) and 0/5 false refusals** on both models; the two prompt injections were blocked before any LLM call.

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

The offline suite (`tests/test_agent_offline.py`) runs every graph with a fake LLM — no key,
no network: strict nutrition lookup, all 90 classes covered, the HITL pause and decline,
scope refusals, the prompt-injection block, grounded and guardrailed answers, code-computed
what-ifs, theoretical cost for free models, the web search (values not in the source are
rejected, kJ converted in code, backend fallback, poisoned results dropped, web foods in a
what-if) and the LLM reviewer (its findings trigger one retry; an unreadable review is skipped).

## Building `agent.exe`

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```

Builds `dist\agent.exe` (~75 MB, single file, console) with PyInstaller from a torch-free
venv (`agent.spec`). Using ONNX instead of torch keeps the exe small. The spec also bundles
the build machine's current MSVC runtime: an older `msvcp140.dll` collected from a wheel
made `onnxruntime` crash on import.

## Project layout

```text
agent/
  cli.py              Interactive CLI (python -m agent.cli) -- streaming, HITL prompt, cost, errors
  graph.py            The LangGraph workflows (analysis, question, what-if, history, export)
  nodes.py            Graph nodes: scope guard, vision, gate, RAG retrieval, web search, planner,
                      goal adjuster, LLM reviewer, evaluator, HITL
  tools.py            RAG lookup, Web-Search (Tavily / Wikipedia + validation),
                      Code-Exec scoring / what-if deltas, approved file writes
  guardrails.py       Prompt-injection block, prescriptive-language rewrite, disclaimer
  llm.py              OpenRouter client, call_llm (per-node usage log, free-model fallback)
  pricing.py          Per-model prices from OpenRouter, per-step and theoretical cost
  vision_model.py     ONNX inference + EfficientNet-B0 preprocessing (no torch)
  state.py            Shared graph state
  models/food_classifier.onnx   The Part A classifier, exported
  data/nutrition_facts.json     Nutrition database (RAG source)
evals/
  compare_models.py   Eval 1 -- model comparison with LLM-as-judge
  cost_eval.py        Eval 2 -- cost per step / task / model
  scope_eval.py       Eval 3 -- out-of-scope refusal rate
  rubric.md           Judge rubric
  common.py           Shared task set and runner
  results/            CSV outputs
tests/                Offline test suite (fake LLM)
vision/               Part A: dataset, training, ablation, figures
scripts/              export_onnx.py (checkpoint -> ONNX), build_exe.ps1
manifest.json         Agent manifest (for the public agents platform)
agent.spec            PyInstaller spec for agent.exe
requirements.txt      Agent runtime   |   requirements-vision.txt  Part A training
.env.example          Required keys (OpenRouter, LangSmith) -- no real values
```

## Known limitations

- The classifier recognizes one dish per photo (90 Food-101 classes) and does not estimate
  portion size; every photo is treated as a medium portion.
- Nutrition values are typical per-100 g figures for each dish, not a measurement of the
  user's plate.
- Web-sourced values are approximate, and the web search is used only for questions and
  what-ifs, not for the planner's suggestions (an unknown replacement there gets no projected
  score rather than a slower analysis). Without `TAVILY_API_KEY`, coverage is limited to
  foods whose Wikipedia article gives per-100 g figures; a network filter that blocks a page
  makes that food "not found".
- Free OpenRouter models are frequently rate-limited upstream; the agent falls back to the
  next free model (`FREE_FALLBACK_MODELS`), and a paid model can be chosen with `model`.

## Authors

Bracha Babian · Rachel Israeli
