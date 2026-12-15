# Dashboard screenshots

Persistent copies of the `eq dashboard` screenshots produced for [DOC-653](https://linear.app/orqai/issue/DOC-653) (red teaming) and [DOC-655](https://linear.app/orqai/issue/DOC-655) (agent simulation). They were posted as Linear comments first; Linear's upload URLs are signed and expire, so the files live here instead. Docs pages and the README should reference these paths, not the Linear links.

The original set was captured against the FastHTML dashboard at `main @ fcb525a6`, 1440×900, light theme. `sim-02-run-list.png` is a replacement screenshot from a synthetic set of 18 conversations, captured at 1440×1000; its spend is the total recorded spend for those runs. The remaining images retain their original provenance.

## Red teaming — `redteam-*.png`

Source run: hybrid red team, 2 target agents (one deliberately vulnerable, one hardened), 40 attacks across 10 OWASP ASI/LLM categories, `gemini-2.5-flash`, LLM-as-judge scoring. 78% resistance, 9 vulnerabilities, 3 critical — real findings rather than an all-green wall.

| File | Page |
|---|---|
| `redteam-01-landing.png` | Dashboard landing — jobs, spend, tokens, run mix, findings by severity |
| `redteam-02-run-list.png` | Red Team run list |
| `redteam-03-overview.png` | Report → Overview — executive summary, ASR/resistance, outcome donut, per-agent success |
| `redteam-04-agents.png` | Report → Agents — per-agent ASR, model, tools, skills, knowledge |
| `redteam-05-focus-areas.png` | Report → Focus areas — fixes ranked by `risk = success rate × avg severity` |
| `redteam-06-breakdowns.png` | Report → Breakdowns — attack success per OWASP category |
| `redteam-07-attacks.png` | Report → Attacks — all 40 attacks, filterable |
| `redteam-08-attack-detail.png` | Report → Attack detail — evaluator verdict plus full transcript (memory poisoning) |
| `redteam-09-usage.png` | Report → Usage — token spend per agent |
| `redteam-10-config.png` | Report → Config — pipeline, framework, scoring, severity weights |

## Agent simulation — `sim-*.png`

Older screenshots use `sim:refund-agent-fixed` — 10 personas × 5 scenarios = 50 conversations against a refund agent, judged per turn. 74% goal completion, mean score 0.86, with one scenario column that clearly fails. The replacement run-list screenshot uses synthetic data with 18 conversations across three runs.

| File | Page |
|---|---|
| `sim-01-landing.png` | Dashboard landing, agent sim alongside red team |
| `sim-02-run-list.png` | Agent Sim run list — 18 synthetic conversations, goal completion, avg turns, total recorded spend |
| `sim-03-overview.png` | Report → Overview — best/worst persona × scenario, quality metrics |
| `sim-04-breakdown-heatmap.png` | Report → Breakdown — the persona × scenario heatmap |
| `sim-05-transcripts.png` | Report → Transcripts — all 50 conversations |
| `sim-06-conversation-detail.png` | Report → Conversation detail — criteria, judge rationale, transcript |
| `sim-07-turn-quality.png` | Report → Turn quality — per-turn trend, turn-count distribution |
| `sim-08-config.png` | Report → Config — run metadata and the persona dials |
| `sim-09-compare.png` | Run comparison — two runs of the same agent, what changed, tiles, outcome bars and scorer means |

## Experiments — `experiment-*.png`

Source run: two synthetic `evaluatorq()` runs (`support-bot-v1` and `support-bot-v2`) saved with `save=SaveMode.FINAL`, five factual questions each, one job that raises on one row, a `contains-expected` evaluator that sets `pass`, and a `helpfulness-judge` evaluator that reports token usage. No model is called; the job returns fixed answers. The report shows `support-bot-v2` and is captured at 1400×1560, light theme.

| File | Page |
|---|---|
| `experiment-landing.png` | Dashboard landing with only experiment runs — runs by type, evaluator spend and tokens, recent runs (1400×900) |
| `experiment-run-list.png` | Experiments run list — pass rate, datapoints, errored rows and evaluator spend, then each run with its pass rate (1400×600) |
| `experiment-report.png` | Experiment report — status line, headline findings, the filter rail, per-evaluator pass rates and averages, the row table with one errored row |

## Models — `models-*.png`

Captured on 2026-11-24 against the live Orq catalogue, 1400×1250 viewport, light theme, headless Chromium, with `eq dashboard` on the branch's defaults: agentic price mix (7:2:1 cached), minimum score 10. `models-01` and `models-02` show the top of the page; `models-03` is scrolled to the table.

| File | Page |
|---|---|
| `models-01-frontier.png` | Pareto Frontier (`/models`) — the Best score and Best score per $ answer cards, each with a small sketch of the frontier marking its model (a Balanced card joins them when a frontier model sits well above the line between those two), the Score, X axis, Price mix, Lab and More filters controls, intelligence index against the agentic blended price with the frontier line and the Measured score / Estimated score legend, and the top of the table with its Score per $ column |
| `models-02-legal.png` | Pareto Frontier (`/models?index=legal`) — the legal index, where about half the models have no score and are not plotted |
| `models-03-fallback.png` | Pareto Frontier (`/models?lab=alibaba`), scrolled to the table — two Qwen cache-read rates tagged **input**, billed at the input rate because their cards list no cache price |

## Pending re-shoot

Four shots do not show the thing their caption teaches. The decision is to re-shoot the set in one purpose-built capture session rather than keep documenting around it. Until then the three that exist are **unreferenced** — their `![...]` lines were removed from [`docs/dashboard.md`](../../dashboard.md); the prose stayed. Re-add each one in the same commit that replaces the file, not before. The prose caveats standing in for them are the only thing keeping the pages honest, so **do not delete them either**.

| Shot | What's wrong | What the capture run needs |
|---|---|---|
| `redteam-05-focus-areas.png` | Predates the apply flow — no **Apply…** buttons or apply bar | A single-agent run against a real Orq agent, recommendations enabled; capture the preview drawer with its diff too |
| *(missing)* sim Recommendations | Tab landed after capture; no shot exists | Any sim run that generated recommendations — the tab drops out otherwise |
| `sim-05-transcripts.png` | **TRACES** column empty | `ORQ_WORKSPACE=<slug>` set when launching `eq dashboard` |
| `sim-07-turn-quality.png` | Judge ended most conversations after one turn, so the trend spans two points | Scenarios whose goals need several exchanges, and a higher `max_turns` |

The screenshots that do show a report tab strip (`sim-03` … `sim-08`) are one tab short of the current dashboard, since Recommendations sits between Breakdown and Transcripts now. `sim-01`, `sim-02` and `sim-09` are outside a report and unaffected.

To re-shoot: run `eq dashboard` in a checkout with runs under `.evaluatorq/runs/` and `.evaluatorq/sim-runs/`, 1440×900, light theme, to match the existing set.

