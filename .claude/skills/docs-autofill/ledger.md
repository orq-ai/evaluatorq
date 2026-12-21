# docs-autofill ledger

One row per attempt. The routine's only memory — read from `main` and from every unmerged `docs/autofill-*` branch, so a gap whose PR was rejected is never re-attempted. Never delete a row; a row removed is a gap that comes back.

Outcomes: `prepared` (work committed, PR not yet created) · `opened` · `blocked` (3 rounds, persona still stuck) · `skipped-no-key` · `skipped-code-defect` (the page could not be written honestly around a code/docs inconsistency — see the Slack message for that run) · `follow-up` or `follow-up BACK-1234` (a gap an earlier run saw and left for later, with the Linear ticket filed for it when there is one). Its matrix cell ends in ` [remainder]`. A `[remainder]` string whose every row is `follow-up` is **eligible**; the run that picks it writes an ordinary row for the same string, which takes it off the table again.

| date | matrix cell | branch | outcome |
|---|---|---|---|
| 2026-08-23 | `entry point (red_team()) × data source (replay)` | docs/autofill-redteam-replay | opened |
| 2026-08-24 | `tier 1: env var (ORQ_OTEL_MAX_QUEUE_SIZE, ORQ_OTEL_MAX_BATCH_SIZE, ORQ_OTEL_SCHEDULE_DELAY_MS, ORQ_OTEL_FLUSH_TIMEOUT_MS)` | docs/autofill-otel-batching | opened |
| 2026-08-31 | `entry point (wrap_simulation_agent()) × surface (Python API)` | docs/autofill-wrap-simulation-agent | opened |
| 2026-09-07 | `entry point (red_team()) × target kind (CallableTarget)` | docs/autofill-callable-target | opened |
| 2026-09-14 | `tier 1: env var contract (empty/invalid/out-of-range handling shared by ORQ_DISABLE_TRACING, the four ORQ_OTEL_*, EVALUATORQ_CAPTURE_MESSAGE_CONTENT, EVALUATORQ_PROPAGATE_TRACE_CONTEXT, EVALUATORQ_CATALOGUE_TIMEOUT_S, EVALUATORQ_LLM_TIMEOUT_S, EVALUATORQ_LLM_MAX_TOKENS)` | docs/autofill-env-var-contract | opened |
| 2026-09-28 | `entry point (simulate() / red_team()) × target kind (VercelAISdkTarget)` | docs/autofill-vercel-ai-sdk-target | opened |
| 2026-10-05 | `entry point (fetch_traces()) × surface (Python API)` | docs/autofill-fetch-traces | opened |
| 2026-10-12 | `entry point (run_classify()) × surface (Python API)` | docs/autofill-run-classify | opened |
| 2026-10-19 | `tier 1: CLI flags + config fields (eq insights --max-clusters, --max-subclusters, --outlier-zscore; insights() max_clusters, max_subclusters, outlier_zscore)` | docs/autofill-insights-clustering | opened |
| 2026-10-26 | `tier 1: CLI flags (eq sim from-traces --generate-first-message/--replay-first-message, --redact-pii/--no-redact-pii, --max-summaries)` | docs/autofill-from-traces-flags | opened |
| 2026-11-02 | `tier 1: evaluatorq() per-row completion callback (on_datapoint_complete, DataPointComplete)` | docs/autofill-datapoint-complete-callback | opened |
| 2026-11-09 | `entry point (red_team()) × data source (local attack dataset file)` | docs/autofill-redteam-dataset-file | opened |
| 2026-11-16 | `tier 1: CLI flag + config field (eq insights --parallelism; insights() parallelism)` | docs/autofill-insights-parallelism | opened |
| 2026-11-16 | `tier 1: insights() config fields (coding_labels, run_name, runs_dir) [remainder]` | docs/autofill-insights-parallelism | follow-up BACK-2425 |
| 2026-12-07 | `tier 1: insights --label / LabelSpec score kind, noul_threshold, saved label values` | docs/autofill-insights-label-kinds | opened |
| 2026-12-07 | `tier 1: built-in Insights label presets (sentiment, customer_satisfaction, made_errors, user_frustration) kind and scale [remainder]` | docs/autofill-insights-label-kinds | follow-up BACK-2492 |
| 2026-12-07 | `entry point (insights()) × surface (Python API) for reading label answers back [remainder]` | docs/autofill-insights-label-kinds | follow-up BACK-2493 |
| 2026-12-14 | `tier 1: Persona / Scenario behaviour fields (emotional_arc, cultural_context, starting_emotion, conversation_strategy, input_format)` | docs/autofill-simulation-behaviour | opened |
| 2026-12-15 | `tier 1: built-in Insights label presets (sentiment, customer_satisfaction, made_errors, user_frustration) kind and scale [remainder]` | docs/autofill-insights-label-kinds | opened |
| 2026-12-15 | `entry point (insights()) × surface (Python API) for reading label answers back [remainder]` | docs/autofill-insights-label-kinds | opened |
| 2026-12-21 | `tier 1: simulate() / generate_and_simulate() run naming and Orq upload destination (run_name/evaluation_name, experiment_description/evaluation_description, orq_folder_path/orq_results_path, raise_on_execution_failure/exit_on_failure, report_path/report)` | docs/autofill-simulation-run-naming | opened |
| 2026-12-21 | `entry point (generate_and_simulate()) × surface (Python API) for the generated-datapoints callback emit_datapoints [remainder]` | docs/autofill-simulation-run-naming | follow-up BACK-2532 |
