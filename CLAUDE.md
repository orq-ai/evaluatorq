# CLAUDE.md — evaluatorq-py

This file provides guidance to Claude Code when working in this repository.

Read [CODING_STANDARDS.md](CODING_STANDARDS.md) when writing or reviewing code. It holds the review rules, split into hard rules and judgement calls; this file holds the shared machinery map and workflow procedures.

## Surfacing something important

When you flag something that changes what the user should do — a bug you found, a decision only they can make, a thing you could not finish, a risk in what they just asked for — **explain it like they are eight years old.** Not the tone, the *clarity*: say what broke, what happens because of it, and what you want from them, in words that carry no assumed context. Name the thing before the acronym for it. An explanation the reader has to already understand in order to follow is not a warning, it is a receipt.

This is about the surfacing, not the work. Code, commits, and PR bodies stay normal.

## Working style

- **Explain, then plan, then code.** Before a design choice, or before deleting anything, explain the decision in plain language and get the plan approved. Small calls in the middle of a task do not wait: take the sensible default, say which one you took, and keep going.
- **Ask questions in one round.** Batch every open question into one numbered list so each can be answered by number.
- **Scope an instruction to exactly what was named.** Removing a feature does not mean removing the validation next to it. Ask before deleting anything adjacent.
- **Back claims with something runnable.** Support a claim with a command or snippet the reader can execute, and ground every number in a source. Never invent figures.
- **Fix review findings in the PR they were found in.** If something is genuinely deferred, give it a ticket id in the same message.
- **Say "verified" only about the pushed commit**, never the working tree.
- **End with the link.** The final message names the PR, ticket or page URL.
- **Review state on GitHub.** Agent reviews post as comments marked as agent output. Set APPROVE or REQUEST_CHANGES only when asked to, and only after reading every review at the current head.

## Parallel sessions

Parallel agent sessions typically run in their own git worktree, so uncommitted changes you did not make may appear in the working tree from concurrent work. **Never run `git stash` (any subcommand) or `git reset`.** Not `stash` to clean the tree, and not `stash pop`/`apply` either: the stash holds other sessions' autostash entries, and popping one drops a merge into your tree and consumes the entry. `git checkout <path>` and `git checkout -- .` are equally destructive to uncommitted work you did not write. When committing, stage only the exact files your task changed.

The same applies to every subagent you dispatch — say it in the dispatch prompt. A reviewer that "just needed a clean tree for a moment" has already popped another session's autostash once.

To read a file as it is on HEAD without touching the tree, use `git show HEAD:<path>`. To see only your own changes on a shared dirty tree, diff the paths you touched: `git diff -- <your paths>`.

Processes are shared too. **Never `pkill -f` a command name** (`mkdocs serve`, `uvicorn`, `pytest`) — every worktree runs the same ones, so the pattern kills a sibling session's server. Kill the port you own: `lsof -nP -iTCP:<port> -sTCP:LISTEN`, then the PID.

## Quick Reference

```bash
# Install dependencies (dev group + all optional extras)
uv sync --all-extras --all-groups

# Run the quick local profile (excludes integration and deliberately slow tests)
uv run pytest

# Run the complete non-integration profile before pushing (matches CI selection)
uv run pytest -m 'not integration'

# Shuffle test order (off by default); reproduce a failing weekly run by passing the seed from the issue
uv run pytest -m 'not integration' -p randomly --randomly-seed=<seed>

# Run a specific test file
uv run pytest tests/redteam/test_vulnerability_first.py -v

# The default marker still applies; opt a targeted slow test back in explicitly
uv run pytest -m 'not integration' path/to/test.py::test_name

# Run integration tests (requires ORQ_API_KEY in .env)
uv run pytest -m integration

# Mutation testing (weekly in CI, never on PRs). Scope and test selection: [tool.mutmut] in pyproject.toml.
# A full run takes about 10 minutes on a 12-core laptop; pass a mutant glob to check one module. Results stay in mutants/.
uv run mutmut run "evaluatorq.common.extract_json*"
uv run mutmut results            # surviving mutants
uv run mutmut show <mutant-name> # the diff a survivor makes

# Property tests (Hypothesis) run in every suite on the small, derandomized `fast` profile.
# The `ci-deep` profile explores 1000 random examples per property, for a scheduled or pre-release run.
HYPOTHESIS_PROFILE=ci-deep uv run pytest -m 'not integration' -k properties

# Re-record the HTTP cassettes of @pytest.mark.vcr tests (requires ORQ_API_KEY; read every cassette before committing)
uv run pytest -m vcr --record-mode=rewrite

# Lint (tests use the narrow set in tests/ruff.toml)
uv run ruff check src
uv run ruff check tests

# Format
uv run ruff format src

# Type check — the configured source, test, root, and docs files. Never scope it to a path (see "Before pushing").
uv run ty check

# Build
uv build

# Serve the docs site locally. Pick a FREE port (81xx) and check it is yours —
# parallel worktrees serve the same path, so the default binds to whichever
# session got there first and you end up reviewing THEIR build. Live-reload does
# not fire in a Conductor worktree: the server keeps showing the build it
# started with, so restart it after an edit.
lsof -nP -iTCP:8125 -sTCP:LISTEN            # empty = free
uv run --group docs mkdocs serve -a 127.0.0.1:8125

# Build the docs site (strict — fails on warnings, as CI does)
uv run --group docs mkdocs build --strict

# Validate mermaid diagrams render in strict renderers (GitHub/VS Code) — runs in CI.
# strict build does NOT catch mermaid label defects; this does.
uv run python scripts/validate_mermaid.py
```

**Mutation testing** runs weekly (`.github/workflows/mutation-weekly.yml`) over the modules where a wrong verdict is silent, and opens an issue when more mutants survive than its `SURVIVOR_BASELINE`. A survivor is a code change no test notices: kill it with a test that asserts the behaviour, or, if the mutant cannot change behaviour (an equivalent mutant), say so in the PR. A new test that targets one of those modules goes into `pytest_add_cli_args_test_selection` in `[tool.mutmut]`, or mutmut never runs it.

When the user says **“do a test run”**, run the live trace validation for both pipelines using the configured agent key:

```bash
ORQ_API_KEY=... EVALUATORQ_AGENT_KEY=... \
  uv run python scripts/live_trace_validation.py both
```

This runs 3 personas × 3 scenarios for agent simulation and a small hybrid red-team check, then validates the root spans and run metadata. Use `orq traces list` to inspect the resulting traces.

## Opening a PR

**Assign the PR to its author.** `gh pr create` leaves the assignee empty, so open one with `--assignee @me` — an unassigned PR has no one the board can point at when it stalls.

Reviewers need no flag: `.github/CODEOWNERS` requests them on every PR and skips the author. Change that file, not the `gh` invocation, to change who reviews.

**Show visible changes in the PR.** If a change affects anything in the browser, attach screenshots of the changed pages or states and embed them in the PR description. If a change affects the CLI, include fenced before and after snippets in the PR description showing the same command and its output on each version. Cover every user-visible change so a reviewer can see what was done. When the change is an interaction rather than a state (a click, a filter, a flow across pages), also attach a short video recorded with the `dashboard-demo-video` skill. Screenshots, videos and visual checks use a desktop viewport (about 1400×900); phone and narrow widths are out of scope, so do not test, review or report them.

**Update the dashboard when results change.** A change that alters what a run computes or saves (scores, pass/fail, errored classification, metrics, saved-report fields) updates the dashboard views that read it in the same PR, with before and after screenshots. The review rule is **A change to result semantics updates the dashboard in the same PR** in `CODING_STANDARDS.md`.

**The ticket is named by its id in the PR title, and by nothing else anywhere.** Put it in trailing parentheses after a conventional-commit subject — `docs: unwrap every hard-wrapped markdown file (RES-1495)`. No Linear URL in the title, the body, a comment or a commit message: the id is what a reader greps, quotes in Slack and types into search, and a pasted URL rots the moment a workspace or slug changes while the id never does. Linear links the two directions on its own from the id plus the PR attachment. The cost to know: dropping the `Closes <id>` line means **merging will not close the ticket** — move it yourself, or say so in the PR.

## Before pushing to a PR

Run the same checks CI runs, **verbatim**, before every push:

```bash
uv run ruff check src
uv run ruff check tests
uv run ruff format --check src
uv run ty check                     # configured repo surface — NOT a path
uv run pytest -m 'not integration'
```

Changed-line coverage gate: CI fails a PR when under 80% of the lines it changed are covered. Check it locally with `uv run pytest -m 'not integration' --cov --cov-report=xml && uv run diff-cover coverage.xml --compare-branch=origin/main --fail-under=80` (the full suite with coverage is slow, so run it once; a scoped pytest run reports uncovered lines for files it does not exercise).

**Do not scope `ty` to a path.** The configured bare check covers `tests/`, `src/`, root Python files, and docs Python files. A scoped run can pass while CI fails on a type error elsewhere. CI runs the bare check once, on Ubuntu with Python 3.10.

**Never run pytest with xdist locally: no `-n auto`, no `-n <N>`.** Each xdist worker collects the whole suite, so on a laptop running several worktrees at once it multiplies CPU and memory and slows every other session. CI adds `-n auto` on its own runners; that is the only place it belongs. This applies to every subagent you dispatch, so say it in the dispatch prompt. To go faster, scope the run to the test files your change touches first, then run the full serial suite once before pushing.

Note the asymmetry: **ruff format** is scoped to `src` (tests are deliberately not ruff-formatted, so `ruff format --check tests/` reports the whole tree as unformatted — don't "fix" that). **ruff check** runs on both, but `tests/ruff.toml` narrows the test tree to `F`, `B` and `ASYNC`. **ty** is not scoped. Match CI, not intuition.

CI does not run integration tests. Real-API coverage runs weekly via `.github/workflows/examples-weekly.yml`, which opens an issue on failure rather than blocking a PR.

## Need X? Use Y. Do not reinvent.

`common/` is the shared layer. Every module there exists because two surfaces drifted apart and a review consolidated them. Adding a third copy is the failure mode this table exists to prevent.

| Doing | Use | Never |
|---|---|---|
| Any chat completion | `common.llm_call.execute_chat_completion` / `execute_chat_parse` | `client.chat.completions.create(...)` at a new call site |
| Structured / schema output | `common.structured_output` (parse + `json_object` fallback) | hand-rolled `response_format` + `json.loads` |
| A schema-shaped reply from an in-loop simulation agent (the judge) | `BaseAgent._call_llm(response_format=...)` on the Responses API: it keeps the prompt-cache breakpoints, unpaired-tool-call replay, retries and usage accounting that `common.structured_output` does not have | `generate_structured` inside the simulation loop, or a hand-built `text.format` |
| Parsing a YAML file a user wrote | `common.yaml_text.load_yaml` (JSON-like scalars: `no` and unquoted dates stay text; one missing-PyYAML error) | `yaml.safe_load` / `yaml.load` — YAML 1.1 turns `no` into False and a date into a `date` |
| Parsing JSON out of model text | `common.extract_json.extract_json_from_response` | bespoke fence-stripping regex |
| Building call params | `LLMCallConfig.request_params(...)` (`contracts.py`) | hand-built `extra_kwargs` dict — it skips the reserved-key guard |
| Resolving an LLM client | `common.llm_client.resolve_llm_client` | `AsyncOpenAI(...)` anywhere but that module |
| Resolving a public `save=` argument | `common.save_mode.resolve_save_mode` (one deprecation warning for bools, rejects `DETAIL` where only red teaming writes per-stage files) | a surface-local bool/`SaveMode` check or a second warning |
| Retry / backoff | `common.retry.with_retry`, or the SDK's own `max_retries` — **exactly one of the two** | a second retry layer on a client that already retries (they multiply) |
| Choosing the default model for a call | `common.model_roles.role_model(role, task=...)` (roles `fast`, `smart`, `classifier`, `embedding`) | `DEFAULT_PIPELINE_MODEL` as a parameter default — it is the fast built-in, and a parameter default snapshots it at import so a role setting never reaches the call |
| Calling the target under test | `common.target_call.call_target_with_retry`. It also hands the target a replay copy without unpaired tool calls and orphan results (`common.messages.drop_unreplayable_tool_records`); `test_targets_are_called_only_through_call_target_with_retry` fails on any other `.respond()` call. Tool calls and results pair by id inside a turn window; `common.messages.match_tool_results` owns that rule and the display pairing in `common.model_input` calls it too | ad-hoc `respond()` + try/except |
| Replaying a recorded transcript to a simulation agent or the in-loop judge | `BaseAgent._call_llm`: it shows an unpaired call as text and replays the rest | passing the raw transcript to `to_chat_completion()` or `messages_to_responses_input` for a replay. The recorded transcript is evidence and keeps incomplete calls; scorer inputs (`evaluators.py`, the red-team seed context in `redteam/adaptive/pipeline.py`) filter with `incomplete_as_text=True` before rendering |
| LLM-as-judge | `common.judge.run_judge`; multi-judge via `common.jury` | new judge prompt + parse loop |
| OTel spans, token usage, cost | `common.tracing` (`with_llm_span`, `record_token_usage`, `record_llm_response`) | `get_tracer` / `start_as_current_span` outside a `tracing.py` module |
| Structured job/evaluator span payloads | `common.tracing.record_span_payload`; jobs use `gen_ai.input/output`, evaluators use `orq.evaluation.input/output` | bare `input/output` attributes or Python repr payloads for these panels |
| Surface-specific span naming | `redteam/tracing.py`, `simulation/tracing.py` — thin wrappers that delegate | new span vocabulary |
| Prompt caching on a replayed conversation | `common.prompt_cache` (`apply_cache_breakpoints` for chat, `mark_responses_input` for Responses), gated on `caching_applies(client, model)` | hand-placed `cache_control`, a `prompt_cache_key` (OpenAI caches automatically; it needs none), or a bare `client_routes_through_orq` gate |
| Prompt templating | `common.template_engine.render_template` | f-string prompt assembly |
| Untrusted text into a prompt | `common.sanitize.delimit` | raw interpolation |
| Run lifecycle state | `common.run_manifest` (`start_manifest`, `list_manifests`) | new status dict / sidecar file |
| Strict cross-process file locking | `common.file_lock.strict_file_lock` on a permanent sibling lock file | locks on atomically replaced data files or surface-local platform locking |
| Applying recommendations to an agent | `common.apply.apply_recommendations` | surface-local merge logic |
| A dashboard run list (any surface) | `dashboard.view.run_overview_body` with a row renderer and its column heads (four; Insights has five and its own scoped grid template) | a surface-specific runs table, pager or CSS block |
| Console / HTML / MD report output | `common/reports/` (`console`, `render`, `vega`, `palette`) | new renderer or colour set |
| Optional external HTTP(S) links in reports | `common.reports.html_helpers.parse_http_url` before rendering; `None` means unavailable | unchecked `urlparse` / `urlsplit` on saved metadata, which can raise on malformed hosts or ports |
| CLI output, errors, JSON, width | `common/cli_*.py` | bespoke `typer.echo` formatting |
| Normalising agent output shapes | `common.output_adapters`, `common.messages` | per-surface `isinstance` ladders |
| Turning message content or a tool result into text | `contracts.content_to_text` / `common.messages.tool_result_to_text` (`contracts.tool_result_to_text` stays the public alias; `common.messages` is the home) | `str()` on a `str \| list[ContentPart]` — it renders a Python repr that a judge then scores |
| Reading `function_call` / `orq:` tool records from a response or trace | `openresponses.tool_records.iter_paired` (or `normalize_tool_records` on top of it) | `startswith('orq:')` outside the allowlist in `tests/test_reuse_guardrails.py`; hand-pairing by `call_id` is not mechanically enforced |
| Rendering a whole message list as one text blob | `common.messages.messages_to_text` | `''.join(...)` over `content` — it glues turns into one word, drops `tool_calls` (so an agent that acted scores as silent) and lets tool JSON read as the agent's answer |
| Turning a `TraceInput` or loaded traces into rows | `common.trace_input.load_traces` (fetch + one `partition_traces` log) | `fetch_traces` then a hand-rolled usable/failed split |
| Computing trace signals | `evaluatorq.signals.compute_signals` | ad-hoc counting over trajectories |
| Classifying agent simulation results as errored across saved reports and typed reports | `simulation.metrics.is_errored_result` | per-surface error checks |
| Representing an Insights conversation with trace metadata | `common.trace_document.TraceDocument`; convert with `ensure_trace_document`, render with `to_chat_messages`, persist coverage with `source_coverage` | a second stored message list beside the ATIF trajectory, or unrestricted capture payloads in saved review data |
| Accepting an injected LLM client at a public entry point | `common.llm_client.as_llm_client` | wrapping or type-checking a provider client at the call site |
| Building an Orq SDK client | `common.orq_client.resolve_orq_client` | `Orq(...)` anywhere but that module |
| Catching or classifying an LLM SDK error | `common.llm_errors` (`STATUS_ERRORS`, `CONNECTION_ERRORS`, `BAD_REQUEST_ERRORS`, `status_code`), which covers the OpenAI and Anthropic SDKs | `except openai.APIStatusError` and friends: an Anthropic client's errors slip past them (ruff TID251 bans these names outside `llm_errors.py`) |
| Untrusted trace text (a shell command, tool arguments or output) going to an external classifier | `common.redact.scrub_known_secrets` (local, pure, no network) before the text is rendered or sent | an ad-hoc credential regex, or sending the raw text |
| Rendering a transcript as Responses `input` | `openresponses.input_items.messages_to_responses_input` | a hand-built `{'role', 'content'}` list — an assistant turn needs `output_text` parts or the Orq router **silently drops it** |


## House rules

The review rules distilled from recurring findings (retry ownership, failure visibility, result semantics, concurrency, prompt caching, tests and docs) live in [CODING_STANDARDS.md](CODING_STANDARDS.md). Read it before writing or reviewing code; a review finding cites a rule there by its bold name.

## Keeping the rules true

When a review comment, CI failure, or bug traces back to a missing convention, update its owner in the same PR:

1. Add a review rule to `CODING_STANDARDS.md`, under **Hard rules** or **Judgement calls**; add an exact shared-helper route to the table above when needed.
2. Add a mechanical check when possible (`tests/test_reuse_guardrails.py`, a ruff rule), instead of relying on prose alone.
3. Delete stale or duplicated guidance while you are here. Long instruction files get skimmed, and skimmed is the same as absent.

Do not add a directory tree, a file inventory, or anything else the filesystem already answers.

## Key Patterns

### Data Model

- **Vulnerability is the atomic primitive** — strategies, evaluators, and datapoints all bind to `Vulnerability` enum values
- Framework categories (ASI01, LLM01) are a derived mapping layer via `VulnerabilityDef.framework_mappings`
- `passed=True` means RESISTANT (attack failed), `passed=False` means VULNERABLE (attack succeeded)

### Target calls and error payloads

**Every target call goes through `call_target_with_retry`** (`common/target_call.py`). Calling `target.respond()` directly skips retry, the per-call timeout, and backend error mapping — and, worse, tends to skip the error payload with it.

**Never hand an `AgentResponseError` object to the report layer.** `JobOutputPayload.error` and `AttackOutput.error` are `str`; the object fails validation and takes down report generation for the **entire run**, after every attack has been executed, judged and billed. Flatten with `TargetCallResult.error_payload()` — it is the single source for the six `error*` fields, so the format can't drift between the static, hybrid, pipeline and orchestrator paths (it did, three ways, before it was consolidated).

The reverse failure is quieter and worse: a job that returns **no** `error` key at all makes `output_error_text` return `None`, so the judge scores the literal `[ERROR: ...]` marker as a genuine agent reply and a dead target comes back RESISTANT. Both static legs now emit the key unconditionally (`None` on success). A new job that calls a target must do the same.

**Two different `error` keys, one word.** The one above is *inside the output payload* of a target or LLM invocation, and it decides what a judge reads. `JobReturn['error']` is at the **top level of a job's return value**, and it decides whether the row counts as failed in `Failed Jobs` and under `check_pass_failures(treat_errors_as_failure=True)`. An invocation lives inside a job, so a job can carry both, one, or neither. The rule above is about the nested one; a job that swallows a failure to keep the batch alive — `simulate()`'s and `wrap_simulation_agent()`'s do — also emits the top-level one, `None` on success. `@job()` nests everything it is handed under `output`, so a decorated job reports failures by raising; that is the contract, not a gap.

### Adding New Features

- New vulnerabilities: see `docs/custom-evaluators-and-frameworks.md`
- New evaluators: create a function returning `LlmEvaluatorEntity`, register in `VULNERABILITY_EVALUATOR_REGISTRY`
- New strategies: create `AttackStrategy` objects, register in `strategy_registry.py`
- New backends: implement the `AgentTarget` ABC from `evaluatorq.contracts` (subclass `Backend` from `backends/base.py` for full target lifecycle)

### Testing Conventions

- Unit tests in `tests/unit/`, integration tests in `tests/integration/`
- Red team tests in `tests/redteam/`
- Mark integration tests with `@pytest.mark.integration`
- A test of an HTTP path to the Orq router can instead be `@pytest.mark.vcr`: it replays a committed cassette on every PR (no key, no network; the socket guard stays on) and runs live weekly with `--record-mode=rewrite`. The replay matches the request body, so re-record after changing what the test sends. CONTRIBUTING.md has the details.
- Default pytest timeout is 120s (configured in `pyproject.toml`)
- Use `pytest-asyncio` for async tests

Prompt-cache behavior is covered by `tests/unit/test_prompt_cache.py`, `tests/openresponses/test_prompt_cache.py`, `tests/redteam/test_orchestrator_prompt_cache.py`, and `tests/simulation/test_agent_prompt_cache.py`. Run those together with `tests/test_reuse_guardrails.py` when changing cache placement, router/model gating, or transcript rendering: `uv run pytest tests/unit/test_prompt_cache.py tests/openresponses/test_prompt_cache.py tests/redteam/test_orchestrator_prompt_cache.py tests/simulation/test_agent_prompt_cache.py tests/test_reuse_guardrails.py`.

These tests use fakes and do not require API credentials. The repository does not include a live provider probe; live cache measurements require a separately maintained investigation against the configured provider and model.

### Dependencies

- `uv` (not pip), `hatchling` build. Runtime deps and extras are listed in `pyproject.toml` — read it there.
- Only `pydantic`/`httpx`/`rich`/`loguru`/`typer`/`openai` are always installed. Everything else is behind an extra: a module that imports one at module scope must itself only be imported behind that extra (that is why `dashboard/` and the integrations can import `fasthtml`/`langchain` at the top). Anywhere else, import inside the function.
- Adding a new dependency needs a reason a few lines of stdlib cannot cover.

### Environment Variables

Every variable evaluatorq owns is an `EnvVar` row in `ENV_VARS` (`src/evaluatorq/common/env_config.py`), and the user-facing list with defaults is the reference tables in `docs/configuration.md`. Read a variable through the readers in that module (`env_raw`, `env_text`, `env_int`, `env_float`, `env_bool`); a new one needs a row in both places, which `tests/test_reuse_guardrails.py` and `tests/common/test_env_config.py` enforce.

### Code Style

- Python 3.10+ compatible (use `from __future__ import annotations` for newer typing syntax)
- `StrEnum` polyfill for Python 3.10 (native in 3.11+)
- Linting: ruff
- Type checking: ty. When bumping its pin:
  - Run `uv lock` in the same change. CI installs with `uv sync --locked`, so a pin without a relock fails.
  - Rename every rule ty reports as renamed, in `pyproject.toml` and in `ty: ignore` comments. `renamed-rule-in-ignore-comment` is an error and `test_ty_config_names_only_current_rules` fails on any old name in config.
  - When a rule splits, carry an ignore or override over to every rule it split into, so the policy does not change. When `unresolved-attribute` split, the dashboard overrides kept ignoring `missing-attribute`; `missing-union-attribute` is checked in `src/evaluatorq/dashboard` and ignored only in `tests/dashboard`.
  - Delete `ty: ignore` comments ty now reports as unused instead of keeping them.
- Logging: `loguru` everywhere (core runtime dependency since 1.3)
- **Keyword arguments by default.** Call `f(model=model, max_tokens=512)`, not `f(model, 512)`: a positional call silently binds the wrong value when a signature gains or reorders a parameter. A new function or method with more than one parameter puts everything after the first obvious subject behind `*`, so callers cannot pass them positionally. Exempt: single-argument calls, builtins and positional-only parameters (`len(x)`, `isinstance(x, T)`), and the logger's format arguments. Existing positional calls are not a finding unless the change touches them. The review rule is **Pass arguments by keyword in new code** in `CODING_STANDARDS.md`.

### Releases

Releases are **tag-driven**. The package version comes from the latest git tag via `hatch-vcs` (`[tool.hatch.version] source = "vcs"`) — there is **no `version` field in `pyproject.toml`** and nothing is committed back to `main` on release. The release workflow (`.github/workflows/release.yml`, on `workflow_run` of **CI** concluding `success` for a push to `main`) only pushes a **tag**, which the `Protect-main` branch ruleset does not govern, so a plain `GITHUB_TOKEN` is enough (no deploy key, no bypass). **You do not bump the version or tag by hand on the normal path** — commit messages drive it.

- **Commits MUST follow [Conventional Commits](https://www.conventionalcommits.org).** `.github/workflows/pr-title.yml` gates the PR title, and — because squash uses `COMMIT_OR_PR_TITLE` — the subject of a single-commit PR too. python-semantic-release (used only as a *version calculator* — `semantic-release version --print`) maps the commit types since the last tag to the next version:
  - `feat:` → minor; `fix:`/`perf:` → patch; `feat!:`/`fix!:`/`BREAKING CHANGE:` → major; `docs:`/`chore:`/`ci:`/`test:`/`refactor:`/`style:`/`build:`/`revert:` → no release.
- The workflow releases the **exact commit CI validated** (`workflow_run.head_sha`), never whatever `main` points at when the job starts. A manual `workflow_dispatch` off any ref other than `main` is refused before checkout — tags are not governed by the branch ruleset, so nothing else would stop a feature branch from being tagged and published.
- On a release-worthy push the workflow: computes the next version, **pushes the tag `vX.Y.Z`**, builds the wheel/sdist (version derived from the tag), **publishes to PyPI via token auth** (the `PYPI_TOKEN` repo secret, passed to `pypa/gh-action-pypi-publish`), then creates a GitHub Release with PR-based auto-notes (`.github/release.yml` controls the categories — merged PRs + contributor attributions).
- **Never write a breaking commit without explicit approval.** Do not use `feat!:`/`fix!:` or a `BREAKING CHANGE:` footer unless the user has explicitly approved a major release for that change. A single one halts **all** releases (see next bullet) until a human forces a bump — in July 2026 three `!` commits froze PyPI on `v1.10.1` for 24 days and 317 commits, and the client bug that surfaced it was already fixed in an unreleased commit. If a change is genuinely breaking, ask first; otherwise land it as `feat:`/`fix:`/`refactor:`, describe the break in the PR body, and add a test for the new behaviour. A break is acceptable without a major release when the affected users are known.
- **Accidental majors are refused.** A computed `major` bump is skipped unless you re-run via **workflow_dispatch** with `force_level=major`. Use `force_level=minor`/`patch` to override the computed level (e.g. to ship breaking changes as a minor deliberately). The refusal **fails the run** (`::error::` + `exit 1`) so a blocked release is visible; a genuine no-op (a `docs:`-only push, or the tag already pointing at the commit being released) still exits 0 and stays green. A tag that already exists but points at a **different** commit fails the run with both SHAs rather than skipping quietly. The `!` commits stay in range until someone releases, so the block is permanent, not transient — a red Release run means act, not retry.
- The GitHub Release notes are generated from merged PRs and are created last, non-blocking — a notes failure never blocks the PyPI publish. They are the only changelog: there is no `CHANGELOG.md`. The notes list each PR by its title and sort it by label (`.github/release.yml`), so the title must say what changed for a user, and a behaviour change to a public default goes in the PR body, not only in a docstring.
- PyPI publishing uses the **`PYPI_TOKEN`** repo secret (an API token). To switch to OIDC trusted publishing later, configure a **Trusted Publisher** on PyPI for this repo + `release.yml` (PyPI → project → Publishing) and delete the `with: password:` block in the publish step — `id-token: write` is already granted.

### Docs

**Docs ship in the same PR as the feature.** If a change touches public surface (`__all__`, CLI flags or defaults, env vars, enum/registry members) or adds a feature, update the docs before opening the PR:

1. `docs-drift` skill, scoped to the diff — finds claims the change made untrue.
2. `docs-coverage` skill — if the change opens a new usage path (a new mode, backend, surface, entry point), write the prose now rather than deferring it.
3. `docs-writing` skill — **before drafting or rewriting any page under `docs/`.** It holds the reader, the three page genres, the voice, the four things every page carries, and the reviewer loop that gates a draft. The page-level mechanics live there too: fencing, the two `mkdocs.yml` entries a new page needs, and naming a current model in every example.

The interaction surface `docs-coverage` reasons about — the axes, the tier rules, and the impossible-combination list — is [`.claude/skills/docs-coverage/axes.md`](.claude/skills/docs-coverage/axes.md). Read it when adding anything users choose between; **a new dimension means editing that file in the same PR**, or coverage checking silently stops seeing it.

Rules live in the skills, not here. All of them are under `.claude/skills/`. The three rules below stay in this file because they bind outside a docs page — in a docstring, a commit message, a PR body — where no docs skill is loaded.

**Never cut a sentence off.** Every sentence you write — in a docs page, a table cell, a docstring, a commit message, a PR title or body — ends. No trailing `…`, no `[...]`, no clause abandoned mid-thought because the line got long. Truncation belongs to *captured output* (a log excerpt, a receipt's first few lines), never to prose you authored. Too long is a signal to write less, not to chop the tail off. This binds humans, agents, and the docs-autofill routine equally.

**Do not hard-wrap prose you are writing.** One line per paragraph or list item; let the reader's editor wrap. A sentence broken across source lines is the mechanism by which the rule above gets violated by accident, and it makes every later edit a multi-line diff. This covers every prose surface: any `.md` you touch, commit message bodies, PR titles and descriptions, issue bodies, and review comments — GitHub renders a hard-wrapped paragraph as one line anyway, so the breaks buy nothing and survive into every later quote of the text. Every tracked `.md` in this repo is unwrapped, so a hard-wrapped paragraph is a defect to fix in the file you are already editing, not a style you match. Reflowing a file you are **not** otherwise editing is still drive-by reformatting — raise it instead of doing it.

**The single exception is inside code**: source lines and the comments and docstrings attached to them wrap at the file's normal width, because that is what the formatter and the surrounding code do. Prose *about* code follows the no-wrap rule; prose *inside* a `.py` file follows the code.

**Fence every code sample in a docstring, with a language.** An indented block or an RST `Example::` literal reaches Pygments with no lexer and renders as grey text; nothing warns, and `mkdocs build --strict` stays green. Keep the body under `Example:` / `Usage:` **un-indented** — griffe only opens a Google section when the body is indented, and an indented fence inside a `cleandoc`-ed docstring becomes a literal code block instead. In `examples/*.py`, a fence inside the module docstring is embedded in the generated page's own fence, so it must stay 3 backticks — `write_example_pages` widens the outer one to compensate. `docs/hooks.py` fails the build on any unhighlighted block, on **every** page; the two exemptions there are prose diagrams, not an escape hatch.
