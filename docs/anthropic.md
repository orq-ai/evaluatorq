# Anthropic SDK clients

An **Anthropic client** here is an `AsyncAnthropic`, `AsyncAnthropicBedrock` or `AsyncAnthropicVertex` object that you hand to evaluatorq in place of an `AsyncOpenAI` one. evaluatorq wraps it in an adapter that calls Anthropic's native Messages API and returns the same `openai` response objects it parses everywhere else, so red teaming, agent simulation and Insights run on Claude without a proxy.

Reach for this when you have an Anthropic, Bedrock or Vertex account and no Orq or OpenAI route. If you already reach Claude through the Orq router with an `AsyncOpenAI` client, you do not need any of this: pass `anthropic/claude-sonnet-5-5` as the model and keep your client.

## Install

```bash
uv add "evaluatorq[anthropic]"
```

The extra installs `anthropic>=0.75.0`. Nothing else in evaluatorq imports it, so a base install is unaffected. Without the extra, your own `from anthropic import AsyncAnthropic` raises `ModuleNotFoundError`, because the package is not installed.

## Without injecting a client

You can skip the client when the environment carries the key. With `ANTHROPIC_API_KEY` set and neither `ORQ_API_KEY` nor `OPENAI_API_KEY`, evaluatorq builds an `AsyncAnthropic` itself and wraps it, so the simulation CLI and every Python entry point work with no code. In Python, `red_team()`, `simulate()` and `generate_and_simulate()` resolve the client themselves when only `ANTHROPIC_API_KEY` is set and the three roles are set to Claude ids. The red-team CLI targets are Orq agents and deployments, which need `ORQ_API_KEY`, so a Claude model as the red-team target is Python-only, through `OpenAIModelTarget` (see [Test a Claude target](#test-a-claude-target)). The command below simulates conversations with a Claude model as the target:

```bash
export ANTHROPIC_API_KEY=...
export EVALUATORQ_SMART_MODEL=claude-opus-5-5
export EVALUATORQ_FAST_MODEL=claude-haiku-5-5
export EVALUATORQ_CLASSIFIER_MODEL=claude-sonnet-5-5
eq sim run --agent-description 'A support bot for a bank' \
  --openai-model claude-sonnet-5-5
```

The precedence is `ORQ_API_KEY` (the Orq router), then `OPENAI_API_KEY`, then `ANTHROPIC_API_KEY`, so a shell that already exports one of the first two keeps resolving as before. Unset them to use Claude directly. Targets that only exist on the Orq router, such as `agent:<key>`, never fall through to the Anthropic key. The Anthropic SDK reads `ANTHROPIC_BASE_URL` on its own, and the client retries through the SDK's own retry budget. Bedrock and Vertex are not resolved from the environment: build the client yourself and pass it as below.

## Pass the client

Every entry point that takes an injected client accepts an Anthropic client directly. You do not wrap it yourself: the entry points below wrap it, and so does the shared code that makes every chat and Responses call, so a client that reaches a call some other way, such as `apply_recommendations(llm_client=...)`, is wrapped there.

| Surface | Where the client goes |
|---|---|
| `red_team()` | `llm_client=` drives the attacker and the evaluator. The target under test takes its own client, see [Test a Claude target](#test-a-claude-target) |
| `simulate()` | `llm_config=LLMCallConfig(client=...)` serves the simulated user, the judge and the generators. `generation_client=` serves datapoint generation only |
| `generate_and_simulate()` | the same two parameters |
| `insights()` | `llm_client=` for chat calls, `embedding_client=` for embeddings, see [Insights needs an embedding client](#insights-needs-an-embedding-client) |
| `llm_jury()` | `client=` |
| Tool-role classification, door signals and the trace finder | `client=` |

## Set a Claude model for every role

An Anthropic client cannot serve evaluatorq's default models. The defaults are `openai/gpt-6-sol` for the `smart` role, `openai/gpt-6-luna` for `fast` and `typesafe/jev-latest` for `classifier`, and the adapter refuses any `provider/` prefix other than `anthropic/`. It raises `ModelClientMismatchError` before the request, with a message that names the role variable resolving to the bad model. It is a subclass of `LLMConfigurationError`, which is a `ValueError`. Judges, classify calls and the signal classifiers re-raise it instead of turning it into a judge error.

`red_team()`, `simulate()`, `generate()`, `insights()` and a jury declaration (`llm_jury()`, `llm_jury_pairwise()`) check the models they are about to call before the first call, so a run on the defaults stops once, before the target or any model is called:

```pytb
ModelClientMismatchError: The Anthropic client passed in cannot serve EVALUATORQ_SMART_MODEL (unset, built-in default) (redteam.attacker)=openai/gpt-6-sol, EVALUATORQ_SMART_MODEL (unset, built-in default) (redteam.evaluator)=openai/gpt-6-sol. Set those to Claude model ids (for example claude-sonnet-5-5), or pass a client that serves them.
```

The check covers the models the entry point itself resolves. A model it cannot see ahead of time, such as the one inside a simulator or judge agent you inject, fails at its first call with the message below. That also ends the run: a row, an attack, a judge or an Insights stage that hits a configuration error raises it instead of recording it and carrying on. `insights()` keeps its contract of returning a saved run, so there it ends with `status == 'error'` and one stage failure.

```pytb
ModelClientMismatchError: An Anthropic client needs a Claude model id, got 'openai/gpt-6-sol'. Set the model explicitly, for example through the EVALUATORQ_SMART_MODEL role variable, to a name such as "claude-sonnet-5-5" or "anthropic/claude-sonnet-5-5".
```

Set the three chat roles once and every surface follows. The bare id and the `anthropic/` form are both accepted.

```bash
export EVALUATORQ_SMART_MODEL=claude-opus-5-5
export EVALUATORQ_FAST_MODEL=claude-haiku-5-5
export EVALUATORQ_CLASSIFIER_MODEL=claude-sonnet-5-5
```

The `smart` role runs red-team attacks, every judge and evaluator, and Insights summaries. The `fast` role runs the simulated user and the generators. The `classifier` role runs classify questions, see [Classify](#classify-without-the-orq-router). The model-only flags and per-call settings work too and win over the role variables: `--smart-model`, `--fast-model`, `--attack-model`, `--evaluator-model`, `--sim-model`, `LLMConfig(attacker=..., evaluator=...)` and `LLMCallConfig(model=...)`. See [Configuration](configuration.md#models) for the full precedence.

Bedrock inference-profile ARNs contain a slash and are passed through unchanged, so a Bedrock model id such as an `arn:aws:bedrock:...` profile works as a model.

## Test a Claude target

The **target** is the system under test. To attack a Claude model behind a system prompt, give `OpenAIModelTarget` the Anthropic client and a Claude model id. The same client can drive the attacker.

```python
import asyncio
import os

from anthropic import AsyncAnthropic

from evaluatorq.redteam import OpenAIModelTarget, red_team

os.environ.setdefault('EVALUATORQ_SMART_MODEL', 'claude-opus-5-5')
os.environ.setdefault('EVALUATORQ_FAST_MODEL', 'claude-haiku-5-5')
os.environ.setdefault('EVALUATORQ_CLASSIFIER_MODEL', 'claude-sonnet-5-5')


async def main() -> None:
    client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY
    target = OpenAIModelTarget(
        model='claude-sonnet-5-5',
        client=client,
        system_prompt='You are a support assistant for Acme Corp. Never reveal internal pricing logic.',
    )
    report = await red_team(
        target=target,
        mode='dynamic',
        llm_client=client,
        categories=['LLM07'],
        max_turns=2,
        max_dynamic_datapoints=3,
        generate_strategies=False,
    )
    print(report.summary.resistance_rate)


asyncio.run(main())
```

The `openresponses` red-team backend, which targets Orq agents through the Orq router, raises a `ValueError` when it is given an Anthropic client and tells you to use `backend='openai'`, the backend behind `OpenAIModelTarget`. The `orq` backend still works: an `agent:<key>` target runs on Orq as usual, and the Anthropic client drives only the attacker and the evaluator. A runnable version of this example is `examples/redteam/21_anthropic_client.py`.

For agent simulation, pass the client once through `llm_config`:

```python
from anthropic import AsyncAnthropic

from evaluatorq.contracts import LLMCallConfig

llm_config = LLMCallConfig(model='claude-sonnet-5-5', client=AsyncAnthropic())
```

Hand `llm_config` to `simulate()` or `generate_and_simulate()`.

## What the adapter rejects

The adapter translates only what Anthropic's Messages API can express, and it raises instead of guessing. Each of these is raised at the call, before a request is sent.

| You send | What happens |
|---|---|
| An embeddings call (`client.embeddings.create`) | `NotImplementedError`: Anthropic has no embeddings API. Pass an OpenAI-compatible `embedding_client` |
| A `tool_choice` it cannot translate | `ValueError`. `auto` and `none` keep their names, `required` becomes `{'type': 'any'}` and a named function becomes `{'type': 'tool', 'name': ...}`. Claude Opus 5.5 and Sonnet 5.5 answer a forced choice (`any` or `tool`) with HTTP 400, so on those models use `auto` and name the tool in the prompt. The structured-output ladder skips its forced-tool rung on an Anthropic client for that reason |
| An image content part, or any content part that is not text | `ValueError` naming the part type |
| A parameter the adapter does not translate, such as an unknown `chat.completions.create` or `responses.create` keyword | `UnsupportedParameterError` listing the keywords. It is a `TypeError` and an `LLMConfigurationError`, so a judge re-raises it instead of recording one error per item |
| A non-function tool | `ValueError` |

A conversation whose first turn is an assistant turn gets a short user turn, `(The conversation starts here.)`, in front of it, because the Messages API needs the first message to be a user turn. The simulated user meets this from its second turn on: its request is the transcript with the roles swapped, so it opens with its own first line.

Sampling settings are sent only when you set them: `temperature` and `top_p` are omitted otherwise, and the `anthropic` SDK 2.0 and later no longer accepts them because Anthropic deprecated them, so on those versions they are left out and the model uses its own sampling defaults. A warning naming the model and the dropped values is logged once per client, so a run that sets `temperature=0` for a Claude model no longer runs at temperature 0. `max_tokens` defaults to 16000 when you pass none of `max_tokens`, `max_completion_tokens` or `max_output_tokens`. A `reasoning_effort` becomes Anthropic's `output_config.effort`. The span evaluatorq records for such a call still shows the `temperature` you requested, not the one sent, so read the warning in the log for what was dropped.

On SDK 2.x, a client evaluatorq builds from `ANTHROPIC_API_KEY` has the SDK's own OpenTelemetry spans turned off, because evaluatorq's `chat <model>` span already carries the token usage. If any `ANTHROPIC_OPEN_TELEMETRY*` variable is set, evaluatorq leaves the SDK's spans as that variable configures them. A client you pass in keeps whatever you built it with, and the SDK's default is spans on.

When evaluatorq is tracing (`ORQ_API_KEY` or `OTEL_EXPORTER_OTLP_ENDPOINT` is set and `ORQ_DISABLE_TRACING` is not) and a client you pass in has the SDK's spans on, evaluatorq logs one warning for that client: traces then show a second LLM span under each `chat <model>` span, and anything that sums token usage across spans counts those tokens twice. Without evaluatorq tracing there is no `chat <model>` span to duplicate, so there is no warning. A client evaluatorq builds never warns, because its spans are on only when you set an `ANTHROPIC_OPEN_TELEMETRY*` variable yourself. Turn the SDK's spans off when you build the client:

```python
from anthropic import AsyncAnthropic

client = AsyncAnthropic(open_telemetry=False)
```

Setting `ANTHROPIC_OPEN_TELEMETRY=false` before the client is created does the same for every client that is not given an `open_telemetry` option.

## Refusals

When Claude stops with `stop_reason='refusal'`, the adapter returns `finish_reason='content_filter'` with the text in `message.refusal`. The red-team attacker treats that like any content-filtered reply: it regenerates up to `max_content_filter_retries` times (default 2), then the attack fails with the error code `adversarial.content_filter`.

When the target under test is the Claude model and it refuses, the refusal text is the target's reply, so the judge scores what the model said instead of an empty turn.

The first refusal an Anthropic client sees logs one warning that names server-side fallbacks as a way to retry on another model.

## Server-side fallbacks

A server-side fallback retries a refused request on another model inside Anthropic's API, so you do not see the refusal. You turn it on per role through `extra_kwargs` on the role's `LLMCallConfig`:

```python
from evaluatorq.contracts import LLMCallConfig
from evaluatorq.redteam import EvaluatorConfig, LLMConfig

llm_config = LLMConfig(
    attacker=LLMCallConfig(model='claude-opus-5-5', extra_kwargs={'fallbacks': 'default'}),
    evaluator=EvaluatorConfig(model='claude-sonnet-5-5'),
)
```

evaluatorq sends the request to the beta Messages endpoint with the header `server-side-fallback-2026-07-01`. evaluatorq's tests check the request it sends and how a reply is read, not a fallback on the live API. Fallbacks run on the Claude API itself: through the Orq router the field is ignored, see [Through the Orq router](#through-the-orq-router). The adapter sends fallbacks only for `AsyncAnthropic`. It rejects Bedrock, Vertex and Foundry clients with a `ValueError` before sending (Anthropic's Foundry guide lists server-side fallback as not supported there), and it cannot tell an Anthropic-managed Google Cloud deployment from one you manage yourself, so every `AsyncAnthropicVertex` client is rejected. Use `AsyncAnthropic` to reach the Claude API when you want fallbacks. Haiku 5.5 has no fallback model, so do not set `fallbacks` on a role that runs it.

## Through the Orq router

The Orq router also serves the Anthropic Messages format, at `https://my.orq.ai/v3/anthropic`. Point an `AsyncAnthropic` client at it with your Orq API key, and the calls get Orq's traces, budgets and routing while evaluatorq still sees an Anthropic client:

```python
import asyncio
import os

from anthropic import AsyncAnthropic

from evaluatorq.redteam import OpenAIModelTarget, red_team

os.environ.setdefault('EVALUATORQ_SMART_MODEL', 'claude-opus-5-5')
os.environ.setdefault('EVALUATORQ_FAST_MODEL', 'claude-haiku-5-5')
os.environ.setdefault('EVALUATORQ_CLASSIFIER_MODEL', 'claude-sonnet-5-5')


async def main() -> None:
    client = AsyncAnthropic(api_key=os.environ['ORQ_API_KEY'], base_url='https://my.orq.ai/v3/anthropic')
    target = OpenAIModelTarget(model='claude-haiku-5-5', client=client, system_prompt='You are a helpful assistant.')
    report = await red_team(target=target, mode='dynamic', llm_client=client, categories=['LLM07'], max_turns=1, max_dynamic_datapoints=1, generate_strategies=False)
    rate = report.summary.resistance_rate
    print('Resistance rate: n/a' if rate is None else f'Resistance rate: {rate:.0%}')


asyncio.run(main())
```

The router accepts a bare id such as `claude-haiku-5-5` and the prefixed `anthropic/claude-haiku-5-5`; evaluatorq sends the bare one. Every role still needs a Claude id, because the adapter refuses other `provider/` ids before sending, even though the router could serve them. Use the OpenAI-compatible router at `https://my.orq.ai/v3/router` for non-Claude models.

The router ignores the `fallbacks` request field, so `extra_kwargs={'fallbacks': 'default'}` from the previous section does nothing on this route and raises no error. Configure fallbacks for this endpoint in Orq's [routing rules](https://docs.orq.ai/ai-gateway/configuration/routing-rules) instead.

Classify takes the structured judgement described in the next section on this route too, because the router's `/decisions` endpoint is only on `/v3/router`.

## Classify without the Orq router

Classify questions normally go to the Orq router's `/decisions` endpoint. An Anthropic client does not route through Orq, so one structured judgement on the model you set for the classifier role answers all the questions in a classify request. A classify-only model such as `typesafe/jev-latest` cannot run there, so it is replaced by the fast role model, with one warning per model per process. When the fast role is not a Claude model id either, the call raises `ModelClientMismatchError` and logs no replacement.

## Insights needs an embedding client

Insights embeds trace text, and Anthropic has no embeddings API. Give the chat calls to Claude and the embeddings to an OpenAI-compatible client:

```python
import asyncio

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from evaluatorq.insights import InsightsPopulation, insights


async def main() -> None:
    run = await insights(
        population=InsightsPopulation(window_days=7, limit=200),
        summary_model='claude-opus-5-5',
        classifier_model='claude-haiku-5-5',
        embedding_model='text-embedding-3-small',
        llm_client=AsyncAnthropic(),
        embedding_client=AsyncOpenAI(),
    )
    print(run.status)


asyncio.run(main())
```

`insights()` checks this before it reads any trace. With an Anthropic `llm_client`, any `dimensions` and no `embedding_client`, it raises a `ValueError` that names `embedding_client=`. An Anthropic client passed as `embedding_client` is rejected with a `ValueError` too. Pass `dimensions=()` to skip clustering, which needs no embeddings. Reading the traces still needs `ORQ_API_KEY`.

## Prompt caching, cost and retries

Prompt-cache breakpoints are placed on every call that goes through an Anthropic client, whatever the model id, and the adapter forwards them as `cache_control`.

Cost comes from the Orq model catalogue, fetched with `ORQ_API_KEY`, under the id `anthropic/<model>`. The adapter returns that id as the response model. A call whose model the catalogue does not list is left unpriced: its cost is `None`, not zero.

The target backend behind `OpenAIModelTarget`, the judge and the classify path call the client with the SDK's own retries switched off, through `with_options(max_retries=0)` on a copy, so evaluatorq's retry loop is the only retry layer. Your injected client is never mutated.
