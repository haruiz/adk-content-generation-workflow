# Content Creation Workflow with Google ADK

Companion repository for **Content Creation Workflow with Google ADK**, presented at **Miami DevFest** by **Henry Ruiz** and **Margaret Maynard-Reid**.

The talk follows one tiny film—from a story idea to a generated video—to compare two ways of coordinating Gemini text, image, and video models:

1. a fixed Python pipeline that calls the standalone APIs directly; and
2. a Google Agent Development Kit (ADK) workflow where specialist agents plan the creative handoffs and tools render the approved result.

## Choose your path

| Notebook | Approach | Best for |
| --- | --- | --- |
| [`1_standalone_pipeline.ipynb`](1_standalone_pipeline.ipynb) | Direct API calls in a fixed sequence | Learning the media stack and keeping orchestration explicit |
| [`2_agent_pipeline.ipynb`](2_agent_pipeline.ipynb) | ADK agents plus image and video tools | Role-based revisions, visible handoffs, and human approval before rendering |

Both notebooks tell the same story so the orchestration—not the prompt—stays at the center of the comparison.

## What the demo creates

Each completed run writes a unique folder under `outputs/` containing:

- `script.txt` in the standalone workflow;
- `reference.png`, the approved opening frame; and
- `film.mp4`, the generated video clip.

Generated media is intentionally ignored by Git. It can be large, costly to reproduce, and may contain local creative experiments.

## Quick start

### 1. Install the environment

This project uses Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 2. Configure Gemini access

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder:

```dotenv
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

The `.env` file is ignored by Git. Never commit a real API key.

### 3. Open the notebooks

```bash
uv run jupyter lab
```

Start with the standalone notebook and enter a creative brief in `STORY_IDEA` near the top. Use that same brief in the agent notebook to see which responsibilities move from Python into ADK.

## Models used in the talk

The notebooks currently name these models:

- `gemini-4-hydrogen` for writing and agent reasoning;
- `gemini-nano-banana-2.1` for the opening-frame image; and
- `gemini-omni-1.2-flash` for image-to-video generation.

These models may require preview access and can incur usage charges. Model availability varies by account, so update the constants near the top of each notebook when your environment uses a different compatible model.

## How the two approaches differ

The standalone workflow is a dependable production line: text → image → video. Python owns every transition, which makes failures and reruns easy to reason about.

The agent workflow introduces a small creative crew:

- a screenwriter develops the emotional beat;
- a shot designer separates the opening frame from the following motion;
- a producer coordinates their handoff; and
- a production agent calls media tools only after human approval.

That extra structure is useful when feedback should return to one role without restarting every creative decision.

## Repository layout

```text
.
├── 1_standalone_pipeline.ipynb
├── 2_agent_pipeline.ipynb
├── scripts/
│   └── build_notebooks.py
├── .env.example
├── pyproject.toml
└── uv.lock
```

`scripts/build_notebooks.py` is the source used to generate both clean, output-free notebooks. Run it after editing the notebook narrative in that file:

```bash
uv run python scripts/build_notebooks.py
```

## Validate before the talk

The notebooks make live API calls, so a full top-to-bottom run requires valid credentials, model access, time, and quota. The repository can still be checked offline with:

```bash
uv run python scripts/build_notebooks.py
uv run python -m py_compile scripts/build_notebooks.py
uv run python -m jupyter nbconvert --to notebook --stdout 1_standalone_pipeline.ipynb >/dev/null
uv run python -m jupyter nbconvert --to notebook --stdout 2_agent_pipeline.ipynb >/dev/null
```

Before presenting, run each live generation path once and confirm the expected files appear under `outputs/`.

## Safety and cost notes

- The standalone notebook generates media as soon as its premiere cell runs.
- The agent notebook defaults to `APPROVE_PLAN = False`; set it to `True` only after reviewing the plan.
- Every run uses a new folder to avoid silently overwriting previous work.
- Do not commit `.env`, notebook checkpoints, generated media, or local IDE settings.

## License

No open-source license has been selected yet. Add the chosen license before publishing the repository for reuse or accepting external contributions.
