# Content Creation Workflow with Google ADK

Companion repository for **Content Creation Workflow with Google ADK**, presented at **Miami DevFest** by **Henry Ruiz** and **Margaret Maynard-Reid**.

The talk follows a short film from the first story idea to the finished cut. It compares two ways of coordinating Gemini text, image, and video models.

1. A fixed Python pipeline that calls the Gemini APIs directly.
2. An ADK Web workflow where you act as producer. You set the brief and approve the screenplay, then specialist agents plan, render, and assemble the film.

## Choose your path

| Notebook | Approach | Best for |
| --- | --- | --- |
| [`1_standalone_pipeline.ipynb`](1_standalone_pipeline.ipynb) | Direct API calls in a fixed sequence | Learning the media stack and keeping orchestration explicit |
| [`2_agent_pipeline.ipynb`](2_agent_pipeline.ipynb) | Producer walkthrough in ADK Web | Setting the brief, reviewing the screenplay, and following the handoffs through the finished cut |

Use the same story idea in both demos to compare how the creative decisions are made.

## What the demo creates

The standalone workflow writes `script.txt`, `reference.png`, and `film.mp4` to a run folder under `outputs/`. The ADK Web workflow accepts a reference image and writes individual clips and `combined_movie.mp4` under `output_videos/`.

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

Start with the standalone notebook and enter a creative brief in `STORY_IDEA` near the top. The second notebook explains the agent workflow and shows how to try the same brief in ADK Web.

### Run the agents in ADK Web

Install FFmpeg and make sure both `ffmpeg` and `ffprobe` are on your `PATH` for video assembly. Run the following command from the repository root.

```bash
uv run adk web .
```

1. Open the URL printed in the terminal and select `agents.production_workflow`.
2. Attach a reference image and provide a story description, target runtime, and audio direction. Choose **narrative** for narration, **dialogue** for character speech, or **mixed** for both.
3. Answer any questions about the brief. Review the screenplay for story, pacing, and tone. Reply **no** to send revision notes or **yes** to clear the draft for production.
4. Open `output_videos/combined_movie.mp4` to review the finished cut. The individual clips are in the same folder.

## Models used in the talk

The standalone notebook uses these models:

- `gemini-4-hydrogen` for writing and agent reasoning;
- `gemini-nano-banana-2.1` for the opening-frame image; and
- `gemini-omni-1.2-flash` for image-to-video generation.

These models may require preview access and can incur usage charges. The ADK Web demo configures its models under `agents/`.

## What the producer hands off

The Movie Brief Reader gathers the creative requirements so the Screenwriter can draft a timed script. You decide when that draft is ready. After approval, the Storyboard agent turns the screenplay into a shot plan with continuity notes for each cut. The Cinematography agent uses the plan and the original reference image to render the clips in order and join them into the finished movie.

Each handoff gives the next agent a specific deliverable. Reviewing story and timing at the screenplay stage helps avoid paying to rerender clips for changes that could have been made in the draft.

[View the production workflow diagram](assets/production-workflow.svg).

## Repository layout

```text
.
├── 1_standalone_pipeline.ipynb
├── 2_agent_pipeline.ipynb
├── agents/
├── assets/
│   └── production-workflow.svg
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

Live generation requires Gemini credentials, model access, time, and quota. Check the notebook files offline with:

```bash
uv run python -m py_compile scripts/build_notebooks.py
uv run python -m jupyter nbconvert --to notebook --stdout 1_standalone_pipeline.ipynb >/dev/null
uv run python -m jupyter nbconvert --to notebook --stdout 2_agent_pipeline.ipynb >/dev/null
```

Before presenting, check that the standalone notebook writes to `outputs/` and ADK Web writes to `output_videos/`.

## Safety and cost notes

- The standalone notebook generates media as soon as its premiere cell runs.
- In ADK Web, approving the screenplay allows the workflow to proceed to video generation.
- Do not commit `.env`, notebook checkpoints, generated media, or local IDE settings.

## License

No open-source license has been selected yet. Add the chosen license before publishing the repository for reuse or accepting external contributions.
