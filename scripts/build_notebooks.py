"""Build the two tutorial notebooks shipped with this repository."""

from __future__ import annotations

import json
from base64 import b64encode
from pathlib import Path
from textwrap import dedent
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def markdown(source: str) -> dict[str, Any]:
    """Create a markdown notebook cell.

    Args:
        source: Markdown source for the cell.

    Returns:
        A notebook cell dictionary with normalized indentation.
    """
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip() + "\n",
    }


def code(source: str) -> dict[str, Any]:
    """Create an empty-output code notebook cell.

    Args:
        source: Python source for the cell.

    Returns:
        A notebook cell dictionary ready for execution.
    """
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip() + "\n",
    }


def notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap cells in a Jupyter notebook document.

    Args:
        cells: Ordered notebook cells.

    Returns:
        A version 4 Jupyter notebook document.
    """
    return {
        "cells": [
            dict(cell, id=f"cell-{index:02d}")
            for index, cell in enumerate(cells)
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


CREATIVE_BRIEF_CELLS = [
    markdown(
        """
        ## Start with your creative brief

        Enter the initial prompt for your shot in `STORY_IDEA`. Describe the subject, setting, and main action. The workflow will use your brief to write the scene and create separate prompts for the opening image and the video.

        **API use.** This cell stores your brief locally. The planning step sends it to Gemini later.
        """
    ),
    code(
        '''
        STORY_IDEA = ""  # Enter your initial prompt here.
        '''
    ),
]


STANDALONE_CELLS = [
    markdown(
        """
        # Approach 1 · Create a video clip with the Gemini APIs

        **Henry Ruiz and Margaret Maynard-Reid**  
        Prepared for **Content Creation Workflow with Google ADK**, presented at **Miami DevFest**.

        In this notebook, you’ll learn how to turn a creative brief into a screenplay and two visual prompts, generate a reference image with Nano Banana, and use that image to create a video clip with Gemini Omni. You’ll use direct API calls and see exactly what Python passes from one step to the next.
        """
    ),
    *CREATIVE_BRIEF_CELLS,
    markdown(
        """
        ## How the workflow fits together

        ```mermaid
        flowchart LR
            A[Story idea] -->|Gemini text| B[Script + two prompts]
            B -->|Nano Banana| C[Opening frame]
            B -->|Motion prompt| D[Gemini Omni]
            C --> D
            D --> E[Video clip]
        ```

        The opening frame establishes what the viewer sees first. The motion prompt describes what happens next. The video model receives both.
        """
    ),
    markdown(
        """
        ## Set up the writing, image, and video tools

        Install the project dependencies with `uv sync`, copy `.env.example` to `.env`, and add your Gemini API key.

        The model names below are kept together so they are easy to swap when your account uses a different preview or production model.

        **API use.** Loads the Gemini SDK, API key, and text, image, and video model settings. No request is sent.
        """
    ),
    code(
        '''
        import base64
        import mimetypes
        import os
        from io import BytesIO
        from pathlib import Path
        from tempfile import mkdtemp

        from dotenv import find_dotenv, load_dotenv
        from google import genai
        from google.genai import types
        from IPython.display import Image as NotebookImage
        from IPython.display import Markdown, Video as NotebookVideo, display
        from PIL import Image
        from pydantic import BaseModel, ConfigDict, Field

        load_dotenv(find_dotenv())

        TEXT_MODEL = "gemini-4-hydrogen"
        IMAGE_MODEL = "gemini-nano-banana-2.1"
        VIDEO_MODEL = "gemini-omni-1.2-flash"
        OUTPUT_ROOT = Path("outputs")
        OUTPUT_ROOT.mkdir(exist_ok=True)

        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY in .env before running this notebook.")
        '''
    ),
    markdown(
        """
        ## Write the scene

        The screenplay describes the action. Two prompts translate that scene into instructions for the visual models.

        - `reference_prompt` freezes the moment just before the action begins.
        - `video_prompt` describes what moves next, including camera motion and sound.

        **API use.** Defines a Gemini Interactions API request with a JSON schema for the screenplay and both prompts. Pydantic reads the response into a `ShotPlan`. This cell only defines the schema and function.
        """
    ),
    code(
        '''
        class ShotPlan(BaseModel):
            """Screenplay and visual prompts for a single continuous shot."""

            model_config = ConfigDict(str_strip_whitespace=True)

            script: str = Field(min_length=1, description="The screenplay and any spoken lines.")
            reference_prompt: str = Field(
                min_length=1,
                description="The opening frame, including subject, setting, framing, and lighting.",
            )
            video_prompt: str = Field(
                min_length=1,
                description="The action, camera movement, and sound after the opening frame.",
            )


        def generate_shot_plan(
            story_idea: str,
            model: str = TEXT_MODEL,
        ) -> ShotPlan:
            """Turn a creative brief into a structured shot plan.

            Args:
                story_idea: Creative brief for one continuous shot.
                model: Gemini text model name.

            Returns:
                Validated screenplay, reference prompt, and video prompt.

            Raises:
                RuntimeError: If the interaction returns no text.
                ValueError: If the response does not match the shot plan schema.
            """
            with genai.Client() as client:
                interaction = client.interactions.create(
                    model=model,
                    input=(
                        "Develop this brief into one short, continuous shot. "
                        "Keep the subject, props, setting, and lighting consistent.\\n\\n"
                        f"{story_idea}"
                    ),
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": ShotPlan.model_json_schema(),
                    },
                )

            if not interaction.output_text:
                raise RuntimeError(f"Interaction {interaction.id} returned no text.")
            return ShotPlan.model_validate_json(interaction.output_text)
        '''
    ),
    markdown(
        """
        ## Create the opening frame

        The reference prompt specifies the subject, setting, composition, and lighting of the first frame.

        **API use.** Defines a Gemini Interactions API call that sends `reference_prompt` to Nano Banana and saves the returned image as `reference.png`. The workflow calls this function later.
        """
    ),
    code(
        '''
        def generate_image(
            prompt: str,
            output_path: str,
            aspect_ratio: str = "16:9",
            model: str = IMAGE_MODEL,
        ) -> dict[str, str | None]:
            """Generate a reference image and save it as a PNG.

            Args:
                prompt: Visual description of the opening frame.
                output_path: New PNG path for the generated image.
                aspect_ratio: Requested image aspect ratio.
                model: Gemini image model name.

            Returns:
                Absolute image path and the Gemini interaction ID.

            Raises:
                ValueError: If `output_path` is not a PNG path.
                FileExistsError: If the destination already exists.
                RuntimeError: If the interaction returns no image data.
            """
            destination = Path(output_path).resolve()
            if destination.suffix.lower() != ".png":
                raise ValueError("The output path must end in .png.")
            if destination.exists():
                raise FileExistsError(destination)

            with genai.Client() as client:
                interaction = client.interactions.create(
                    model=model,
                    input=prompt,
                    response_format={"type": "image", "aspect_ratio": aspect_ratio},
                )

            image_data = getattr(interaction.output_image, "data", None)
            if not image_data:
                raise RuntimeError(f"Interaction {interaction.id} returned no image.")

            destination.parent.mkdir(parents=True, exist_ok=True)
            with (
                Image.open(BytesIO(base64.b64decode(image_data))) as image,
                destination.open("xb") as output,
            ):
                image.save(output, format="PNG")

            return {"image_path": str(destination), "interaction_id": interaction.id}
        '''
    ),
    markdown(
        """
        ## Bring the frame to life

        **API use.** Defines a Gemini Interactions API call to Gemini Omni. The function sends the saved PNG and the separate `video_prompt` describing the action, camera movement, and sound, then saves the returned MP4. The workflow calls this function later.
        """
    ),
    code(
        '''
        def generate_video(
            prompt: str,
            reference_image_path: str,
            output_path: str,
            aspect_ratio: str = "16:9",
            model: str = VIDEO_MODEL,
        ) -> dict[str, str | None]:
            """Generate one video shot from a local reference image.

            Args:
                prompt: Action, camera movement, and sound for the shot.
                reference_image_path: Existing image used as the opening frame.
                output_path: New MP4 path for the generated clip.
                aspect_ratio: Requested video aspect ratio.
                model: Gemini video model name.

            Returns:
                Absolute video path and the Gemini interaction ID.

            Raises:
                FileNotFoundError: If the reference image does not exist.
                ValueError: If the input is not a recognized image or output is not MP4.
                FileExistsError: If the destination already exists.
                RuntimeError: If the interaction returns no inline video data.
            """
            reference = Path(reference_image_path).resolve()
            if not reference.exists():
                raise FileNotFoundError(reference)

            mime_type, _ = mimetypes.guess_type(reference.name)
            if not mime_type or not mime_type.startswith("image/"):
                raise ValueError("Use a reference image with a recognized extension.")

            destination = Path(output_path).resolve()
            if destination.suffix.lower() != ".mp4":
                raise ValueError("The video output path must end in .mp4.")
            if destination.exists():
                raise FileExistsError(destination)

            with genai.Client(
                vertexai=False,
                http_options=types.HttpOptions(api_version="v1beta"),
            ) as client:
                interaction = client.interactions.create(
                    model=model,
                    input=[
                        {
                            "type": "image",
                            "mime_type": mime_type,
                            "data": base64.b64encode(reference.read_bytes()).decode("ascii"),
                        },
                        {
                            "type": "text",
                            "text": f"Use the image as the opening frame. {prompt}",
                        },
                    ],
                    generation_config={"video_config": {"task": "image_to_video"}},
                    response_format={
                        "type": "video",
                        "aspect_ratio": aspect_ratio,
                        "delivery": "inline",
                    },
                )

            video_data = getattr(interaction.output_video, "data", None)
            if not video_data:
                raise RuntimeError(f"Interaction {interaction.id} returned no video.")

            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as output:
                output.write(base64.b64decode(video_data))

            return {"video_path": str(destination), "interaction_id": interaction.id}
        '''
    ),
    markdown(
        """
        ## Put the shoot in order

        Python will ask for the screenplay and both prompts, check that all three are present, then hand the opening frame and motion prompt to Gemini Omni. Each take gets its own folder so you can compare the results.

        **API use.** Defines the order of the text, image, and video requests. Running this cell prepares the workflow locally.
        """
    ),
    code(
        '''
        def create_short_film(
            story_idea: str,
            output_dir: str | Path = OUTPUT_ROOT,
        ) -> dict[str, str]:
            """Turn one story idea into a script, reference image, and video.

            Args:
                story_idea: Creative premise for a single continuous shot.
                output_dir: Parent directory for a unique run folder.

            Returns:
                Run folder, screenplay, and paths to all saved artifacts.

            Raises:
                ValueError: If the text model returns an incomplete plan.
                RuntimeError: If a model returns no requested media.
            """
            output_root = Path(output_dir).resolve()
            output_root.mkdir(parents=True, exist_ok=True)
            run_dir = Path(mkdtemp(prefix="standalone-", dir=output_root))

            plan = generate_shot_plan(story_idea)

            script_path = run_dir / "script.txt"
            script_path.write_text(plan.script, encoding="utf-8")

            reference = generate_image(
                prompt=plan.reference_prompt,
                output_path=str(run_dir / "reference.png"),
            )
            clip = generate_video(
                prompt=plan.video_prompt,
                reference_image_path=str(reference["image_path"]),
                output_path=str(run_dir / "film.mp4"),
            )

            return {
                "run_dir": str(run_dir),
                "script": plan.script,
                "script_path": str(script_path),
                "reference_image_path": str(reference["image_path"]),
                "video_path": str(clip["video_path"]),
            }
        '''
    ),
    markdown(
        """
        ## Run the workflow

        Run this cell to generate the screenplay, opening frame, and clip from the brief you entered above.

        **API use.** Makes three live Gemini Interactions API requests that can incur charges. The text model turns your brief into a shot plan, Nano Banana generates the image from `reference_prompt`, and Gemini Omni generates the clip from that image and `video_prompt`.
        """
    ),
    code(
        '''
        if not STORY_IDEA.strip():
            raise ValueError("Enter your creative brief in STORY_IDEA near the top.")

        film = create_short_film(STORY_IDEA)
        film
        '''
    ),
    markdown(
        """
        ## Review the generated content

        Read the screenplay, look at the still, then play the clip. Check that the first frame establishes the subject and setting, and that the motion follows from that frame. Rerun this cell to replay the saved clip.

        **API use.** Jupyter displays the saved content locally. No Gemini request is sent.
        """
    ),
    code(
        '''
        display(Markdown(f"### Screenplay\\n\\n{film['script']}"))
        display(NotebookImage(filename=film["reference_image_path"], width=640))
        display(
            NotebookVideo(
                filename=film["video_path"],
                embed=True,
                mimetype="video/mp4",
                width=640,
            )
        )
        '''
    ),
    markdown(
        """
        ## Decide what to revise

        Find the first step where the result diverges from your brief. Revise the screenplay for changes to the action, the image prompt for changes to framing or appearance, or the motion prompt for changes to timing or camera movement. [Notebook 2](2_agent_pipeline.ipynb) shows how to review that plan with ADK agents before rendering.
        """
    ),
]


AGENT_CELLS = [
    markdown(
        """
        # Approach 2 · Producing a short film with ADK agents

        **Henry Ruiz and Margaret Maynard-Reid** · **Content Creation Workflow with Google ADK**, Miami DevFest.

        A fox finds a lantern in a foggy forest. That’s all you have at first. What should the audience see before the lantern lights up? What should they hear? In this walkthrough, you’re the producer turning that idea into an 18-second film. You make the creative calls while an ADK crew takes the story from an opening idea to a finished cut.
        """
    ),
    markdown(
        """
        ## What is ADK?

        Google’s **Agent Development Kit (ADK)** is a framework for building and running AI agents. An **agent** uses a model and instructions to do a job. You can give it tools when it needs to call code or use an API. A **workflow** defines how work moves between stages, including when to ask a person for input. In this demo, ADK Web gives you a chat interface and a trace for following those decisions.

        ### Create a basic scene-ideas agent

        Create a folder named `scene_ideas` at the repository root. Save this example as `scene_ideas/agent.py`.

        ```python
        from google.adk.agents import Agent

        root_agent = Agent(
            name="scene_ideas",
            model="gemini-flash-latest",
            instruction=(
                "Help a film producer brainstorm opening scenes. "
                "Given a story idea, suggest three distinct opening shots. "
                "Describe what the audience sees and hears in each shot."
            ),
        )
        ```

        ADK loads `root_agent` as the entry point. The `name` identifies the agent, `model` selects the model, and `instruction` describes the job and expected response.

        Once Gemini access is configured, start ADK Web from the repository root with `uv run adk web .` and select **scene_ideas**. Try “A fox finds a lantern in a foggy forest.” If one of the opening shots catches your eye, use it as creative direction when you brief the production crew below.

        [ADK Python quickstart](https://adk.dev/get-started/python/)
        """
    ),
    markdown(
        """
        ## From a fox in the fog to a finished cut

        **The brief starts with a picture.** You attach a reference image of the fox in a blue-gray forest and describe how it finds a lantern. The Movie Brief Reader has the setting and the action, but the crew still needs to know how long the film should run and whether anyone speaks. You reply, “18 seconds, with narration and no character dialogue.” Now the Screenwriter has a brief to work from.

        **You catch a pacing problem on the page.** Imagine the first draft shows the lantern glowing in the opening shot. You want the audience to discover it with the fox, so you answer **no** at the approval prompt and give one note: “Keep the lantern dark until the second shot.” The Screenwriter revises the draft and asks you to review it again. When the reveal lands where you want it, you answer **yes**.

        **The approved reveal becomes a shot plan.** The Storyboard agent turns the screenplay into two nine-second clips. The first can end with the fox’s paw just above the dark lantern. The second can pick up from the same pose as the lantern lights and warms the fog. That continuity detail gives Cinematography a concrete instruction about what must match across the cut.

        **You watch the cut.** Cinematography uses the shot plan and reference image to render the clips in order and join them into an MP4. Now you can watch the reveal as the audience would. If the cut feels abrupt, you can open the individual clips and compare where the fox ends one shot and starts the next.

        The late reveal began as your note on a draft and became a specific instruction for the next two agents. That’s the benefit of dividing the work: you can make a story decision while it’s still a script edit, before it becomes a video rerender.
        """
    ),
    dict(
        markdown(
            """
            ## Follow the production workflow

            ![Workflow showing the reference-image check, brief clarification and screenplay revision loops, followed by storyboard, cinematography, and MP4 output](attachment:production-workflow.svg)

            In the diagram, your note about the lantern follows the **Revise** loop back to the Screenwriter. Only the approved screenplay moves on to Storyboard and Cinematography.

            Based on the [Production workflow](agents/production_workflow/agent.py) and [Screenwriter workflow](agents/screenwriter_workflow/agent.py).
            """
        ),
        attachments={
            "production-workflow.svg": {
                "image/svg+xml": b64encode(
                    (ROOT / "assets" / "production-workflow.svg").read_bytes()
                ).decode("ascii")
            }
        },
    ),
    markdown(
        """
        ## Run the demo in ADK Web

        Install the project dependencies and configure Gemini access using the [README](README.md#quick-start). Run the following command in a terminal from the repository root.

        ```bash
        uv run adk web .
        ```

        Open the URL printed in the terminal and select **agents.production_workflow**. Attach a reference image and try this brief.

        > Make an 18-second short film about a fox that finds a lantern in a foggy forest. Use narration and no character dialogue. Save the lantern’s glow for the second shot.

        That brief uses **narrative** mode. For your own film, choose **dialogue** for character speech or **mixed** for both. You can also specify the language, genre, or visual style.

        Reply to the crew’s questions and review the screenplay for story and timing. Choose **no** to send revision notes or **yes** to clear the draft for production. When rendering finishes, open **output_videos/combined_movie.mp4** to review the cut. The individual clips are in the same folder.
        """
    ),
]


def write_notebook(path: Path, cells: list[dict[str, Any]]) -> None:
    """Write one generated notebook to disk.

    Args:
        path: Destination notebook path.
        cells: Ordered notebook cells.
    """
    path.write_text(json.dumps(notebook(cells), indent=1) + "\n", encoding="utf-8")


def main() -> None:
    """Generate both tutorial notebooks."""
    write_notebook(ROOT / "1_standalone_pipeline.ipynb", STANDALONE_CELLS)
    write_notebook(ROOT / "2_agent_pipeline.ipynb", AGENT_CELLS)


if __name__ == "__main__":
    main()
