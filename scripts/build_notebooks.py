"""Build the two tutorial notebooks shipped with this repository."""

from __future__ import annotations

import json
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
        # Approach 2 · Create a video clip with Google ADK agents

        **Henry Ruiz and Margaret Maynard-Reid**  
        Prepared for **Content Creation Workflow with Google ADK**, presented at **Miami DevFest**.

        In this notebook, you’ll learn how to use Google ADK agents to turn a creative brief into a shot plan, review the screenplay and prompts before production, and give a production agent access to a tool that creates the reference image and video in order.
        """
    ),
    *CREATIVE_BRIEF_CELLS,
    markdown(
        """
        ## Follow the brief through the crew

        ```mermaid
        flowchart TD
            A[Story idea] --> P[Producer agent]
            P --> W[Screenwriter agent]
            P --> S[Shot designer agent]
            W --> P
            S --> P
            P --> H{Human approves plan?}
            H -->|Revise| P
            H -->|Approve| R[Production agent]
            R --> I[Image generation tool]
            I --> V[Video generation tool]
            V --> O[Saved film assets]
        ```

        The crew works from one brief. The screenwriter drafts the scene, the shot designer turns it into two prompts, and the producer brings them back for your review.
        """
    ),
    markdown(
        """
        ## Set up the crew’s workspace

        This notebook uses the same `.env` file and media APIs as the standalone version. Google ADK adds agents, sessions, tool calls, and event tracing around them.

        **API use.** Loads the Gemini SDK and Google ADK, reads the API key, and sets the model names. No request is sent.
        """
    ),
    code(
        '''
        import base64
        import json
        import mimetypes
        import os
        from io import BytesIO
        from pathlib import Path
        from tempfile import mkdtemp

        from dotenv import find_dotenv, load_dotenv
        from google import genai
        from google.adk.agents import Agent
        from google.adk.models.google_llm import Gemini
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.adk.tools.agent_tool import AgentTool
        from google.genai import types
        from IPython.display import Image as NotebookImage
        from IPython.display import Markdown, Video as NotebookVideo, display
        from PIL import Image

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
        ## Prepare the image and video tools

        **API use.** Defines two Gemini Interactions API calls for use in production. Nano Banana takes the reference prompt and returns an opening image. Gemini Omni takes that saved image and the video prompt and returns a clip. Running this cell only defines the functions.
        """
    ),
    code(
        '''
        def generate_image(
            prompt: str,
            output_path: str,
            aspect_ratio: str = "16:9",
        ) -> dict[str, str | None]:
            """Generate an opening-frame reference and save it as a PNG.

            Args:
                prompt: Visual description of character, setting, framing, and light.
                output_path: New PNG path supplied by the workflow.
                aspect_ratio: Requested image aspect ratio.

            Returns:
                Absolute image path and the Gemini interaction ID.

            Raises:
                ValueError: If `output_path` is not a PNG path.
                FileExistsError: If the destination already exists.
                RuntimeError: If Gemini returns no image data.
            """
            destination = Path(output_path).resolve()
            if destination.suffix.lower() != ".png":
                raise ValueError("The output path must end in .png.")
            if destination.exists():
                raise FileExistsError(destination)

            with genai.Client() as client:
                interaction = client.interactions.create(
                    model=IMAGE_MODEL,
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


        def generate_video(
            prompt: str,
            reference_image_path: str,
            output_path: str,
            aspect_ratio: str = "16:9",
        ) -> dict[str, str | None]:
            """Generate one video shot from an approved reference image.

            Args:
                prompt: Action, camera movement, and sound for the shot.
                reference_image_path: Existing image used as the opening frame.
                output_path: New MP4 path supplied by the workflow.
                aspect_ratio: Requested video aspect ratio.

            Returns:
                Absolute video path and the Gemini interaction ID.

            Raises:
                FileNotFoundError: If the reference image does not exist.
                ValueError: If the input is not an image or output is not MP4.
                FileExistsError: If the destination already exists.
                RuntimeError: If Gemini returns no inline video data.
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
                    model=VIDEO_MODEL,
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
        ## Cast the producer, screenwriter, and shot designer

        The screenwriter plans the action and how the shot ends. The shot designer turns that draft into an opening-frame prompt and a motion prompt. The producer calls those two agents in order and returns their combined plan.

        **API use.** Configures three ADK agents to use the Gemini Interactions API for text generation. ADK's `AgentTool` lets the producer call the two specialists. No model request runs during setup.
        """
    ),
    code(
        '''
        interaction_model = Gemini(model=TEXT_MODEL, use_interactions_api=True)

        screenwriter_agent = Agent(
            name="screenwriter",
            model=interaction_model,
            description="Writes a concise screenplay for one continuous microfilm shot.",
            instruction=(
                "Turn the supplied story idea into a vivid screenplay lasting only a few seconds. "
                "Keep one clear emotional beat, one location, and one continuous action. "
                "Return only the screenplay text."
            ),
        )

        shot_designer_agent = Agent(
            name="shot_designer",
            model=interaction_model,
            description="Turns an approved screenplay into consistent image and motion prompts.",
            instruction=(
                "Create exactly two labeled prompts from the screenplay. "
                "REFERENCE_PROMPT describes the opening frame before movement begins. "
                "VIDEO_PROMPT describes only the following action, camera movement, and sound. "
                "Repeat important character, prop, lighting, and setting details so the prompts agree."
            ),
        )

        producer_agent = Agent(
            name="producer",
            model=interaction_model,
            description="Coordinates the screenplay and shot-design specialists.",
            instruction=(
                "For every story idea, call the screenwriter first. Then pass its complete screenplay "
                "to the shot designer. Return only a JSON object with three non-empty string fields: "
                "script, reference_prompt, and video_prompt. Use the shot designer's prompts verbatim."
            ),
            tools=[
                AgentTool(agent=screenwriter_agent),
                AgentTool(agent=shot_designer_agent),
            ],
        )
        '''
    ),
    markdown(
        """
        ## Listen in on the production meeting

        This cell sets up the ADK runner. When the producer calls a specialist, the notebook prints the call so you can see how the screenplay becomes a shot plan. The session keeps the conversation available for follow-up notes while the kernel is running.

        **API use.** Defines how to use ADK’s `Runner` to send a message to an agent and read its events. The runner sends Gemini requests when a later cell invokes it.
        """
    ),
    code(
        '''
        def print_tool_events(event: object) -> None:
            """Print function calls and responses found on an ADK event.

            Args:
                event: ADK event emitted by the runner.
            """
            content = getattr(event, "content", None)
            if not content or not content.parts:
                return

            for part in content.parts:
                function_call = getattr(part, "function_call", None)
                function_response = getattr(part, "function_response", None)
                if function_call:
                    print(f"🔧 {function_call.name}: {function_call.args}")
                if function_response:
                    print(f"✅ {function_response.name}: {function_response.response}")


        async def call_agent(
            agent: Agent,
            query: str,
            app_name: str,
            session_id: str,
            session_service: InMemorySessionService,
            user_id: str = "film_maker",
        ) -> str:
            """Run one ADK agent turn and return its final text.

            Args:
                agent: Root ADK agent to run.
                query: User message for the turn.
                app_name: Application namespace for the runner.
                session_id: Session identifier to create or reuse.
                session_service: In-memory session store.
                user_id: User identifier that owns the session.

            Returns:
                Final text emitted by the agent.

            Raises:
                RuntimeError: If the agent escalates or returns no final text.
            """
            session = await session_service.get_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
            )
            if session is None:
                await session_service.create_session(
                    app_name=app_name,
                    user_id=user_id,
                    session_id=session_id,
                )

            runner = Runner(
                agent=agent,
                app_name=app_name,
                session_service=session_service,
            )
            message = types.Content(role="user", parts=[types.Part(text=query)])
            final_text: str | None = None

            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=message,
            ):
                print_tool_events(event)
                if event.actions.escalate:
                    raise RuntimeError(event.error_message or "The agent escalated the run.")
                if event.is_final_response() and event.content and event.content.parts:
                    text = "".join(part.text or "" for part in event.content.parts).strip()
                    if text:
                        final_text = text

            if final_text is None:
                raise RuntimeError("The agent returned no final response.")
            return final_text
        '''
    ),
    markdown(
        """
        ## Generate the shot plan

        Run this cell to turn the brief above into a screenplay, a reference prompt for the opening image, and a video prompt for the following action. Check that the motion starts where the opening frame leaves off.

        **API use.** ADK runs the producer and its specialists through live Gemini Interactions API text calls. Their output is a shot plan for review. Image and video calls happen during production.
        """
    ),
    code(
        '''
        APPROVE_PLAN = False
        production_plan = None
        if not STORY_IDEA.strip():
            raise ValueError("Enter your creative brief in STORY_IDEA near the top.")

        planning_sessions = InMemorySessionService()
        plan_text = await call_agent(
            agent=producer_agent,
            query=STORY_IDEA,
            app_name="microfilm_planning",
            session_id="shot_planning",
            session_service=planning_sessions,
        )
        plan_text = plan_text.strip()
        if plan_text.startswith("```") and plan_text.endswith("```"):
            plan_text = plan_text.partition("\\n")[2].removesuffix("```").strip()
        draft_plan = json.loads(plan_text)
        sections = {
            "script": "Screenplay",
            "reference_prompt": "Reference image prompt",
            "video_prompt": "Video prompt",
        }
        if not isinstance(draft_plan, dict) or any(
            not isinstance(draft_plan.get(key), str) or not draft_plan[key].strip()
            for key in sections
        ):
            raise ValueError("The producer did not return a complete shot plan.")
        production_plan = draft_plan
        for key, heading in sections.items():
            display(Markdown(f"### {heading}\\n\\n{production_plan[key]}"))
        '''
    ),
    markdown(
        """
        ## Give the crew a note or green-light the shot

        Keep `APPROVE_PLAN` at `False` while you review. To revise the plan, edit the brief near the top, run that cell, then regenerate the plan. Generating a plan resets approval.

        When you’re happy with the plan, set `APPROVE_PLAN` to `True` and run this cell before moving on to the billable media steps.

        **API use.** Records your approval locally. No agent or model runs in this cell.
        """
    ),
    code(
        '''
        APPROVE_PLAN = False

        if not APPROVE_PLAN:
            print("Plan is waiting for approval. No image or video was generated.")
        '''
    ),
    markdown(
        """
        ## Brief the production agent

        The production agent calls a tool that uses the approved plan. Python passes `reference_prompt` directly to Nano Banana. Once the PNG is saved, Python passes its path and `video_prompt` to Gemini Omni.

        **API use.** Defines an ADK agent with access to one rendering tool. The tool uses the approved prompts for both Gemini Interactions API media requests. This cell only defines the agent setup.
        """
    ),
    code(
        '''
        def make_production_agent(plan: dict[str, str], run_dir: Path) -> Agent:
            """Create a production agent with a tool bound to an approved shot plan.

            Args:
                plan: Validated plan containing the reference and video prompts.
                run_dir: Fresh directory for the generated image and video.

            Returns:
                An ADK agent that can render the approved shot.
            """
            reference_prompt = plan["reference_prompt"]
            video_prompt = plan["video_prompt"]

            def render_approved_shot() -> dict[str, str]:
                """Render the approved shot and return the saved image and video paths."""
                image_path = str(run_dir / "reference.png")
                video_path = str(run_dir / "film.mp4")
                generate_image(prompt=reference_prompt, output_path=image_path)
                generate_video(
                    prompt=video_prompt,
                    reference_image_path=image_path,
                    output_path=video_path,
                )
                return {"image_path": image_path, "video_path": video_path}

            return Agent(
                name="production_manager",
                model=interaction_model,
                description="Renders one approved shot.",
                instruction="Call render_approved_shot once and report the saved files.",
                tools=[render_approved_shot],
            )
        '''
    ),
    markdown(
        """
        ## Roll camera on the approved shot

        Run this cell to send the approved plan to production. The crew’s take goes in a fresh folder under `outputs/`, with the opening frame and clip saved together.

        **API use.** With approval, ADK makes a live Gemini text call to the production agent. Its tool calls Nano Banana with `reference_prompt`, then Gemini Omni with the generated image and `video_prompt`. These requests can incur charges.
        """
    ),
    code(
        '''
        rendered_film: dict[str, str] | None = None

        if APPROVE_PLAN:
            if production_plan is None:
                raise ValueError("Generate and review a shot plan before rendering.")
            run_dir = Path(mkdtemp(prefix="agents-", dir=OUTPUT_ROOT.resolve()))
            reference_path = run_dir / "reference.png"
            video_path = run_dir / "film.mp4"

            production_sessions = InMemorySessionService()
            production_report = await call_agent(
                agent=make_production_agent(production_plan, run_dir),
                query="Render the approved shot.",
                app_name="microfilm_production",
                session_id=run_dir.name,
                session_service=production_sessions,
            )
            rendered_film = {
                "run_dir": str(run_dir),
                "reference_image_path": str(reference_path),
                "video_path": str(video_path),
                "report": production_report,
            }
            display(Markdown(production_report))
        '''
    ),
    markdown(
        """
        ## Screen the crew’s take

        This cell checks that the still and clip exist, then displays them in order. Check that the clip opens as planned and that the action, camera movement, and ending follow the approved prompts.

        **API use.** Jupyter reads and displays the saved PNG and MP4 locally. No Gemini request is sent.
        """
    ),
    code(
        '''
        if rendered_film is not None:
            image_path = Path(rendered_film["reference_image_path"])
            video_path = Path(rendered_film["video_path"])
            if not image_path.exists() or not video_path.exists():
                raise FileNotFoundError("The production agent did not create both expected files.")

            display(NotebookImage(filename=str(image_path), width=640))
            display(
                NotebookVideo(
                    filename=str(video_path),
                    embed=True,
                    mimetype="video/mp4",
                    width=640,
                )
            )
        else:
            print("Approve and run the production cells when you are ready for the premiere.")
        '''
    ),
    markdown(
        """
        ## Compare the two takes

        If you ran [Notebook 1](1_standalone_pipeline.ipynb) with the same brief, compare the clips and the plans behind them. Look at which creative decisions each workflow makes visible and where you would give feedback before the next render.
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
