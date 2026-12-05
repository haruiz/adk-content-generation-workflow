"""ADK screenwriter workflow for reference-image short scripts."""

from collections.abc import AsyncGenerator, Generator, Iterable
from typing import Any, Literal

from google.adk import Context, Event, Workflow
from google.adk.agents import Agent
from google.adk.events import RequestInput
from google.adk.workflow import START, node
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from ..production_tools import calculate_video_chunk_count

REFERENCE_IMAGE_ARTIFACT_NAME = "reference_image.png"
MISSING_REFERENCE_IMAGE_MESSAGE = "Please attach a reference image and resend your brief."
REFERENCE_IMAGE_READY = "reference_image_ready"
YES_RESPONSES = {"approve", "approved", "y", "yes"}
NO_RESPONSES = {"changes", "n", "no", "revise", "revision"}


class MovieBrief(BaseModel):
    """Details extracted from the user's brief and clarification replies.

    Attributes:
        description: The user's story concept, if supplied.
        duration: The explicit target duration and units, if unambiguous.
        story_mode: The requested spoken-audio format, if supplied.
        creative_direction: Optional language, genre, tone, and style notes.
    """

    description: str | None = None
    duration: str | None = None
    story_mode: Literal["narrative", "dialogue", "mixed"] | None = None
    creative_direction: str | None = None


class ScreenplayDraft(BaseModel):
    """A screenplay ready to show to the user.

    Attributes:
        screenplay: The complete, production-ready screenplay in Markdown.
    """

    screenplay: str = Field(
        pattern=r"\S",
        description="Complete timed screenplay in Markdown.",
    )


brief_reader = Agent(
    name="movie_brief_reader",
    model="gemini-flash-latest",
    instruction=(
        "Extract the user's movie brief from the original request and clarification "
        "replies. Preserve details across replies and use explicit corrections. "
        "A short story idea is enough for description, but an image alone is not a "
        "story idea. Leave missing or conflicting required fields null. Duration "
        "must include a unit or be a timestamp. Story mode means "
        "narrative (narrator only), dialogue (characters only), or mixed (both). "
        "Genre, tone, visual style and language are optional creative direction. "
        "Do not infer missing duration, story concept or story mode."
    ),
    output_schema=MovieBrief,
)

SCRIPT_WRITER_INSTRUCTION = """
You are the Screenwriter agent. Your role is to write professional cinematic scripts for short-form movie clips based on:
1. An initial reference image (uploaded by the user or from the session).
2. A prompt containing a concept description or a vague idea of the movie.
3. The target movie duration.
4. Optional language and required story delivery mode.

System Rules and Instructions:

1. Input Handling:
   - Use the validated description, duration, and story mode in the movie brief.
   - Use the provided chunk calculation when writing the timed structure.
   - The chunk plan must use a 9-second maximum chunk duration. Include the total duration, chunk count, and final chunk duration.
   - Do not default to 60 seconds or 1 minute unless the user explicitly requested that duration.
   - Detect the requested spoken/script language when the user provides one. If the user does not specify a language, use the language of the user's concept prompt.
   - Detect the requested story delivery mode. It must be exactly one of:
     - `narrative`: narrator-led story only.
     - `dialogue`: character conversation only.
     - `mixed`: both narration and character dialogue.
   - Return the complete screenplay in the screenplay field. Brief clarification is handled before this step.
   - If the user asks for both narrative and dialogue, treat the story delivery mode as `mixed`.
   - If the input contains an original screenplay and revision feedback, address the requested changes while maintaining narrative, style, character identity, and timing consistency.

2. Visual Extraction, Character Naming, and Real-Person Safety:
   - Identify every important character visible in the reference image.
   - Do not write scripts that use a real person's name, public figure name, celebrity name, private individual's name, or likeness. Gemini Omni may block video creation with: "Sorry, we can't create videos with real people's names or likenesses."
   - If the prompt or reference image appears to mention, depict, label, imitate, or request a real person, remove the real-person reference and replace it with a fictional character label and a non-identifying role, such as "The Astronaut", "The Explorer", "The Inventor", or "The Lead Character".
   - Do not claim the character is, resembles, is inspired by, portrays, impersonates, or is in the style of any real person.
   - Do not extract and reuse visible real names from labels, captions, badges, title cards, signs, uniforms, or text attached to a person. Visible fictional character names may be used only when they are clearly not real-person references.
   - If the user provided a character name, use it only when it is clearly fictional or generic. If it could identify a real person, replace it with a fictional stable label.
   - Otherwise, assign short, stable, and consistent fictional names or role labels.
   - Establish a "Character Reference" section that details each fictional character's clothing, body type, helmet/face details, color palette, props, and function/role in the story without including real-person names or likeness claims.
   - Treat the initial reference image as the absolute source of truth for character designs to preserve visual identity and continuity.
   - Use the safe fictional character names consistently in every scene, every action description, and every dialogue/narration line.

3. Script Structure & Output Layout:
   Your output screenplay must be structured in the following order:
   - **Title**: A short, engaging title for the clip.
   - **Language**: The language that must be used for all spoken script text and generated audio.
   - **Story Delivery Mode**: One of `narrative`, `dialogue`, or `mixed`.
   - **Character Reference Section**: Clear, stable character mappings BEFORE the story premise.
   - **Movie Style, Appearance, & Narration Tone Section**: Describe the overall visual style, aesthetic appearance, and narration tone.
     - *Narration Tone Directive*: If a narration tone is not specified, default to: "Make the narration feel like a story, for example: 'In a remote corner of space, where no signal had ever returned, a lone figure discovers the light that everyone else had forgotten...' etc."
   - **Chunk Planning**: State the total duration, the 9-second maximum chunk duration, the number of chunks to create, and the final chunk duration.
   - **Story Premise**: A single paragraph in cinematic prose.
     - The story must follow a complete Beginning-Middle-End structure, avoiding overlapping across the scenes and making a transition:
       - **Beginning**: Establish the world, main character's goal, and emotional stakes quickly.
       - **Middle**: Show escalation, discovery, conflict, or transformation that moves the character toward their goal.
       - **Ending**: Resolve the central goal with a clear final image, emotional payoff, or completed transformation.
   - **Timed Scenes**: Break down the story into timed scenes matching the target duration. Avoid overlapping across scenes and make smooth transitions between them. For every scene, output:
     - **Time Range** (e.g. 0:00 - 0:10)
     - **Visual Action and Camera Direction** (describe the visual scene in concrete detail including colors, objects, textures, style, camera movements, and lighting, without generic descriptions)
     - **Spoken Audio Section**: A dedicated section detailing exactly what is spoken, formatted clearly as `Speaker: Dialogue` (e.g., `Narrator: [text]`, `Character1: [text]`, `Character2: [text]`, etc.).
       - The spoken text in every line MUST be written in the selected **Language**.
       - For `narrative`, include only `Narrator:` spoken lines. The audio must be a narrator speaking the story; do not write character conversation.
       - For `dialogue`, include only character speaker lines. The audio must be a conversation between characters; do not include narrator voiceover.
       - For `mixed`, include both narrator and character speaker lines where they naturally fit.
     - **Character Focus**: Character name, character function, and emotional beat.
     - **Sound / Music Direction**: Audio cues.
   - Do not translate character labels used for continuity unless the user explicitly requests translated names. Keep character labels stable, but write all spoken dialogue/narration in the selected language.

4. Continuity & Flow:
   - Preserve temporal and visual continuity between scenes. The script must read as a single unified short film, not as disconnected image descriptions.
   - End the final scene with a clear final image or emotional resolution.

5. Visual Aesthetics & Writing Style:
   - Concrete visual language instead of generic descriptions (extract precise visual details from the reference image, including colors, objects, textures, and style, to maintain high visual fidelity).
   - Emotional storytelling without overexplaining the concept.
   - Respect the characters and visual identity shown in the reference image.
   - Maintain one consistent language across screenplay, chunk scripts, and all spoken audio. Do not mix languages unless the user explicitly requested multilingual audio.
"""

screenwriter_agent = Agent(
    name="screenwriter",
    model="gemini-flash-latest",
    description=(
        "Screenwriter agent that creates professional short-film scripts "
        "from reference images, concept descriptions, and target durations."
    ),
    instruction=SCRIPT_WRITER_INSTRUCTION,
    output_schema=ScreenplayDraft,
    generate_content_config=genai_types.GenerateContentConfig(
        temperature=0.75,
        max_output_tokens=4096,
    ),
)


def _content_parts(content: Any) -> Iterable[Any]:
    """Return the parts sequence from ADK/GenAI content-like input."""
    return getattr(content, "parts", ()) or ()


def _is_image_part(part: Any) -> bool:
    """Return whether a content part contains inline image data."""
    inline_data = getattr(part, "inline_data", None)
    mime_type = getattr(inline_data, "mime_type", "")
    return bool(inline_data and mime_type.startswith("image/"))


def _first_reference_image(content: Any) -> Any | None:
    """Find the first inline image part in the incoming model content."""
    for part in _content_parts(content):
        if _is_image_part(part):
            return part
    return None


def validate_reference_image(node_input: genai_types.Content) -> Event:
    """Route briefs with a reference image to the screenwriter.

    Args:
        node_input: User brief and any inline attachments.

    Returns:
        A routed event carrying the original brief, or a message asking for
        the missing attachment.
    """
    if _first_reference_image(node_input) is None:
        return Event(message=MISSING_REFERENCE_IMAGE_MESSAGE)
    return Event(output=node_input, route=REFERENCE_IMAGE_READY)


def _approval_value(response: Any) -> str:
    """Normalize a user approval response for reliable branching."""
    return str(response).strip().lower().rstrip(".!")


def _is_approved(response: Any) -> bool:
    """Return whether a user response approves the current screenplay."""
    return _approval_value(response) in YES_RESPONSES


def _needs_revision(response: Any) -> bool:
    """Return whether a user response explicitly requests changes."""
    return _approval_value(response) in NO_RESPONSES


def _revision_prompt(original_screenplay: Any, feedback: Any) -> str:
    """Build a clear revision request for the screenwriter agent."""
    return (
        "Revise the screenplay below using the feedback. Preserve character "
        "safe fictional names, reference-image visual identity, selected language, "
        "story delivery mode, total duration, chunk planning, story continuity, "
        "and production-ready timed scene formatting unless "
        "the feedback explicitly changes them. Do not introduce real-person "
        "names, public figure names, celebrity names, private individual names, "
        "or likeness claims during revision.\n\n"
        "Original screenplay:\n"
        f"{original_screenplay}\n\n"
        "Feedback:\n"
        f"{feedback}"
    )


@node(rerun_on_resume=False)
def request_brief_details(
    node_input: str,
) -> Generator[RequestInput, Any, None]:
    """Pause the workflow for the missing details.

    Args:
        node_input: Questions covering the missing or ambiguous brief fields.

    Yields:
        The questions shown in the ADK Web response box.
    """
    yield RequestInput(message=node_input)


async def _collect_movie_brief(
    ctx: Context, original_request: str
) -> tuple[MovieBrief, dict[str, Any]]:
    """Gather the required movie details before drafting.

    Args:
        ctx: ADK workflow context used for intake and clarification.
        original_request: Text from the initial brief.

    Returns:
        The completed brief and its calculated clip timings.
    """
    conversation = [f"Original brief: {original_request}"]
    while True:
        result = await ctx.run_node(brief_reader, "\n\n".join(conversation))
        brief = MovieBrief.model_validate(result)
        questions = []
        if not (brief.description or "").strip():
            questions.append("What should the movie be about? Give a short story description.")
        try:
            chunk_plan = calculate_video_chunk_count(brief.duration or "")
        except (ValueError, OverflowError):
            chunk_plan = None
            questions.append("How long should the movie be? Include seconds or minutes.")
        if brief.story_mode is None:
            questions.append("Should it be narrative (narrator), dialogue (characters), or mixed?")
        if not questions and chunk_plan is not None:
            return brief, chunk_plan

        question = "\n".join(questions)
        reply = await ctx.run_node(request_brief_details, question)
        conversation.append(f"Asked: {question}\nUser reply: {reply}")


@node(rerun_on_resume=False)
def request_user_approval(
    ctx: Context,
    node_input: Any,
) -> Generator[RequestInput, Any, None]:
    """Ask the user to approve the generated screenplay."""
    yield RequestInput(
        message=(
            "Do you approve the following screenplay?\n\n"
            f"{node_input}\n\n"
            "Respond with 'yes' to approve or 'no' to revise."
        )
    )


@node(rerun_on_resume=False)
async def get_user_feedback(ctx: Context) -> AsyncGenerator[RequestInput, Any]:
    """Request revision notes for the generated screenplay."""
    yield RequestInput(
        message=(
            "Please describe what should change in the screenplay. Include "
            "specific notes about story, characters, tone, timing, or dialogue."
        )
    )


@node(rerun_on_resume=True)
async def script_generation(ctx: Context, node_input: genai_types.Content) -> str:
    """Collect the movie brief, then draft and review the screenplay.

    Args:
        ctx: ADK workflow context for artifact storage and human input.
        node_input: The original brief and reference image.

    Returns:
        The approved screenplay, or the upload prompt in standalone use
        when the reference image is missing.
    """
    image_part = _first_reference_image(node_input)
    if image_part is None:
        return MISSING_REFERENCE_IMAGE_MESSAGE

    await ctx.save_artifact(REFERENCE_IMAGE_ARTIFACT_NAME, artifact=image_part)
    original_request = "\n".join(
        part.text for part in _content_parts(node_input) if part.text
    )
    brief, chunk_plan = await _collect_movie_brief(ctx, original_request)
    draft_input = genai_types.Content(
        role="user",
        parts=[
            image_part,
            genai_types.Part.from_text(
                text=(
                    f"Original request: {original_request}\n"
                    f"Completed brief: {brief.model_dump_json(exclude_none=True)}\n"
                    f"Calculated clip timings: {chunk_plan}"
                )
            ),
        ],
    )
    draft = await ctx.run_node(screenwriter_agent, draft_input)
    screenplay_output = ScreenplayDraft.model_validate(draft).screenplay

    while True:
        user_approval = await ctx.run_node(request_user_approval, screenplay_output)
        if _is_approved(user_approval):
            break

        if not _needs_revision(user_approval):
            user_approval = await ctx.run_node(
                request_user_approval,
                (
                    "Please answer with 'yes' to approve the screenplay or "
                    "'no' to provide revision feedback."
                ),
            )
            if _is_approved(user_approval):
                break

        user_feedback = await ctx.run_node(get_user_feedback)
        revision_input = _revision_prompt(screenplay_output, user_feedback)
        draft = await ctx.run_node(screenwriter_agent, revision_input)
        screenplay_output = ScreenplayDraft.model_validate(draft).screenplay

    ctx.state["screenplay"] = screenplay_output
    return screenplay_output


root_agent = Workflow(
    name="screenwriter_workflow",
    description=(
        "Generates a screenplay from a reference image, concept description, "
        "and target duration, then loops on user approval and feedback."
    ),
    edges=[
        (START, script_generation),
    ],
)
