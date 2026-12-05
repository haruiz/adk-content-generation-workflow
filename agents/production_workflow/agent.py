"""Workflow agent that loops screenplay, storyboard, and director review."""

from google.adk import Workflow
from google.adk.workflow import START

from ..cinematography.agent import root_agent as cinematography_agent
from ..screenwriter_workflow.agent import REFERENCE_IMAGE_READY
from ..screenwriter_workflow.agent import root_agent as screenwriter_agent_workflow
from ..screenwriter_workflow.agent import validate_reference_image
from ..storyboard.agent import root_agent as storyboard_agent

root_agent = Workflow(
    name="production_workflow",
    description=(
        "Orchestrate the production workflow"
    ),
    edges=[
        # Run the reference image validator first.
        (START, validate_reference_image),
        # Start the screenwriter only when the validator emits this route.
        (validate_reference_image, {REFERENCE_IMAGE_READY: screenwriter_agent_workflow}),
        (screenwriter_agent_workflow, storyboard_agent, cinematography_agent),
    ]
)
