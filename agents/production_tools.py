"""Shared tools for movie production planning agents."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def calculate_video_chunk_count(
    total_duration: str,
    duration_unit: str = "",
    max_chunk_duration_seconds: float = 9,
) -> dict[str, Any]:
    """Calculate how many video chunks are needed for a target duration.

    Args:
        total_duration: Total requested movie duration as text or a number. It
            may be a plain seconds value such as ``120``, a phrase such as
            ``2 minutes`` or ``90 seconds``, or a timestamp such as ``01:30``.
        duration_unit: Optional unit for ``total_duration`` when
            ``total_duration`` is only a number. Supported values are
            ``seconds``, ``minutes``, and ``hours``. If omitted, numeric values
            are treated as seconds.
        max_chunk_duration_seconds: Maximum duration allowed for each generated
            video chunk. Defaults to 9 seconds for Gemini Omni chunk generation.

    Returns:
        Dictionary with decoded duration seconds, chunk count, maximum chunk
        duration, and final chunk duration in seconds.

    Raises:
        ValueError: If the duration or maximum chunk duration is invalid.
    """
    if max_chunk_duration_seconds <= 0:
        raise ValueError("max_chunk_duration_seconds must be greater than zero.")

    total_duration_seconds = _decode_duration_seconds(
        total_duration=total_duration,
        duration_unit=duration_unit,
    )

    chunk_count = math.ceil(total_duration_seconds / max_chunk_duration_seconds)
    full_chunk_count = int(total_duration_seconds // max_chunk_duration_seconds)
    remainder = total_duration_seconds % max_chunk_duration_seconds
    final_chunk_duration = (
        max_chunk_duration_seconds
        if remainder == 0
        else remainder
    )

    return {
        "input_duration": total_duration,
        "input_duration_unit": duration_unit.strip().lower(),
        "total_duration_seconds": total_duration_seconds,
        "max_chunk_duration_seconds": max_chunk_duration_seconds,
        "chunk_count": chunk_count,
        "full_chunk_count": full_chunk_count,
        "final_chunk_duration_seconds": final_chunk_duration,
    }


def _decode_duration_seconds(
    total_duration: str,
    duration_unit: str = "",
) -> float:
    """Decode a duration value or phrase into seconds.

    Args:
        total_duration: Duration text, numeric value, or timestamp to decode.
        duration_unit: Optional unit used when ``total_duration`` is numeric.

    Returns:
        Duration represented as seconds.

    Raises:
        ValueError: If no positive numeric duration can be decoded.
    """
    duration_text = str(total_duration).strip().lower()
    if not duration_text:
        raise ValueError("total_duration must include a duration value.")

    timestamp_seconds = _decode_timestamp_duration(duration_text)
    if timestamp_seconds is not None:
        return timestamp_seconds

    number_match = re.search(r"[-+]?\d+(?:\.\d+)?", duration_text)
    if number_match is None:
        raise ValueError(
            "total_duration must include a numeric duration, such as "
            "'120 seconds', '2 minutes', or '01:30'."
        )

    duration_value = float(number_match.group())
    if duration_value <= 0:
        raise ValueError("total_duration must be greater than zero.")

    detected_unit = _detect_duration_unit(duration_text) or duration_unit
    return _duration_value_to_seconds(duration_value, detected_unit)


def _decode_timestamp_duration(duration_text: str) -> float | None:
    """Decode MM:SS or HH:MM:SS duration text.

    Args:
        duration_text: Timestamp-like duration string.

    Returns:
        Duration in seconds when ``duration_text`` is timestamp-like, otherwise
        ``None``.

    Raises:
        ValueError: If timestamp components are negative.
    """
    if not re.fullmatch(r"\d+(?::\d{1,2}){1,2}", duration_text):
        return None

    parts = [int(part) for part in duration_text.split(":")]
    if any(part < 0 for part in parts):
        raise ValueError("timestamp duration values must be non-negative.")
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


def _detect_duration_unit(duration_text: str) -> str:
    """Detect a duration unit from a text phrase.

    Args:
        duration_text: Lowercase duration phrase to inspect.

    Returns:
        Normalized unit name, or an empty string when no unit is present.
    """
    if re.search(r"\b(hours?|hrs?|h)\b", duration_text):
        return "hours"
    if re.search(r"\b(minutes?|mins?|m)\b", duration_text):
        return "minutes"
    if re.search(r"\b(seconds?|secs?|s)\b", duration_text):
        return "seconds"
    return ""


def _duration_value_to_seconds(duration_value: float, duration_unit: str) -> float:
    """Convert a numeric duration value to seconds.

    Args:
        duration_value: Positive duration value.
        duration_unit: Unit for ``duration_value``.

    Returns:
        Duration represented as seconds.

    Raises:
        ValueError: If ``duration_unit`` is unsupported.
    """
    normalized_unit = duration_unit.strip().lower()
    if not normalized_unit:
        normalized_unit = "seconds"
    if normalized_unit in {"second", "seconds", "sec", "secs", "s"}:
        return duration_value
    if normalized_unit in {"minute", "minutes", "min", "mins", "m"}:
        return duration_value * 60
    if normalized_unit in {"hour", "hours", "hr", "hrs", "h"}:
        return duration_value * 3600
    raise ValueError("duration_unit must be seconds, minutes, or hours.")


def combine_generated_videos(
    input_dir: str,
    output_path: str = "",
    reencode: bool = False,
) -> dict[str, Any]:
    """Combine generated chunk MP4 files into a single movie.

    Args:
        input_dir: Directory containing generated chunk MP4 files.
        output_path: Optional destination MP4 path. Defaults to
            ``<input_dir>/combined_movie.mp4``.
        reencode: Compatibility argument. Joining always re-encodes so
            each clip's visible frames start at a clean timestamp.

    Returns:
        Dictionary with the combined video path, local file URL, and
        re-encoding flag.

    Raises:
        FileNotFoundError: If ``input_dir`` does not contain chunk MP4s, or
            ffmpeg or ffprobe is unavailable.
        ValueError: If the destination is also an input clip.
        RuntimeError: If the clips cannot be inspected or encoded.
    """
    input_directory = Path(input_dir).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path.strip()
        else input_directory / "combined_movie.mp4"
    )
    video_files = sorted(
        path
        for path in input_directory.glob("*.mp4")
        if path.name.startswith("chunk_")
    )
    if not video_files:
        raise FileNotFoundError(f"No chunk MP4 files found in {input_directory}")
    if any(path.resolve() == destination for path in video_files):
        raise ValueError("The combined movie cannot overwrite an input clip.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging_directory:
        staged_movie = Path(staging_directory) / "combined.mp4"
        command = _ffmpeg_concat_command(video_files, staged_movie)
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to combine videos: {result.stderr.strip()}")
        staged_movie.replace(destination)
    return {
        "path": str(destination),
        "url": destination.as_uri(),
        "reencode": True,
    }


def _probe_clip(path: Path) -> tuple[dict[str, Any], bool]:
    """Read the video stream and detect audio in a chunk.

    Args:
        path: Path to a single chunk MP4.

    Returns:
        The first video stream's metadata and whether the clip has audio.

    Raises:
        RuntimeError: If ffprobe fails or the clip has no video stream.
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,width,height,duration,r_frame_rate",
            "-of", "json", str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe could not read {path.name}: {result.stderr.strip()}"
        )
    streams = json.loads(result.stdout)["streams"]
    video = next((stream for stream in streams if stream["codec_type"] == "video"), None)
    if video is None:
        raise RuntimeError(f"No video stream found in {path.name}")
    return video, any(stream["codec_type"] == "audio" for stream in streams)


def _ffmpeg_concat_command(
    video_files: list[Path],
    output_path: Path,
) -> list[str]:
    """Build a decoded concat that starts every clip at timestamp zero.

    Args:
        video_files: Nonempty list of MP4 chunk paths in playback order.
        output_path: Destination path for the newly encoded movie.

    Returns:
        Command arguments suitable for ``subprocess.run``.

    Raises:
        RuntimeError: If clip metadata is unavailable or invalid.
    """
    clips = [_probe_clip(path) for path in video_files]
    first_video = clips[0][0]
    width = first_video["width"]
    height = first_video["height"]
    frame_rate = first_video["r_frame_rate"]
    include_audio = any(has_audio for _, has_audio in clips)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    filters = []
    concat_inputs = []
    for index, (path, (video, has_audio)) in enumerate(zip(video_files, clips)):
        command.extend(["-i", str(path)])
        filters.append(
            f"[{index}:v:0]setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{index}]"
        )
        concat_inputs.append(f"[v{index}]")
        if include_audio:
            try:
                duration = float(video["duration"])
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f"Missing video duration for {path.name}") from exc
            audio = (
                f"[{index}:a:0]asetpts=PTS-STARTPTS,"
                "aformat=sample_rates=48000:channel_layouts=stereo,apad"
                if has_audio
                else "anullsrc=r=48000:cl=stereo"
            )
            filters.append(f"{audio},atrim=duration={duration:g}[a{index}]")
            concat_inputs.append(f"[a{index}]")

    audio_output = "[audio]" if include_audio else ""
    filters.append(
        f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a={int(include_audio)}"
        f"[joined]{audio_output}"
    )
    filters.append(f"[joined]fps={frame_rate}[video]")
    command.extend(["-filter_complex", ";".join(filters), "-map", "[video]", "-c:v", "libx264"])
    if include_audio:
        command.extend(["-map", "[audio]", "-c:a", "aac"])
    command.extend(["-movflags", "+faststart", str(output_path)])
    return command
