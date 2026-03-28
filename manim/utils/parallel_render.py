"""Multithreaded rendering for manim using the 'Render Trick' algorithm.

Phase 1: Run construct() with skip_animations to capture scene state before each play().
Phase 2: Render each animation in a separate thread (--multithread).
Phase 3: Combine partial movie files into the final video.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import config, logger
from ..animation.animation import Wait
from ..utils.file_ops import guarantee_existence

if TYPE_CHECKING:
    from ..scene.scene import Scene

__all__ = ["render_multithread"]


@dataclass
class PlayCaptureThread:
    """One captured play() call (raw dict for multithreading)."""

    index: int
    combined_state: dict  # deepcopy'd {mobjects, foreground_mobjects, animations}
    partial_file_path: str


# ---------------------------------------------------------------------------
# Phase 1: Capture
# ---------------------------------------------------------------------------


def _get_partial_movie_dir(scene: Scene) -> Path:
    """Get the partial movie directory from the scene's file writer."""
    file_writer = scene.renderer.file_writer
    if not hasattr(file_writer, "partial_movie_directory"):
        raise RuntimeError(
            "Multithreaded rendering requires write_to_movie=True. "
            "Cannot determine partial movie directory."
        )
    return file_writer.partial_movie_directory


# ---------------------------------------------------------------------------
# Phase 2: Worker
# ---------------------------------------------------------------------------


def _setup_scene_for_render(scene: Scene, animations: list) -> None:
    """Set up scene state for rendering pre-built animations."""
    scene.animations = animations
    scene.add_mobjects_from_animations(animations)
    scene.last_t = 0
    scene.stop_condition = None
    scene.moving_mobjects = []
    scene.static_mobjects = []
    scene.duration = scene.get_run_time(animations)

    if len(animations) == 1 and isinstance(animations[0], Wait):
        if not scene.should_update_mobjects():
            animations[0].is_static_wait = True


def _render_to_partial_file(
    scene: Scene, renderer: Any, file_writer: Any, partial_file_path: str
) -> None:
    """Render the current scene animations to a partial movie file."""
    guarantee_existence(Path(partial_file_path).parent)

    file_writer.open_movie_pipe(file_path=partial_file_path)

    scene.begin_animations()
    renderer.save_static_frame_data(scene, scene.static_mobjects)

    if scene.is_current_animation_frozen_frame():
        renderer.update_frame(scene, mobjects=scene.moving_mobjects)
        renderer.freeze_current_frame(scene.duration)
    else:
        scene.play_internal()

    file_writer.close_movie_pipe()


def _render_one_animation_thread(
    scene_class: type,
    combined_state: dict,
    partial_file_path: str,
) -> str:
    """Thread worker: render a single animation to a partial movie file.

    Each thread creates its own Scene/Renderer/Camera/FileWriter instances.
    The heavy lifting (Cairo drawing, FFmpeg encoding) happens in C extensions
    that release the GIL, enabling true parallelism across threads.
    """
    # Deepcopy so this thread has fully independent mobject/animation objects
    combined = copy.deepcopy(combined_state)

    # Fresh Scene instance -> own Renderer, Camera, pixel_array, FileWriter
    scene = scene_class()
    scene.setup()

    scene.mobjects = combined["mobjects"]
    scene.foreground_mobjects = combined["foreground_mobjects"]

    animations = combined["animations"]
    _setup_scene_for_render(scene, animations)

    renderer = scene.renderer
    file_writer = renderer.file_writer

    _render_to_partial_file(scene, renderer, file_writer, partial_file_path)

    return partial_file_path


# ---------------------------------------------------------------------------
# Phase 3: Combine
# ---------------------------------------------------------------------------


def _combine_and_finish(
    scene: Scene, partial_files: list[str], mode_label: str
) -> None:
    """Phase 3: Combine partial movie files into the final video."""
    logger.info("Phase 3: Combining partial files...")
    file_writer = scene.renderer.file_writer

    file_writer.partial_movie_files = partial_files
    if file_writer.sections:
        file_writer.sections[-1].partial_movie_files = partial_files

    file_writer.combine_to_movie()
    scene.tear_down()

    logger.info(
        f"Rendered {scene.__class__.__name__}\n"
        f"Played {len(partial_files)} animations ({mode_label})"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def render_multithread(scene: Scene, scene_class: type, file_path: Path) -> None:
    """Main entry point for multithreaded parallel rendering (--multithread).

    Uses a pipelined approach: each play() call is submitted to the thread
    pool immediately upon capture, so rendering begins while construct()
    is still discovering subsequent animations.

    Uses threads instead of processes. Effective because the CPU-heavy work
    (Cairo rendering, FFmpeg encoding) happens in C extensions that
    release the GIL, enabling true parallelism without the overhead of
    cross-process serialization.
    """
    logger.info(f"Parallel rendering (multithread): {scene_class.__name__}")

    scene.setup()
    partial_movie_dir = _get_partial_movie_dir(scene)

    max_workers = max(1, (os.cpu_count() or 2) - 1)
    futures: list = []
    capture_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        original_play = scene.play

        def capturing_play(*args: Any, **kwargs: Any) -> None:
            nonlocal capture_count
            built_animations = scene.compile_animations(*args, **kwargs)
            combined = copy.deepcopy(
                {
                    "mobjects": scene.mobjects,
                    "foreground_mobjects": scene.foreground_mobjects,
                    "animations": built_animations,
                }
            )

            index = capture_count
            partial_file_path = str(
                partial_movie_dir
                / f"parallel_{index:05}{config['movie_file_extension']}"
            )
            capture_count += 1

            logger.info(f"Captured play() #{index}, submitting to thread pool...")

            future = executor.submit(
                _render_one_animation_thread,
                scene_class=scene_class,
                combined_state=combined,
                partial_file_path=partial_file_path,
            )
            futures.append(future)

            original_play(*args, **kwargs)

        old_original_skip = scene.renderer._original_skipping_status
        old_skip = scene.renderer.skip_animations
        scene.renderer._original_skipping_status = True
        scene.renderer.skip_animations = True

        scene.play = capturing_play  # type: ignore[assignment]
        try:
            logger.info("Phase 1+2: Capturing and rendering in pipeline...")
            scene.construct()
        except Exception:
            raise
        finally:
            scene.play = original_play  # type: ignore[assignment]
            scene.renderer._original_skipping_status = old_original_skip
            scene.renderer.skip_animations = old_skip

        if not futures:
            logger.info("No animations to render.")
            scene.tear_down()
            return

        logger.info(
            f"All {capture_count} play() calls captured. "
            f"Waiting for remaining renders to complete..."
        )

        partial_files = [f.result() for f in futures]

    # Phase 3: Combine
    _combine_and_finish(scene, partial_files, "multithread-pipelined")
