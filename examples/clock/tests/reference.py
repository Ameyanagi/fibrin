"""The original Python implementation for valid frames and frame rates."""


def frame_to_ns(frame, fps=60):
    return frame * 1_000_000_000 // fps
