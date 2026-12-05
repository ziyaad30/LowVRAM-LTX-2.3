from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO


def save_video(
    images,
    audio_waveform,
    audio_sample_rate: int,
    frame_rate: float,
    destination: str | Path | BinaryIO,
) -> None:
    """Encode Studio's [F,H,W,C] float frames and optional [B,C,S] audio to MP4.

    This intentionally implements the fixed output profile Studio uses:
    8-bit sRGB, H.264/yuv420p, CRF 18, ultrafast, and AAC audio.
    """
    import av
    import torch

    if not math.isfinite(float(frame_rate)) or frame_rate <= 0:
        raise ValueError(f"Invalid video frame rate: {frame_rate}")

    frames = images.detach().to(device="cpu", dtype=torch.float32)
    if frames.ndim == 5:
        if frames.shape[0] != 1:
            raise ValueError(f"Expected one video batch, got {tuple(frames.shape)}")
        frames = frames[0]
    if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
        raise ValueError(f"Unsupported video image shape: {tuple(frames.shape)}")
    if frames.shape[0] < 1:
        raise ValueError("Cannot save a video with no frames.")

    waveform = None
    if audio_waveform is not None:
        waveform = audio_waveform.detach().to(device="cpu", dtype=torch.float32)
        if waveform.ndim != 3 or waveform.shape[0] < 1:
            raise ValueError(f"Unsupported audio waveform shape: {tuple(waveform.shape)}")
        if waveform.shape[1] < 1 or waveform.shape[2] < 1:
            raise ValueError("Audio waveform has no channels or samples.")
        if int(audio_sample_rate) <= 0:
            raise ValueError(f"Invalid audio sample rate: {audio_sample_rate}")

    fps = Fraction(round(float(frame_rate) * 1000), 1000)
    frame_count, height, width, _ = frames.shape
    open_kwargs = {"mode": "w", "format": "mp4"}
    if isinstance(destination, (str, Path)):
        open_kwargs["options"] = {"movflags": "use_metadata_tags+faststart"}
    else:
        open_kwargs["options"] = {"movflags": "use_metadata_tags"}

    with av.open(str(destination) if isinstance(destination, Path) else destination, **open_kwargs) as output:
        video_stream = output.add_stream("h264", rate=fps)
        video_stream.width = int(width)
        video_stream.height = int(height)
        video_stream.pix_fmt = "yuv420p"
        video_stream.bit_rate = 0
        video_stream.options = {"crf": "18", "preset": "ultrafast"}

        # Match ComfyUI's sRGB output tagging (BT.709 primaries / matrix,
        # IEC 61966-2-1 transfer, limited/MPEG range).
        video_stream.codec_context.color_primaries = 1
        video_stream.codec_context.color_trc = 13
        video_stream.codec_context.colorspace = 1
        video_stream.codec_context.color_range = 1

        audio_stream = None
        if waveform is not None:
            channels = int(waveform.shape[1])
            layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")
            audio_stream = output.add_stream("aac", rate=int(audio_sample_rate), layout=layout)

        for index, tensor_frame in enumerate(frames):
            rgb = (
                (tensor_frame[..., :3] * 255.0)
                .clamp(0, 255)
                .to(dtype=torch.uint8)
                .contiguous()
                .numpy()
            )
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame = frame.reformat(format="yuv420p")
            frame.pts = index
            frame.time_base = Fraction(1, 1) / fps
            for packet in video_stream.encode(frame):
                output.mux(packet)

        for packet in video_stream.encode(None):
            output.mux(packet)

        if audio_stream is not None:
            source_rate = int(audio_sample_rate)
            # ComfyUI trims the audio to the exact video duration before AAC encoding.
            sample_count = math.ceil((source_rate / float(frame_rate)) * frame_count)
            audio_array = waveform[0, :, :sample_count].contiguous().numpy()
            frame = av.AudioFrame.from_ndarray(audio_array, format="fltp", layout=layout)
            frame.sample_rate = source_rate
            frame.pts = 0
            for packet in audio_stream.encode(frame):
                output.mux(packet)
            for packet in audio_stream.encode(None):
                output.mux(packet)

    del frames, waveform, torch
