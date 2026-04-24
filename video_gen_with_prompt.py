# python -m pip install opencv-python
# python -m pip install imageio imageio-ffmpeg

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video

pipe = DiffusionPipeline.from_pretrained(
    "damo-vilab/text-to-video-ms-1.7b",
    torch_dtype=torch.float16,
    variant="fp16"
)

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()

prompt = "Realistic Batman riding a black motorcycle on a deserted highway."

video_frames = pipe(prompt, num_inference_steps=20).frames[0]

video_path = export_to_video(video_frames, output_video_path="output_video.mp4")

print("Saved to:", video_path)

torch.cuda.empty_cache()
