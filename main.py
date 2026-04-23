import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)

pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

pipe.safety_checker = None
pipe.enable_attention_slicing()

# pipe.enable_xformers_memory_efficient_attention()
# pipe.unet = torch.compile(pipe.unet)

prompt = input("Enter an image description: ")

image = pipe(
    prompt,
    negative_prompt="blurry, low quality, bad anatomy",
    num_inference_steps=30,
    guidance_scale=7.5,
    height=512,
    width=512
).images[0]

image.save("output.png")

print("Generated image saved as output.png")
