import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype
)

pipe = pipe.to(device)

# Enable xformers only if CUDA is available
if device == "cuda":
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        print("xFormers not available, using default attention")

pipe.enable_attention_slicing()

prompt = "A green BMW E46 car, centered, isolated on a clean white background, high detail, realistic lighting"

image = pipe(
    prompt,
    negative_prompt="blurry, low quality, bad anatomy",
    num_inference_steps=30,
    guidance_scale=7.5,
    height=512,
    width=512
).images[0]

image.save("output.png")
