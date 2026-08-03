"""
Ex. No: 8 - Image Generation Application Using Diffusion Models

Uses the pre-trained Stable Diffusion v1.5 diffusion model to synthesise an
image from a text prompt. Diffusion models learn to reverse a gradual
noising process; at inference time they start from random noise and
iteratively denoise it, guided by a text prompt, to "sculpt" a coherent
image.

Automatically uses the GPU with fp16 + attention slicing if available (to
fit small-VRAM GPUs), and falls back to CPU otherwise.
"""

import torch
from diffusers import StableDiffusionPipeline

MODEL_NAME = "runwayml/stable-diffusion-v1-5"


def main():
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        safety_checker=None,
    )

    if use_cuda:
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()  # reduces peak VRAM usage
    else:
        pipe.enable_attention_slicing()

    prompt = "A futuristic city skyline at sunset, digital art, highly detailed"

    image = pipe(
        prompt,
        num_inference_steps=25,
        guidance_scale=7.5,
    ).images[0]

    image.save("generated_city.png")
    print("Image generated and saved as generated_city.png")


if __name__ == "__main__":
    main()
