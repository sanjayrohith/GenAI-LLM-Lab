# Ex. No. 8 — Image Generation Application Using Diffusion Models

## Aim
To implement an image generation application using a pre-trained Diffusion Model (Stable
Diffusion) that synthesises images from text prompts.

## Objective
To understand the working principle of diffusion-based generative models — the forward noising
process and the reverse denoising process — and to use them for text-to-image generation.

## Software Requirements
- Python 3.9+
- `diffusers`, `transformers`, `torch`, `accelerate`
- Pre-trained model: `runwayml/stable-diffusion-v1-5`
- GPU-enabled environment recommended (the script auto-falls-back to CPU if no GPU is found)

## Theory
Diffusion models are generative models that learn to reverse a gradual noising process. During
training, Gaussian noise is progressively added to real images over many timesteps (forward
process) until the image becomes pure noise. The model — typically a U-Net — is trained to
predict and remove this noise at each timestep (reverse process). At inference time, the model
starts from pure random noise and iteratively denoises it, step by step, guided by a text prompt
encoded via a text encoder (e.g. CLIP), gradually "sculpting" a coherent image that matches the
prompt's description. This is the mechanism behind text-to-image models such as Stable Diffusion,
DALL-E 2, and Imagen.

## Algorithm
1. Load the pre-trained Stable Diffusion pipeline onto the GPU (falls back to CPU automatically).
2. Define a descriptive text prompt for the desired image.
3. Set the number of inference (denoising) steps and guidance scale.
4. Run the pipeline: start from random noise and iteratively denoise conditioned on the prompt.
5. Retrieve and save/display the final generated image.
6. Experiment with different prompts and guidance-scale values to observe quality changes.

## How to Run
```bash
pip install -r requirements.txt
python image_generation.py
```

Generates `generated_city.png` in this folder. Console output of the last run is saved in
`output.txt`.

## Note
Run on an NVIDIA RTX 2050 (4GB VRAM) using fp16 weights and attention slicing to stay within
VRAM limits; `num_inference_steps` was set to 25 (rather than the default 50) to keep generation
time reasonable on a small GPU.
