"""
Ex. No: 11 - AI-Based Content Generation System for Text, Image and
Multimedia Applications

Orchestrates three generative models behind one high-level topic input:
  1. Text generation (Flan-T5)      : topic -> short article/caption
  2. Image generation (Stable Diffusion): article text -> matching image
  3. Text-to-Speech (gTTS)          : article text -> narrated audio
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from diffusers import StableDiffusionPipeline
from gtts import gTTS


def main():
    topic = "The benefits of renewable energy"

    # ---------- 1. Text generation ----------
    text_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    text_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    text_prompt = f"Write a short, engaging paragraph about: {topic}"
    text_inputs = text_tokenizer(text_prompt, return_tensors="pt")
    text_ids = text_model.generate(**text_inputs, max_new_tokens=80)
    generated_text = text_tokenizer.decode(text_ids[0], skip_special_tokens=True)
    print("Generated Text:\n", generated_text)

    # ---------- 2. Image generation (derived prompt) ----------
    image_prompt = f"An illustration representing {topic}, digital art"

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    sd_pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=dtype, safety_checker=None
    )
    sd_pipe = sd_pipe.to("cuda") if use_cuda else sd_pipe
    sd_pipe.enable_attention_slicing()

    image = sd_pipe(image_prompt, num_inference_steps=25).images[0]
    image.save("content_image.png")
    print("Image saved as content_image.png")

    # ---------- 3. Audio generation (text-to-speech) ----------
    tts = gTTS(text=generated_text, lang="en")
    tts.save("content_audio.mp3")
    print("Audio saved as content_audio.mp3")


if __name__ == "__main__":
    main()
