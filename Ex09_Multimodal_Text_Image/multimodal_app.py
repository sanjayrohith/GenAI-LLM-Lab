"""
Ex. No: 9 - Multimodal AI Application Integrating Text and Image Inputs

Uses the pre-trained BLIP vision-language model to perform:
  1. Image captioning (image -> text description)
  2. Visual Question Answering / VQA (image + text question -> text answer)
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
from PIL import Image
import requests

# A stable, commonly-used sample image (two cats on a couch) from the COCO dataset,
# also used in the official Hugging Face documentation examples.
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    raw_image = Image.open(requests.get(IMAGE_URL, stream=True).raw).convert("RGB")

    # ---------- Image Captioning ----------
    cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    cap_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(DEVICE)

    inputs = cap_processor(raw_image, return_tensors="pt").to(DEVICE)
    caption_ids = cap_model.generate(**inputs, max_new_tokens=30)
    caption = cap_processor.decode(caption_ids[0], skip_special_tokens=True)
    print("Generated Caption:", caption)

    # ---------- Visual Question Answering ----------
    vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(DEVICE)

    question = "What animals are in the picture?"
    vqa_inputs = vqa_processor(raw_image, question, return_tensors="pt").to(DEVICE)
    answer_ids = vqa_model.generate(**vqa_inputs)
    answer = vqa_processor.decode(answer_ids[0], skip_special_tokens=True)
    print("Question:", question)
    print("Answer:", answer)


if __name__ == "__main__":
    main()
