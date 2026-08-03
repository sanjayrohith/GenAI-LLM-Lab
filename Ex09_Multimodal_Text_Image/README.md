# Ex. No. 9 — Multimodal AI Application Integrating Text and Image Inputs

## Aim
To develop a multimodal AI application that processes both text and image inputs using a
pre-trained vision-language model (BLIP) to perform image captioning and visual question
answering.

## Objective
To understand how multimodal foundation models jointly encode visual and textual information
into a shared representation space to perform cross-modal tasks.

## Software Requirements
- Python 3.9+
- Hugging Face `transformers`, `Pillow`
- Pre-trained model: `Salesforce/blip-image-captioning-base`, `Salesforce/blip-vqa-base`

## Theory
Multimodal AI systems combine information from more than one modality — such as text and image —
to perform tasks that neither modality could solve alone. Vision-language models like BLIP
(Bootstrapped Language-Image Pre-training) use a vision encoder (typically a Vision Transformer)
to convert an image into a sequence of visual features, and a text encoder/decoder to process
language. These visual and textual representations are fused (often via cross-attention layers)
into a joint embedding space, enabling tasks such as image captioning (generating a text
description of an image) and Visual Question Answering — VQA (answering a natural-language
question about the content of an image). Multimodal models power applications such as
accessibility tools (image descriptions for the visually impaired), content moderation, and
interactive visual assistants.

## Algorithm
1. Load a pre-trained BLIP model and processor for image captioning.
2. Load an input image using PIL.
3. Pass the image through the processor and model to generate a caption.
4. Load a BLIP-VQA model and processor.
5. Provide the same image along with a natural-language question.
6. Generate and display the answer produced by the model.

## How to Run
```bash
pip install -r requirements.txt
python multimodal_app.py
```

Output of the last run is saved in `output.txt`.

## Note
Uses the COCO sample image `http://images.cocodataset.org/val2017/000000039769.jpg` (two cats on
a couch) instead of the manual's truncated Unsplash URL, since it is a stable, permanently-hosted
test image also used in the official Hugging Face documentation.
