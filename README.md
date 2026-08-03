# GenAI & LLM Lab (CS4V48)

Twelve runnable experiments from the *GenAI and LLM* laboratory manual (`GenAI & LLM Lab Manual.pdf`),
each in its own folder with working Python code, a lab-record style `README.md` (aim, objective,
theory, algorithm), a `requirements.txt`, and an `output.txt` captured from an actual run.

## Experiments

| # | Folder | Experiment |
|---|--------|------------|
| 1 | `Ex01_Text_Generation_Foundation_Models` | Text generation with a pre-trained foundation model (GPT-2) |
| 2 | `Ex02_Prompt_Engineering_Techniques` | Zero-shot / few-shot / chain-of-thought prompting |
| 3 | `Ex03_Conversational_AI_Chatbot` | Multi-turn chatbot with DialoGPT |
| 4 | `Ex04_Text_Summarization_QA` | Summarization (BART) + extractive QA (DistilBERT-SQuAD) |
| 5 | `Ex05_Sentiment_Analysis_Document_Classification` | Sentiment analysis + zero-shot document classification |
| 6 | `Ex06_RAG_Vector_Databases` | Retrieval-Augmented Generation with FAISS |
| 7 | `Ex07_AI_Code_Generation_Debugging` | Code generation & debugging assistant (CodeGen) |
| 8 | `Ex08_Image_Generation_Diffusion_Models` | Text-to-image generation with Stable Diffusion |
| 9 | `Ex09_Multimodal_Text_Image` | Image captioning + visual question answering (BLIP) |
| 10 | `Ex10_Fine_Tuning_Domain_Specific` | Fine-tuning DistilBERT on IMDB for sentiment classification |
| 11 | `Ex11_AI_Content_Generation_Multimedia` | Text → image → audio content pipeline |
| 12 | `Ex12_Deployment_Evaluation_Gradio` | Gradio deployment + ROUGE evaluation |

## Setup

A single shared virtual environment covers every experiment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets accelerate sentence-transformers faiss-cpu \
            diffusers Pillow gTTS gradio evaluate rouge_score requests scikit-learn \
            sentencepiece protobuf
```

(Each experiment folder also has its own `requirements.txt` listing just what it needs, in case
you want to install a lighter subset.)

A CUDA-capable GPU speeds things up considerably (Stable Diffusion and fine-tuning especially),
but every script falls back to CPU automatically if none is available.

## Running an experiment

```bash
cd Ex01_Text_Generation_Foundation_Models
source ../.venv/bin/activate
python text_generation.py
```

Model weights download from the Hugging Face Hub on first run and are cached in
`~/.cache/huggingface`, so re-running (or running a later experiment that reuses the same model,
e.g. Flan-T5 across Ex02/Ex06/Ex11, or Stable Diffusion across Ex08/Ex11) is much faster.

## Notes on the manual's reference code

A few of the manual's original snippets needed small fixes to run on current library versions:
- `transformers` removed the `pipeline()` task shortcuts for `summarization`,
  `question-answering`, and `text2text-generation` — the affected experiments (02, 04, 06, 11, 12)
  call the underlying `AutoModelForSeq2SeqLM` / `AutoModelForQuestionAnswering` classes directly
  instead.
- Loading DialoGPT's legacy (non-safetensors) checkpoint requires `torch>=2.6`.
- The IMDB dataset moved to the namespaced Hub id `stanfordnlp/imdb`.

Each affected experiment's own `README.md` notes the specific change.
