# Week 10 – Transformer Model Comparison: BERT vs GPT-2 vs FLAN-T5

## Overview
This notebook compares three pretrained Transformer models on three Natural Language Processing (NLP) tasks: fill-in-the-blank, sentence continuation, and summarization.

## Objective
- Compare encoder-only, decoder-only, and encoder-decoder Transformer models.
- Observe how different models respond to the same or similar NLP tasks.
- Explore text generation and instruction-based model behavior.

## Models Used
- **BERT:** `bert-base-uncased` – used with the fill-mask pipeline.
- **GPT-2:** `gpt2` – used with the text-generation pipeline.
- **FLAN-T5:** `google/flan-t5-small` – used for instruction-based generation.

## Tasks Performed

### Task A – Fill in the Missing Word
The notebook compares:
- BERT's top five predictions for a sentence containing `[MASK]`.
- GPT-2's continuation of a prompt ending before the missing word.
- FLAN-T5's response to a fill-in-the-blank instruction.

### Task B – Continue the Sentence
The example prompt is: “Artificial Intelligence is transforming education because”.

- Standard BERT is described as not being designed for open-ended text generation.
- GPT-2 generates a continuation using text-generation settings.
- FLAN-T5 generates a continuation from an instruction prompt.

### Task C – Summarization
The notebook uses an example paragraph about how Artificial Intelligence supports teaching and learning.

- Standard BERT is noted as not directly generating summaries.
- GPT-2 is prompted to produce a summary.
- FLAN-T5 receives a summarization instruction.

Generated outputs are printed for comparison. Results may vary depending on generation settings and model behavior.

## Requirements
- Python 3.9 or later
- Jupyter Notebook or Google Colab
- Internet connection for downloading pretrained models
- GPU optional; CPU execution may be slower

## Installation
```bash
pip install transformers sentencepiece
```

## How to Run

### Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Week_10.ipynb`.
3. Run the notebook cells from top to bottom.
4. Wait for the pretrained models to download on the first run.

### Jupyter Notebook
1. Open a terminal in the folder containing `Week_10.ipynb`.
2. Install the required packages.
3. Start Jupyter:
   ```bash
   jupyter notebook
   ```
4. Open `Week_10.ipynb` and run the cells in order.

## Notes
- The notebook uses pretrained models; it does not train or fine-tune them.
- The first run may take longer because model files are downloaded.
- Internet access is required for the initial model download.
- GPT-2 generation results may vary depending on sampling settings.
- The tasks and prompts are the examples included in the notebook.

## Technologies
Python · Hugging Face Transformers · BERT · GPT-2 · FLAN-T5 · Jupyter Notebook

## License
No license information is specified in the notebook. Add a license file if you plan to distribute this project.
