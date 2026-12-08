# Week 9 – Real Attention Visualization: BERT vs GPT-2

## Overview
This notebook demonstrates how to extract and visualize actual post-softmax attention weights from pretrained BERT and GPT-2 models. The attention weights are displayed as heatmaps so that token-to-token attention patterns can be inspected.

## Objective
- Load pretrained BERT and GPT-2 models.
- Tokenize an input sentence.
- Extract attention weights from the final Transformer layer.
- Visualize the selected attention head using heatmaps.
- Observe the difference between bidirectional and causal attention.

## Models Used
- **BERT:** `bert-base-uncased`
- **GPT-2:** `gpt2`

## Workflow
1. Install the required Python libraries.
2. Load the BERT and GPT-2 tokenizers and models.
3. Enter a sentence when prompted.
4. Tokenize the sentence.
5. Extract the models' attention outputs.
6. Select attention head 0 from the final layer.
7. Plot the attention weights using heatmaps.
8. Display the token lists, tensor shapes, and observations.

## Understanding the Attention Heatmap
- **Rows:** Query tokens (the tokens doing the attending).
- **Columns:** Key tokens (the tokens being attended to).
- **Cell values:** Attention weights after softmax.

## Key Observations
- BERT can attend to tokens on both sides of a token.
- GPT-2 uses causal attention, so each token can attend only to previous tokens and itself.
- Each attention row is normalized, with weights summing to 1.
- Different attention heads can learn different attention patterns.

## Requirements
- Python 3.9 or later
- Jupyter Notebook or Google Colab
- Internet connection for downloading pretrained models
- GPU optional; CPU execution is possible but may be slower

## Installation
```bash
pip install torch transformers matplotlib seaborn
```

## How to Run

### Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Week_9.ipynb`.
3. Run the notebook cells from top to bottom.
4. Enter a sentence when prompted.
5. Wait for the pretrained models to download on the first run.

### Jupyter Notebook
1. Open a terminal in the folder containing `Week_9.ipynb`.
2. Install the required packages.
3. Start Jupyter:
   ```bash
   jupyter notebook
   ```
4. Open `Week_9.ipynb` and run the cells in order.

## Important Note
The notebook references `DEFAULT_SENTENCE` when the input is blank, but this variable is not defined in the notebook. Enter a sentence when prompted, or define `DEFAULT_SENTENCE` before running `main()` to avoid a `NameError`.

## Technologies
Python · PyTorch · Hugging Face Transformers · BERT · GPT-2 · Matplotlib · Seaborn · Jupyter Notebook

## License
No license information is specified in the notebook. Add a license file if you plan to distribute this project.
