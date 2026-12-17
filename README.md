# Encoder vs Decoder and Positional Encoding

**Week 4 – Day 2 – Second Half – Task 1**

This project compares encoder-only and decoder-only Transformer architectures, implements sinusoidal positional encoding from scratch, visualizes the encoding values as a heatmap, and demonstrates BERT fill-mask and GPT-2 text generation.

## Project objectives

- Compare encoder-only (BERT-style) and decoder-only (GPT-style) models.
- Generate sinusoidal positional encodings for 10 token positions and 8 embedding dimensions.
- Plot the positional encoding matrix as a heatmap.
- Demonstrate a masked-word prediction with BERT.
- Demonstrate next-token text generation with GPT-2.

## 1. Encoder-only vs Decoder-only

| Comparison | Encoder-only (BERT-style) | Decoder-only (GPT-style) |
|---|---|---|
| How it reads | Reads the input using bidirectional self-attention. Each token can use context from tokens on both its left and right. | Reads tokens from left to right using causal self-attention. Each token can attend to earlier tokens, but not future tokens. |
| What it outputs | Contextual representations; with a task-specific head it can predict masked tokens or output labels. | A probability distribution for the next token, which is used repeatedly to generate text. |
| Best tasks | Text classification, sentiment analysis, named entity recognition, and fill-mask prediction. | Text generation, conversational responses, summarisation, and code generation. |
| Example models | BERT, RoBERTa, ALBERT | GPT-2, GPT-3, GPT-4 |

## 2. Sinusoidal positional encoding

Self-attention processes relationships between tokens, but it does not inherently represent their order. Positional encoding adds a position-dependent value to each token embedding.

This project creates a positional encoding matrix with **10 positions** and **8 dimensions**. The script prints the matrix shape and values.

For even dimensions:

`PE(position, 2i) = sin(position / 10000^(2i / d_model))`

For odd dimensions:

`PE(position, 2i+1) = cos(position / 10000^(2i / d_model))`

Where:
- `position` is the token's position in the sequence.
- `i` identifies the pair of embedding dimensions.
- `d_model` is the embedding size (8 in this exercise).

### Actual run result

```text
Positional encoding shape: (10, 8)
Heatmap saved successfully: outputs\positional_encoding_heatmap.png
```

The generated matrix contains 10 rows (positions 0–9) and 8 columns (dimensions 0–7).

### Heatmap

The script saves the heatmap at:

`outputs/positional_encoding_heatmap.png`

The heatmap displays the sinusoidal values across token positions and embedding dimensions. Lower-frequency dimensions change more gradually across the 10 positions.

## 3. Why word order needs positional encoding

1. Self-attention calculates relationships between tokens, but by itself it does not encode their original sequence positions.
2. Without positional information, the model can struggle to distinguish sequences that contain the same words in a different order.
3. Word order matters because rearranging words can change a sentence's meaning.
4. Positional encoding adds position information to token embeddings, helping the Transformer use word order.

## 4. BERT fill-mask demonstration

**Model:** `bert-base-uncased`

**Input sentence:**

```text
The capital of France is [MASK].
```

### Actual predictions from the run

| Predicted word | Score |
|---|---:|
| paris | 0.4168 |
| lille | 0.0714 |
| lyon | 0.0634 |
| marseille | 0.0444 |
| tours | 0.0303 |

**Observation:** BERT ranked **Paris** as the top prediction. This demonstrates how an encoder-only model uses context on both sides of a masked token to predict a suitable missing word. Scores are model prediction scores, not guaranteed probabilities of factual correctness.

## 5. GPT-2 text-generation demonstration

**Model:** `gpt2`

**Input prompt:**

```text
Artificial intelligence is
```

**Actual generated text from the run:**

```text
Artificial intelligence is a new field of research that has been in the works for a while now. It is a field that has been in the works for a while now. It is a field that has been in the
```

**Observation:** GPT-2 continued the prompt by predicting subsequent tokens. The output also contains repetition, which is useful to note when discussing the limitations of a basic text-generation example.

## 6. Technologies used

- Python
- NumPy
- Matplotlib
- PyTorch
- Hugging Face Transformers
- BERT (`bert-base-uncased`)
- GPT-2 (`gpt2`)

## 7. Project structure

```text
Encoder vs Decoder and Positional Encoding/
│
├── main.py
├── requirements.txt
├── README.md
└── outputs/
    └── positional_encoding_heatmap.png
```

## 8. Installation and execution

Use Python 3.10 or 3.11.

### Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the project

```powershell
python main.py
```

The first run downloads the BERT and GPT-2 model files from Hugging Face, so an internet connection is required.

## 9. Requirements

The `requirements.txt` file contains:

```text
numpy
matplotlib
torch
transformers
```

## 10. Execution summary

The submitted run completed all sections and printed:

```text
TASK COMPLETED
```

- Positional encoding matrix: generated with shape `(10, 8)`.
- Heatmap: saved to `outputs/positional_encoding_heatmap.png`.
- BERT: fill-mask pipeline executed and returned five predictions, with `paris` ranked first.
- GPT-2: text-generation pipeline executed and returned a continuation of the prompt.

**Note:** The Hugging Face unauthenticated-request message is a warning about Hub rate limits. The BERT loading report also listed pooler and next-sentence-prediction weights as unexpected for the masked-language-model task. In this run, both BERT and GPT-2 completed successfully; these messages did not stop execution.
