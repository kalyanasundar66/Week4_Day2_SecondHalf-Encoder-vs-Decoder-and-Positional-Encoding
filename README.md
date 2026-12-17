# Encoder vs Decoder and Positional Encoding

**Week 4 – Day 2 – Second Half – Task 1**

This project compares encoder-only and decoder-only Transformer architectures, implements sinusoidal positional encoding from scratch, plots the encoding matrix as a heatmap, and demonstrates BERT fill-mask and GPT-2 text generation.

## Project objectives

- Compare encoder-only (BERT-style) and decoder-only (GPT-style) models.
- Implement sinusoidal positional encoding for 10 positions and 8 dimensions.
- Visualize positional encodings using a heatmap.
- Demonstrate BERT's fill-mask capability.
- Demonstrate GPT-2's autoregressive text generation.

## 1. Encoder-only vs Decoder-only

| Comparison | Encoder-only (BERT-style) | Decoder-only (GPT-style) |
|---|---|---|
| How it reads | Uses bidirectional self-attention. Each token can use context from tokens on both its left and right. | Uses causal self-attention and reads left to right. Each token can attend to earlier tokens, not future tokens. |
| What it outputs | Contextual token representations; task-specific heads can predict masked tokens or labels. | Next-token predictions, used repeatedly to generate a sequence. |
| Best tasks | Text classification, sentiment analysis, named entity recognition, and fill-mask prediction. | Text generation, conversational responses, summarisation, and code generation. |
| Example models | BERT, RoBERTa, ALBERT | GPT-2, GPT-3, GPT-4 |

## 2. Sinusoidal positional encoding

Self-attention learns relationships between tokens, but it does not inherently represent the original order of those tokens. Positional encoding adds position-dependent values to token embeddings.

This project creates a matrix with **10 positions** and **8 dimensions**, giving a shape of **(10, 8)**.

For even dimensions:

`PE(position, 2i) = sin(position / 10000^(2i / d_model))`

For odd dimensions:

`PE(position, 2i+1) = cos(position / 10000^(2i / d_model))`

Where:
- `position` is the token position in the sequence.
- `i` identifies the pair of embedding dimensions.
- `d_model` is the embedding size (8 in this task).

### Actual execution result

```text
Positional encoding shape: (10, 8)
Heatmap saved successfully: outputs\positional_encoding_heatmap.png
```

The matrix has 10 rows (positions 0–9) and 8 columns (dimensions 0–7).

### Heatmap output

The heatmap is generated using Matplotlib and saved at:

`outputs/positional_encoding_heatmap.png`

The visualization shows how the sinusoidal values vary across token positions and embedding dimensions.

## 3. Why word order needs positional encoding (4 lines)

1. Self-attention calculates relationships between tokens, but by itself it does not encode their original sequence positions.
2. Without positional information, a model may struggle to distinguish sequences containing the same words in a different order.
3. Word order matters because rearranging words can change a sentence's meaning.
4. Positional encoding adds position information to token embeddings, helping the Transformer use word order.

## 4. BERT fill-mask demonstration

**Model:** `bert-base-uncased`

**Input sentence:**

```text
The capital of France is [MASK].
```

### Actual predictions

| Predicted word | Score |
|---|---:|
| paris | 0.4168 |
| lille | 0.0714 |
| lyon | 0.0634 |
| marseille | 0.0444 |
| tours | 0.0303 |

**Observation:** BERT ranked **Paris** as the top prediction. This demonstrates how an encoder-only model uses context on both sides of a masked token to predict a suitable missing word. These scores are model prediction scores, not guaranteed probabilities of factual correctness.

## 5. GPT-2 text-generation demonstration

**Model:** `gpt2`

**Input prompt:**

```text
Artificial intelligence is
```

### Generation settings

The GPT-2 pipeline uses the following settings:

- `max_new_tokens=40`
- `num_return_sequences=1`
- `do_sample=False`
- `no_repeat_ngram_size=3`
- `pad_token_id=50256`

The `no_repeat_ngram_size=3` setting discourages the model from generating an n-gram (a sequence of three tokens) that has already appeared in the generated text. It helps reduce repeated phrases, although it does not guarantee completely repetition-free output.

### Actual generated text from the latest run

```text
Artificial intelligence is a new field of research that has been in the works for a while now. It is a field that has the potential to revolutionize the way we think about and interact with the world.
```

**Observation:** GPT-2 continued the prompt by predicting one token at a time. With `no_repeat_ngram_size=3`, the latest output avoids the repeated three-token phrase seen in the earlier run and produces a more varied continuation. This setting reduces one form of repetition but does not guarantee that all generated text will be non-repetitive or factually correct.

## 6. Technologies and models used

- Python
- NumPy
- Matplotlib
- PyTorch
- Hugging Face Transformers
- BERT: `bert-base-uncased`
- GPT-2: `gpt2`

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

The latest execution completed all sections and printed:

```text
TASK COMPLETED
```

- Positional encoding matrix generated with shape `(10, 8)`.
- Heatmap saved to `outputs/positional_encoding_heatmap.png`.
- BERT fill-mask pipeline executed and returned five predictions, with `paris` ranked first (score: `0.4168`).
- GPT-2 text-generation pipeline executed successfully using `no_repeat_ngram_size=3`.
- The latest GPT-2 continuation was captured in Section 5 above.

**Note about model-loading messages:** The BERT loading report listed pooler and next-sentence-prediction weights as unexpected for the masked-language-model task. This did not prevent the fill-mask pipeline from running successfully. The latest run completed both model demonstrations and printed `TASK COMPLETED`.
