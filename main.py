"""
Week 4 - Day 2 - Task 1
Encoder vs Decoder and Positional Encoding

This script:
1. Creates sinusoidal positional encodings for 10 positions and 8 dimensions.
2. Saves a heatmap of the positional encodings.
3. Runs one BERT fill-mask example.
4. Runs one GPT-2 text-generation example.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from transformers import pipeline


def create_positional_encoding(number_of_positions, embedding_size):
    """Create the original sinusoidal positional encoding matrix."""
    positional_encoding = np.zeros((number_of_positions, embedding_size))

    for position in range(number_of_positions):
        for dimension in range(embedding_size):
            angle = position / (10000 ** (2 * (dimension // 2) / embedding_size))

            if dimension % 2 == 0:
                positional_encoding[position, dimension] = math.sin(angle)
            else:
                positional_encoding[position, dimension] = math.cos(angle)

    return positional_encoding


def plot_positional_encoding(positional_encoding, output_path):
    """Plot and save the positional encoding matrix as a heatmap."""
    plt.figure(figsize=(10, 6))

    image = plt.imshow(
        positional_encoding,
        cmap="coolwarm",
        aspect="auto"
    )

    plt.colorbar(image, label="Encoding value")
    plt.title("Sinusoidal Positional Encoding (10 Positions, 8 Dimensions)")
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Token Position")

    plt.xticks(range(positional_encoding.shape[1]))
    plt.yticks(range(positional_encoding.shape[0]))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"\nHeatmap saved successfully: {output_path}")


def run_bert_fill_mask():
    """Use BERT to predict a missing word in a sentence."""
    print("\n" + "=" * 60)
    print("BERT - FILL MASK EXAMPLE")
    print("=" * 60)

    fill_mask = pipeline(
        task="fill-mask",
        model="bert-base-uncased"
    )

    sentence = "The capital of France is [MASK]."
    predictions = fill_mask(sentence)

    print("Input sentence:", sentence)
    print("\nBERT predictions:")

    for prediction in predictions[:5]:
        print(
            f"Word: {prediction['token_str'].strip():<15} "
            f"Score: {prediction['score']:.4f}"
        )


def run_gpt2_text_generation():
    """Use GPT-2 to continue a text prompt."""
    print("\n" + "=" * 60)
    print("GPT-2 - TEXT GENERATION EXAMPLE")
    print("=" * 60)

    text_generator = pipeline(
        task="text-generation",
        model="gpt2"
    )

    prompt = "Artificial intelligence is"
    result = text_generator(
        prompt,
        max_new_tokens=40,
        num_return_sequences=1,
        do_sample=False,
        no_repeat_ngram_size=3,
        pad_token_id=50256
    )

    print("Input prompt:", prompt)
    print("\nGenerated text:")
    print(result[0]["generated_text"])


def main():
    print("=" * 60)
    print("ENCODER VS DECODER AND POSITIONAL ENCODING")
    print("=" * 60)

    output_folder = Path("outputs")
    output_folder.mkdir(exist_ok=True)

    # Part 1: Create positional encoding for 10 positions and 8 dimensions.
    print("\nPART 1: SINUSOIDAL POSITIONAL ENCODING")

    positional_encoding = create_positional_encoding(
        number_of_positions=10,
        embedding_size=8
    )

    print("Positional encoding shape:", positional_encoding.shape)
    print("\nPositional encoding matrix:")
    print(np.round(positional_encoding, 4))

    # Part 2: Create the heatmap.
    heatmap_path = output_folder / "positional_encoding_heatmap.png"
    plot_positional_encoding(positional_encoding, heatmap_path)

    # Part 3: BERT fill-mask example.
    run_bert_fill_mask()

    # Part 4: GPT-2 text-generation example.
    run_gpt2_text_generation()

    print("\n" + "=" * 60)
    print("TASK COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
