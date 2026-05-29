from datasets import load_dataset
import json
import os

# Download English Quotes dataset from Hugging Face
dataset = load_dataset("Abirate/english_quotes")



# Save as JSONL format expected by the assignment
output_path = "data/raw/quotes.jsonl"

with open(output_path, "w", encoding="utf-8") as f:
    for item in dataset["train"]:
        quote = item["quote"].strip()
        author = item.get("author", "").strip()

        if len(quote) < 20:
            continue

        text = quote
        if author:
            text = f"{quote} — {author}"

        f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

print(f"Saved dataset to {output_path}")