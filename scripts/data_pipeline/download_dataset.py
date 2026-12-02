
from datasets import load_dataset

print("Downloading SQuAD 2.0 validation dataset...")

dataset = load_dataset(
    "rajpurkar/squad_v2",
    split="validation"
)

print("\nDataset downloaded successfully!")
print(f"Total questions: {len(dataset)}")

print("\nFirst example:")
print(dataset[0])
