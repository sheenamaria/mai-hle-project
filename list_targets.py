import json

with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)


all_labels = set()
all_targets = set()

for post in data.values():
    for annotator in post.get("annotators", []):
        # Add label
        all_labels.add(annotator.get("label", ""))
        # Add all targets
        all_targets.update(annotator.get("target", []))

print("Unique labels:", all_labels)
print("Unique targets:", all_targets)
