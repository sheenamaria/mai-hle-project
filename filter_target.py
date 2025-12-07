import json
import pandas as pd


# Load JSON file
with open("dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Prepare filtered posts
filtered_posts = []

for post_id, post_data in data.items():
    annotators = post_data.get("annotators", [])
    
    # Keep the post if any annotator targets "Women"
    if any("Women" in annotator.get("target", []) for annotator in annotators):
        filtered_posts.append({
            "post_id": post_data.get("post_id", ""),
            "post_tokens": post_data.get("post_tokens", []),
            "tokens_str": " ".join(post_data.get("post_tokens", [])),
            "annotators": json.dumps(post_data.get("annotators", [])),  # convert list of dicts to string
            "rationales": json.dumps(post_data.get("rationales", [])),  # convert nested lists to string
            "all_targets": ", ".join([t for a in annotators for t in a.get("target", [])]),  # flat list of all targets
            "all_labels": ", ".join([a.get("label", "") for a in annotators])
        })

# Convert to DataFrame
df = pd.DataFrame(filtered_posts)

# Save to CSV
df.to_csv("posts_with_women_target.csv", index=False, encoding="utf-8")

print(f"Saved {len(df)} posts with target 'Women' to posts_with_women_target.csv")
