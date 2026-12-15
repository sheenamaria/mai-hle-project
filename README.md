# SheWrite · Detecting and rewriting misogynistic language

## Project Overview

SheWrite uses a **two-stage pipeline** to address misogynistic language in social media posts. First, it detects harmful words in context. Then it rewrites the flagged text with the goal of preserving the author’s meaning.

1. **Dataset analysis.** We examined class imbalance and annotator agreement in HateXplain, then filtered 20,148 posts down to 4,522 where annotators identified women or no specific group as the target.
2. **Data preparation.** We scored each word by the proportion of annotators who marked it as harmful and split the posts into training, validation and test sets.
3. **Word-level detection.** We fine-tuned BERT, ToxicBERT and HateBERT, tuned detection thresholds and compared precision, recall and F1.
4. **Targeted rewriting.** We masked the flagged words and compared five configurations of T5, BERT and HateBERT for generating replacements in context.
5. **Evaluation.** We checked whether the detector still flagged each rewrite and measured changes in toxicity, fluency and meaning.

[📄 View the full project report (PDF)](./report.pdf)
