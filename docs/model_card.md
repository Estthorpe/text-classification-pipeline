# Model Card: text-classification-pipeline

## Model Details

- **Model type:** DistilBERT fine-tuned for sequence classification
- **Base model:** distilbert-base-uncased (HuggingFace Hub)
- **Training framework:** HuggingFace Transformers + PyTorch
- **Version:** 1.0.0

## Intended Use

**Primary use case:** Classifying news documents into one of four topic categories for automated routing in legal/compliance/editorial workflows.

**Intended users:** Compliance teams, editorial systems, document management platforms.

**Out-of-scope uses:** This model should NOT be used for:
- Classifying documents outside the training distribution (e.g., legal contracts, financial reports)
- Making decisions with legal or financial consequences without human review
- Any application where misclassification causes safety risk

## Training Data

- **Dataset:** 20 Newsgroups (scikit-learn built-in)
- **Categories used:** sci.med, sci.space, talk.politics.guns, rec.sport.baseball
- **Split:** 70% train / 15% val / 15% test (stratified)
- **Preprocessing:** Email headers, footers, and quotes removed to prevent data leakage

## Evaluation Results

| Metric | Value | Threshold |
|--------|-------|-----------|
| Test Macro F1 | (run `make evaluate` to populate) | 0.80 |

## Limitations

1. **Domain shift:** Performance degrades significantly on documents outside the 4 training categories
2. **Document length:** Documents longer than 256 tokens are truncated. Long documents may lose context
3. **Language:** English only. No multilingual capability
4. **Date:** Training data is from the early 1990s. References to current events may not classify correctly

## Ethical Considerations

- The training data includes a "talk.politics.guns" category. The model does not endorse or oppose any political viewpoint — it classifies based on topic, not sentiment
- The model should not be used to target, censor, or flag individuals based on political speech

## How to Use
```bash
# Start the serving API
make serve

# Classify a document
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "NASA announced a new space mission...", "doc_id": "doc-001"}'
```

## Contact

This model was developed as a portfolio project demonstrating production-grade AI Engineering practices.