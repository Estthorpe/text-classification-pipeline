import sys
from pathlib import Path

import streamlit as st

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Text Classification Pipeline",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)
# set_page_config must be the FIRST Streamlit call in the script.
# layout="wide": uses full browser width — better for showing scores.

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Text Classifier")
    st.markdown("---")
    st.markdown("### About This System")
    st.markdown(
        "Production-grade NLP pipeline built with:\n"
        "- **DistilBERT** fine-tuned on 20 Newsgroups\n"
        "- **FastAPI** inference backend\n"
        "- **Pydantic** data contracts\n"
        "- **Pandera** schema validation\n"
        "- **MLflow** experiment tracking\n"
        "- **pytest** evaluation gates"
    )
    st.markdown("---")
    st.markdown("### Model Performance")
    st.metric(label="Test Macro F1", value="0.9289")
    st.metric(label="Validation Macro F1", value="0.9216")
    st.metric(label="Training Categories", value="4")
    st.markdown("---")
    st.markdown("### Categories")
    st.markdown(
        "- 🔬 `sci.med` — Medical / Health\n"
        "- 🚀 `sci.space` — Space / NASA\n"
        "- ⚾ `rec.sport.baseball` — Baseball\n"
        "- 🔫 `talk.politics.guns` — Politics / Guns"
    )

# ── Load model (cached so it only loads once) ─────────────────────────────────
@st.cache_resource
# @st.cache_resource: Streamlit's caching decorator for expensive resources.

def load_model():
    """Load model and tokeniser into memory once at startup."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.config.settings import get_settings

    settings = get_settings()
    model_path = settings.serving.model_path

    if not Path(model_path).exists():
        return None, None, None, None

    tokeniser = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    # eval(): disable dropout for deterministic inference

    # Build id_to_label mapping
    id_to_label = {
        int(k): v
        for k, v in model.config.id2label.items()
    }
    settings = get_settings()
    return tokeniser, model, id_to_label, settings


tokeniser, model, id_to_label, settings = load_model()

# ── Main content ──────────────────────────────────────────────────────────────
st.title("📄 Text Classification Pipeline")
st.markdown(
    "A production-grade NLP system that classifies documents into topic categories. "
    "Built to demonstrate end-to-end AI Engineering capability."
)
st.markdown("---")

# ── Model status check ────────────────────────────────────────────────────────
if model is None:
    st.error(
        "Model not loaded. Run `python -m src.models.train` first, "
        "then restart this app."
    )
    st.stop()
    # st.stop(): halts execution of the rest of the script.
    # The user sees the error message and nothing else renders below it.

st.success("Model loaded and ready — DistilBERT fine-tuned, macro F1: 0.9289")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Classify Document", "📦 Batch Classify", "📊 Model Info"])
# Tabs divide the interface into sections without page navigation.

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single document classification
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Classify a Single Document")
    st.markdown("Paste or type any document text below and click **Classify**.")

    # Example texts for quick demonstration
    example_texts = {
        "Select an example...": "",
        "🚀 Space example": (
            "NASA scientists announced the discovery of water ice near the lunar south pole. "
            "The findings from the Artemis mission suggest that future crewed lunar missions "
            "could use this resource for drinking water and rocket fuel production."
        ),
        "⚾ Baseball example": (
            "The Yankees defeated the Red Sox in extra innings last night. "
            "Aaron Judge hit his 45th home run of the season, cementing his place "
            "as the frontrunner for the AL MVP award. The bullpen held on for the win."
        ),
        "🔬 Medical example": (
            "Researchers at Johns Hopkins have published a new study on the efficacy "
            "of mRNA vaccines in preventing severe illness. The clinical trial involved "
            "over 10,000 participants across multiple age groups and comorbidity profiles."
        ),
        "🔫 Politics example": (
            "The Senate voted on the proposed firearms legislation yesterday. "
            "Supporters argue the bill strengthens background checks while opponents "
            "contend it infringes on Second Amendment rights. The vote was 52 to 48."
        ),
    }

    selected_example = st.selectbox(
        "Quick examples (optional):",
        options=list(example_texts.keys()),
    )

    # Pre-fill text area if example selected
    default_text = example_texts[selected_example]

    user_text = st.text_area(
        label="Document text:",
        value=default_text,
        height=180,
        placeholder="Paste document text here (minimum 10 characters)...",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        classify_btn = st.button("Classify", type="primary", use_container_width=True)
        # type="primary": blue button — visually prominent

    if classify_btn:
        if len(user_text.strip()) < 10:
            st.warning("Please enter at least 10 characters.")
        else:
            # ── Run inference ─────────────────────────────────────────────────
            with st.spinner("Classifying..."):
                import torch
                import numpy as np

                encoding = tokeniser(
                    [user_text.strip()],
                    max_length=settings.model.max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )

                with torch.no_grad():
                    outputs = model(
                        input_ids=encoding["input_ids"],
                        attention_mask=encoding["attention_mask"],
                    )

                probs = torch.nn.functional.softmax(
                    outputs.logits, dim=1
                ).numpy()[0]
                # [0]: get the first (only) row — we sent one document

                pred_id = int(np.argmax(probs))
                predicted_label = id_to_label[pred_id]
                confidence = float(probs[pred_id])

                all_scores = {
                    id_to_label[i]: float(probs[i])
                    for i in range(len(probs))
                }

            # ── Display results ───────────────────────────────────────────────
            st.markdown("---")
            st.subheader("Result")

            res_col1, res_col2 = st.columns(2)

            with res_col1:
                # Emoji map for visual appeal
                label_emoji = {
                    "sci.space":           "🚀",
                    "sci.med":             "🔬",
                    "rec.sport.baseball":  "⚾",
                    "talk.politics.guns":  "🔫",
                }
                emoji = label_emoji.get(predicted_label, "📄")

                st.metric(
                    label="Predicted Category",
                    value=f"{emoji} {predicted_label}",
                )
                st.metric(
                    label="Confidence",
                    value=f"{confidence:.1%}",
                    # :.1% formats 0.9971 as "99.7%"
                )

            with res_col2:
                st.markdown("**All category scores:**")
                # Sort scores descending for readability
                sorted_scores = sorted(
                    all_scores.items(),
                    key=lambda x: x[1],
                    reverse=True,
                )
                for label, score in sorted_scores:
                    emoji = label_emoji.get(label, "")
                    st.progress(
                        score,
                        text=f"{emoji} {label}: {score:.1%}",
                    )
                    # st.progress: renders a progress bar (0.0 to 1.0)
                    # text: label shown alongside the bar

            # Token count info
            tokens = tokeniser(
                user_text.strip(),
                truncation=True,
                max_length=settings.model.max_length,
            )
            token_count = len(tokens["input_ids"])
            if token_count >= settings.model.max_length:
                st.warning(
                    f"Document was truncated to {settings.model.max_length} tokens. "
                    f"Content beyond this limit was not seen by the model."
                )
            else:
                st.caption(f"Document length: {token_count} tokens (max: {settings.model.max_length})")


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch classification
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Batch Classify Multiple Documents")
    st.markdown(
        "Enter one document per line. Each line is classified independently."
    )

    batch_input = st.text_area(
        label="Documents (one per line):",
        height=200,
        placeholder=(
            "NASA launched a probe to Jupiter...\n"
            "The Yankees won the World Series...\n"
            "New cancer treatment shows promise..."
        ),
    )

    if st.button("Classify Batch", type="primary"):
        lines = [l.strip() for l in batch_input.strip().split("\n") if len(l.strip()) >= 10]
        # Filter out lines shorter than 10 chars — same rule as the API

        if len(lines) == 0:
            st.warning("No valid lines found. Each line must be at least 10 characters.")
        else:
            import torch
            import numpy as np

            with st.spinner(f"Classifying {len(lines)} documents..."):
                encoding = tokeniser(
                    lines,
                    max_length=settings.model.max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    outputs = model(
                        input_ids=encoding["input_ids"],
                        attention_mask=encoding["attention_mask"],
                    )
                probs = torch.nn.functional.softmax(
                    outputs.logits, dim=1
                ).numpy()

            # Build results table
            import pandas as pd
            results = []
            label_emoji = {
                "sci.space": "🚀", "sci.med": "🔬",
                "rec.sport.baseball": "⚾", "talk.politics.guns": "🔫",
            }
            for i, (line, prob_row) in enumerate(zip(lines, probs)):
                pred_id = int(np.argmax(prob_row))
                predicted = id_to_label[pred_id]
                results.append({
                    "Document": line[:80] + ("..." if len(line) > 80 else ""),
                    "Prediction": f"{label_emoji.get(predicted, '')} {predicted}",
                    "Confidence": f"{float(prob_row[pred_id]):.1%}",
                })

            st.success(f"Classified {len(results)} documents")
            st.dataframe(
                pd.DataFrame(results),
                use_container_width=True,
                hide_index=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model information
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Model Information")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Macro F1", "0.9289")
    col2.metric("Val Macro F1", "0.9216")
    col3.metric("Parameters", "66M")
    col4.metric("Categories", "4")

    st.markdown("---")
    st.markdown("### Evaluation Results by Category")

    import pandas as pd
    # These are the actual results from our evaluation run
    results_data = {
        "Category": [
            "rec.sport.baseball",
            "sci.med",
            "sci.space",
            "talk.politics.guns",
            "Macro Average",
        ],
        "Precision": [0.97, 0.91, 0.95, 0.92, 0.94],
        "Recall":    [0.96, 0.93, 0.93, 0.93, 0.94],
        "F1 Score":  [0.97, 0.92, 0.94, 0.93, 0.93],
    }
    st.dataframe(
        pd.DataFrame(results_data),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("### Slice Evaluation (by Document Length)")

    slice_data = {
        "Length Slice":  ["Short", "Medium-Short", "Medium-Long", "Long"],
        "Macro F1":      [0.8392,  0.9333,          0.9638,         0.9742],
        "N Documents":   [143,     140,              139,            141],
        "Observation": [
            "Shorter docs are harder — less context for the model",
            "Solid performance across medium documents",
            "Strong performance — sufficient context",
            "Best performance — full context available",
        ],
    }
    st.dataframe(
        pd.DataFrame(slice_data),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("### Architecture")
    st.code("""
Raw Documents
    │
    ▼
Pydantic Validation (RawDocument schema)
    │
    ▼
Pandera DataFrame Contracts (null checks, range validation)
    │
    ▼
Stratified Train/Val/Test Split (70/15/15, seed=42)
    │
    ▼
DistilBERT Tokenisation (max_length=256)
    │
    ├── TF-IDF + LogReg Baseline (macro F1: ~0.85)
    │
    └── DistilBERT Fine-tuning (macro F1: 0.9289)
            │
            ▼
    Evaluation Harness
    (F1 gate, confusion matrix, slice analysis)
            │
            ▼
    FastAPI Serving (/classify, /classify_batch)
    + Streamlit Demo App
    """, language="text")

    st.markdown("---")
    st.markdown(
        "**GitHub:** [text-classification-pipeline](https://github.com/YOUR_estthorpe/text-classification-pipeline)"
    )