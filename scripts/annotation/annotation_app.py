
import json
import random
import html
import os
import tempfile

from pathlib import Path

import streamlit as st


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data/processed/candidate_answers.jsonl"
ANNOTATION_DIR = ROOT / "data/annotations"

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="LLM Judge Human Annotation",
    layout="wide"
)


# ==================================================
# 2. LOAD DATASET
# ==================================================

@st.cache_data
def load_records():
    records = []

    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


records = load_records()

if not records:
    st.error("The candidate answer dataset is empty.")
    st.stop()


# ==================================================
# 3. ANNOTATION STORAGE
# ==================================================

def annotation_path(annotator):
    return ANNOTATION_DIR / f"{annotator}.json"


def load_annotations(annotator):
    path = annotation_path(annotator)

    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            annotations = json.load(file)

        if not isinstance(annotations, dict):
            raise ValueError("Annotation file must contain a JSON object.")

        return annotations

    except (json.JSONDecodeError, ValueError) as error:
        st.error(
            f"Could not read {path.name}: {error}. "
            "Please check or restore the annotation file."
        )
        st.stop()


def find_first_unanswered(ordered_records, annotations):
    """Return the index of the first record without a saved annotation."""
    for i, record in enumerate(ordered_records):
        record_id = record.get("id")
        annotation = annotations.get(record_id)

        # The app saves a complete annotation dictionary only after Save.
        # An uncertain annotation is still a completed annotation.
        if not isinstance(annotation, dict) or not annotation:
            return i

    return None


def save_annotations(annotator, annotations):
    """
    Save annotations safely.

    Write to a temporary file first, then replace the
    original JSON file. This helps prevent data loss
    if the application stops during saving.
    """

    path = annotation_path(annotator)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=ANNOTATION_DIR,
            suffix=".tmp",
            delete=False
        ) as temp_file:

            temp_path = Path(temp_file.name)

            json.dump(
                annotations,
                temp_file,
                indent=2,
                ensure_ascii=False
            )

            temp_file.flush()
            os.fsync(temp_file.fileno())

        # Replace the old file only after writing is complete
        os.replace(temp_path, path)

    except Exception:
        if temp_path and temp_path.exists():
            temp_path.unlink()

        raise


# ==================================================
# 4. ANNOTATOR SELECTION
# ==================================================

def reset_index():
    st.session_state.current_index = 0


annotator = st.selectbox(
    "Annotator",
    ["annotator_1", "annotator_2"],
    on_change=reset_index
)

annotations = load_annotations(annotator)


# ==================================================
# 5. RANDOMIZED QUESTION ORDER
# ==================================================

seed = 101 if annotator == "annotator_1" else 202

ordered_records = records.copy()

random.Random(seed).shuffle(ordered_records)


# ==================================================
# 6. NAVIGATION STATE
# ==================================================

if "current_index" not in st.session_state:
    st.session_state.current_index = 0

total = len(ordered_records)

index = st.session_state.current_index

# Keep index within valid bounds
index = max(0, min(index, total - 1))

st.session_state.current_index = index

# Navigation controls: these do not modify or save existing annotations.
st.subheader("Question Navigation")
nav_col1, nav_col2 = st.columns([2, 1])

with nav_col1:
    with st.form(key=f"jump_form_{index}"):
        question_number = st.number_input(
            "Go to question number (randomized order)",
            min_value=1,
            max_value=total,
            value=index + 1,
            step=1,
            key=f"jump_question_number_{index}"
        )
        jump_button = st.form_submit_button("Jump to Question")

    if jump_button:
        st.session_state.current_index = int(question_number) - 1
        st.rerun()

with nav_col2:
    if st.button("Resume from Unanswered", use_container_width=True):
        unanswered_index = find_first_unanswered(
            ordered_records, annotations
        )

        if unanswered_index is None:
            st.success("All questions have been annotated.")
        else:
            st.session_state.current_index = unanswered_index
            st.rerun()

record = ordered_records[index]

record_id = record["id"]

existing = annotations.get(record_id, {})


# ==================================================
# 7. PROGRESS
# ==================================================

# Count only annotations belonging to this dataset
completed = sum(
    1 for item in records
    if item["id"] in annotations
)

st.title("Human Evaluation of QA Answers")

st.caption(
    "Evaluate whether the candidate answer is correct "
    "and supported by the provided context."
)

st.progress(completed / total)

st.write(
    f"**Question {index + 1} of {total}**"
    f" | **Completed: {completed}/{total}**"
)


# ==================================================
# 8. QUESTION
# ==================================================

st.subheader("Question")

st.markdown(record.get("question", ""))


# ==================================================
# 9. CONTEXT
# ==================================================

st.subheader("Context")

context = record.get("context", "")

context_html = html.escape(context)

st.markdown(
    f"""
    <div style="
        max-height: 350px;
        overflow-y: auto;
        padding: 16px;
        border: 1px solid #88888855;
        border-radius: 8px;
        line-height: 1.7;
        font-size: 16px;
        white-space: pre-wrap;
    ">
        {context_html}
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 10. REFERENCE AND CANDIDATE ANSWERS
# ==================================================

col1, col2 = st.columns(2)

with col1:
    st.subheader("Reference Answer")

    reference_answers = record.get(
        "reference_answers", []
    )

    # Remove duplicate answers while preserving order
    unique_answers = list(
        dict.fromkeys(reference_answers)
    )

    if unique_answers:
        for answer in unique_answers:
            st.markdown(f"- {answer}")
    else:
        st.write("No reference answer available.")


with col2:
    st.subheader("Candidate Answer")

    candidate = record.get(
        "candidate_answer", ""
    ) or ""

    if candidate.strip():
        st.info(candidate)
    else:
        st.warning("The model returned an empty answer.")


# ==================================================
# 11. PREPARE EXISTING ANNOTATION VALUES
# ==================================================

correctness_options = [
    "Correct",
    "Incorrect",
    "Uncertain"
]

saved_correctness = existing.get("correctness")

saved_status = existing.get("answer_status")

# Convert saved numeric values into radio labels
if saved_status == "uncertain" or saved_correctness is None and "correctness" in existing:

    previous_correctness = "Uncertain"

elif saved_correctness == 1:

    previous_correctness = "Correct"

elif saved_correctness == 0:

    previous_correctness = "Incorrect"

elif saved_correctness in correctness_options:

    previous_correctness = saved_correctness

else:

    previous_correctness = "Correct"


# Restore quality safely
try:
    previous_quality = int(
        existing.get("answer_quality", 3)
    )
except (ValueError, TypeError):
    previous_quality = 3

if previous_quality not in [1, 2, 3, 4, 5]:
    previous_quality = 3


previous_rationale = existing.get(
    "rationale", ""
) or ""


# ==================================================
# 12. ANNOTATION FORM
# ==================================================

st.divider()

st.subheader("Your Evaluation")

quality_labels = {
    1: "1 — Completely wrong or unusable",
    2: "2 — Mostly incorrect",
    3: "3 — Partially correct",
    4: "4 — Correct, with minor issues",
    5: "5 — Fully correct and clear"
}


with st.form(key=f"annotation_form_{record_id}"):

    correctness = st.radio(
        "Is the candidate answer correct?",
        correctness_options,
        index=correctness_options.index(
            previous_correctness
        ),
        horizontal=True,
        key=f"correctness_{record_id}"
    )

    quality = st.select_slider(
        "Answer quality",
        options=[1, 2, 3, 4, 5],
        value=previous_quality,
        format_func=lambda score: quality_labels[score],
        key=f"quality_{record_id}"
    )

    rationale = st.text_area(
        "Optional note (only if needed)",
        value=previous_rationale,
        placeholder=(
            "Add a note only if the answer is "
            "ambiguous or needs explanation..."
        ),
        key=f"rationale_{record_id}"
    )

    st.caption(
        "Your annotation is saved when you click "
        "Save, Previous, or Next below."
    )

    # All navigation buttons are inside the form.
    # Therefore, navigation submits and saves the
    # current annotation before changing questions.

    button_col1, button_col2, button_col3 = st.columns(3)

    with button_col1:
        previous_button = st.form_submit_button(
            "Save & Previous",
            disabled=(index == 0)
        )

    with button_col2:
        save_button = st.form_submit_button(
            "Save",
            type="primary"
        )

    with button_col3:
        next_button = st.form_submit_button(
            "Save & Next",
            disabled=(index == total - 1)
        )


# ==================================================
# 13. SAVE ANNOTATION
# ==================================================

if save_button or previous_button or next_button:

    # Determine correctness and answer status
    if correctness == "Uncertain":

        answer_status = "uncertain"
        correctness_value = None

    elif not candidate.strip():

        if correctness == "Correct":
            answer_status = "abstained_correctly"
            correctness_value = 1

        else:
            answer_status = "abstained_incorrectly"
            correctness_value = 0

    else:

        if correctness == "Correct":
            answer_status = "correct"
            correctness_value = 1

        else:
            answer_status = "incorrect"
            correctness_value = 0


    # Update current annotation
    annotations[record_id] = {
        "id": record_id,
        "correctness": correctness_value,
        "answer_status": answer_status,
        "answer_quality": quality,
        "rationale": rationale.strip()
    }


    # Save to disk
    try:

        save_annotations(
            annotator,
            annotations
        )

    except Exception as error:

        st.error(
            f"Failed to save annotation: {error}"
        )

        st.stop()


    # Navigate only after successful saving
    if previous_button:

        st.session_state.current_index = index - 1
        st.rerun()

    elif next_button:

        st.session_state.current_index = index + 1
        st.rerun()

    else:

        st.success(
            f"Saved successfully! "
            f"Annotation file: {annotator}.json"
        )
