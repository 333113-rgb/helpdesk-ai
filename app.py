from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI! This beginner-friendly AI app
    uses machine learning to classify customer support
    requests into three categories:

    - Technology
    - Billing
    - Account Access

    Enter a support request below to see how the AI
    classifies it.
    """
)

st.divider()


# --------------------------------------------------
# 2. LOAD THE EXISTING DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    required_columns = ["request", "category"]

    if not all(column in df.columns for column in required_columns):
        raise ValueError(
            "The CSV must contain 'request' and 'category' columns."
        )

    # Keep only the required columns
    df = df[required_columns].copy()

    # Check for missing or blank values
    for column in required_columns:
        if df[column].isna().any():
            raise ValueError(
                f"The {column} column contains missing values."
            )

        if df[column].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"The {column} column contains blank values."
            )

    # Check total number of requests
    if len(df) != 90:
        raise ValueError(
            "The dataset must contain exactly 90 requests."
        )

    # Check category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


# --------------------------------------------------
# 3. TRAIN AND EVALUATE THE MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    df = load_data(csv_contents)

    X = df["request"]
    y = df["category"]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create the machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# --------------------------------------------------
# 4. CHECK THE CSV AND TRAIN THE MODEL
# --------------------------------------------------

if not DATA_PATH.exists():

    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )

    st.stop()

try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    df = load_data(csv_contents)

    model, accuracy, test_examples = train_model(csv_contents)

except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:

    st.error(
        f"Your dataset could not be loaded: {error}"
    )

    st.stop()


# --------------------------------------------------
# 5. DISPLAY DATASET INFORMATION
# --------------------------------------------------

st.header("📊 Model Information")

st.subheader("Dataset Category Counts")

category_counts = df["category"].value_counts()

st.dataframe(
    category_counts.rename_axis("Category").reset_index(
        name="Number of Requests"
    ),
    hide_index=True,
    use_container_width=True
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Test Accuracy",
        value=f"{accuracy:.1%}"
    )

with col2:
    st.metric(
        label="Test Examples",
        value=test_examples
    )

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)

st.divider()


# --------------------------------------------------
# 6. REQUEST CLASSIFICATION INTERFACE
# --------------------------------------------------

st.header("💬 Classify a Support Request")

st.write(
    "Enter a customer support request in the box below "
    "and click the button to predict its category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: I cannot log into my account "
        "because my password is not working."
    )
)

if st.button(
    "🔍 Classify Request",
    use_container_width=True,
    type="primary"
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        # Make a prediction
        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":

            st.success("💻 Predicted Category: Technology")

        elif prediction == "Billing":

            st.success("💳 Predicted Category: Billing")

        elif prediction == "Account Access":

            st.success("🔐 Predicted Category: Account Access")

        else:

            st.success(f"Predicted Category: {prediction}")


st.divider()


# --------------------------------------------------
# 7. EXAMPLE SUPPORT REQUESTS
# --------------------------------------------------

st.header("📝 Example Support Requests")

st.write("Try these examples to see how the AI works.")

st.markdown(
    """
    **Example 1 – Technology**

    My laptop keeps freezing whenever I open the software.

    **Example 2 – Billing**

    I was charged twice for my monthly subscription.

    **Example 3 – Account Access**

    I forgot my password and cannot log into my account.
    """
)


st.divider()


# --------------------------------------------------
# 8. HOW IT WORKS
# --------------------------------------------------

st.header("⚙️ How It Works")

st.markdown(
    """
    This app uses machine learning to classify support requests.

    **Step 1: Dataset**

    The AI learns from 90 fictional customer support requests,
    with 30 examples in each category.

    **Step 2: Text Processing**

    TF-IDF (Term Frequency-Inverse Document Frequency)
    converts text into numerical features that the model
    can use.

    **Step 3: Model Training**

    Logistic Regression learns patterns from the training
    examples and their categories.

    **Step 4: Prediction**

    When you enter a new request, the trained model predicts
    whether it belongs to Technology, Billing, or Account Access.

    **Step 5: Evaluation**

    The model is evaluated using a separate test dataset
    containing examples it did not train on.
    """
)


# --------------------------------------------------
# 9. CLASSROOM PROTOTYPE DISCLAIMER
# --------------------------------------------------

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption("HelpDesk AI | Beginner Machine Learning Project")