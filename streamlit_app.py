from pathlib import Path
from urllib.parse import urlparse
import re

import joblib
import pandas as pd
import streamlit as st


# This must be the first Streamlit command in the script.
st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="centered",
)


APP_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = APP_FOLDER / "phishing_model.pkl"
FEATURE_COLUMNS_PATH = APP_FOLDER / "feature_columns.pkl"


@st.cache_resource
def load_model_artifacts():
    """Load the trained model and its expected feature-column order."""
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    return model, feature_columns


def is_valid_url(url: str) -> bool:
    """Check that the input is an HTTP or HTTPS URL with a domain."""
    parsed_url = urlparse(url)

    return (
        parsed_url.scheme in ["http", "https"]
        and bool(parsed_url.netloc)
    )


def extract_url_features(url: str) -> dict[str, int]:
    """Convert a raw URL into the numeric features expected by the model."""
    features = {
        "url_length": len(url),
        "n_dots": url.count("."),
        "n_hypens": url.count("-"),
        "n_underline": url.count("_"),
        "n_slash": url.count("/"),
        "n_questionmark": url.count("?"),
        "n_equal": url.count("="),
        "n_at": url.count("@"),
        "n_and": url.count("&"),
        "n_exclamation": url.count("!"),
        "n_space": url.count(" ") + url.count("%20"),
        "n_tilde": url.count("~"),
        "n_comma": url.count(","),
        "n_plus": url.count("+"),
        "n_asterisk": url.count("*"),
        "n_hastag": url.count("#"),
        "n_dollar": url.count("$"),
        "n_percent": url.count("%"),
    }

    # Ignore the normal // belonging to http:// or https://.
    redirection_count = url.count("//")
    if url.startswith(("http://", "https://")):
        redirection_count -= 1

    features["n_redirection"] = max(redirection_count, 0)
    return features


def get_risk_level(phishing_probability: float) -> str:
    """Convert the phishing probability into a risk category."""
    if phishing_probability >= 0.70:
        return "High"
    if phishing_probability >= 0.40:
        return "Medium"
    return "Low"


def get_suspicious_characteristics(
    url: str,
    features: dict[str, int],
) -> list[str]:
    """Describe structural patterns that may make the URL suspicious."""
    reasons = []

    if features["url_length"] > 75:
        reasons.append(
            f"Unusually long URL ({features['url_length']} characters)."
        )

    if features["n_hypens"] >= 2:
        reasons.append(
            f"Contains multiple hyphens ({features['n_hypens']}), "
            "which may be used to imitate a brand name."
        )

    if features["n_at"] > 0:
        reasons.append(
            "Contains an @ symbol, which may obscure the real destination."
        )

    if features["n_redirection"] > 0:
        reasons.append(
            "Contains extra // segments that may indicate redirection or obfuscation."
        )

    if features["n_equal"] >= 3 or features["n_and"] >= 2:
        reasons.append(
            "Contains an unusually large number of URL parameters."
        )

    if features["n_underline"] > 0 and features["n_hypens"] > 0:
        reasons.append(
            "Mixes underscores and hyphens, which may indicate obfuscation."
        )

    if features["n_percent"] > 2:
        reasons.append(
            "Contains substantial percent encoding that may hide characters."
        )

    if re.search(r"://(\d{1,3}\.){3}\d{1,3}", url):
        reasons.append(
            "Uses a raw IP address instead of a normal domain name."
        )

    if not reasons:
        reasons.append(
            "No strongly suspicious structural patterns were detected."
        )

    return reasons


def get_recommended_actions(risk_level: str) -> list[str]:
    """Return safety recommendations appropriate to the detected risk."""
    if risk_level == "High":
        return [
            "Do not enter passwords, card numbers, or personal information.",
            "Close the page and visit the service through its official address.",
            "Report the URL to the relevant IT or security team.",
        ]

    if risk_level == "Medium":
        return [
            "Check the domain name carefully before entering information.",
            "Confirm that HTTPS is used and that the website is expected.",
            "Contact the organisation through a known official channel when unsure.",
        ]

    return [
        "The URL looks structurally normal, but this does not guarantee that it is safe.",
        "Confirm the domain and HTTPS connection before entering sensitive information.",
    ]


st.title("🛡️ Phishing URL Detector")
st.write(
    """
    Paste a URL below. The trained machine learning model will analyse its
    structure and estimate whether it is legitimate or phishing.
    """
)

try:
    trained_model, FEATURE_COLUMNS = load_model_artifacts()
except FileNotFoundError as error:
    st.error(
        "The trained model files could not be found. Run all cells in "
        "`phishing_detector_app.ipynb` first, then place "
        "`phishing_model.pkl` and `feature_columns.pkl` in this folder."
    )
    st.code(str(error))
    st.stop()
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.exception(error)
    st.stop()


url_input = st.text_input(
    "Enter a URL to check:",
    placeholder="https://example.com/login",
)

check_button = st.button(
    "Analyse URL",
    type="primary",
)

if check_button:
    cleaned_url = url_input.strip()

    if not cleaned_url:
        st.warning("Please enter a URL first.")

    elif not is_valid_url(cleaned_url):
        st.warning(
            "Please enter a valid URL beginning with http:// or https://."
        )
        st.stop()

    else:
        extracted_features = extract_url_features(cleaned_url)

        missing_features = [
            column
            for column in FEATURE_COLUMNS
            if column not in extracted_features
        ]

        if missing_features:
            st.error(
                "The application could not generate all features required "
                "by the trained model."
            )
            st.write("Missing features:", missing_features)
            st.stop()

        feature_row = pd.DataFrame(
            [extracted_features],
            columns=FEATURE_COLUMNS,
        )

        prediction = int(trained_model.predict(feature_row)[0])
        probabilities = trained_model.predict_proba(feature_row)[0]
        model_classes = list(trained_model.classes_)

        predicted_class_index = model_classes.index(prediction)
        confidence = float(probabilities[predicted_class_index])

        if 1 in model_classes:
            phishing_class_index = model_classes.index(1)
            phishing_probability = float(
                probabilities[phishing_class_index]
            )
        else:
            phishing_probability = 0.0

        risk_level = get_risk_level(phishing_probability)
        reasons = get_suspicious_characteristics(
            cleaned_url,
            extracted_features,
        )
        actions = get_recommended_actions(risk_level)

        if prediction == 1:
            st.error("Result: Phishing")
        else:
            st.success("Result: Legitimate")

        metric_column_1, metric_column_2 = st.columns(2)
        metric_column_1.metric(
            "Prediction confidence",
            f"{confidence * 100:.1f}%",
        )
        metric_column_2.metric(
            "Phishing probability",
            f"{phishing_probability * 100:.1f}%",
        )

        risk_display = {
            "Low": "🟢 Low",
            "Medium": "🟠 Medium",
            "High": "🔴 High",
        }
        st.subheader(f"Risk level: {risk_display[risk_level]}")

        st.write("**Suspicious URL characteristics detected:**")
        for reason in reasons:
            st.write(f"- {reason}")

        st.write("**Recommended safety actions:**")
        for action in actions:
            st.write(f"- {action}")

        with st.expander("View the extracted features used by the model"):
            st.dataframe(
                feature_row,
                use_container_width=True,
            )

st.caption(
    "This tool estimates risk from URL structure only. "
    "It should not be treated as a guarantee that a website is safe."
)
