"""
modules/predictor.py

The core prediction pipeline: merged skills -> MultiLabelBinarizer vector ->
RandomForestClassifier -> Top-N career roles with confidence percentages.

Kept dependency-free from Streamlit so it can be unit tested directly against
the real Module 1-4 artifacts.
"""

import numpy as np


class PredictionError(Exception):
    """Raised when prediction cannot proceed (e.g. no recognized skills)."""
    pass


def predict_careers(merged_skills, vectorizer, model, label_encoder, top_n=5):
    """
    Predict the Top-N most suitable career roles for a given skill set.

    Parameters
    ----------
    merged_skills : list[str] -- final combined skill list (manual + resume)
    vectorizer : sklearn.preprocessing.MultiLabelBinarizer (fit on training skills)
    model : trained RandomForestClassifier
    label_encoder : sklearn.preprocessing.LabelEncoder (fit on Target_Job_Role)
    top_n : int -- how many top roles to return

    Returns
    -------
    dict with:
        recognized_skills   : skills that were part of the model's vocabulary
        unrecognized_skills : skills the model has never seen (ignored in prediction)
        predictions : list of {role, confidence} sorted by confidence desc,
                      length = min(top_n, number of classes)
        all_probabilities : dict {role: confidence} for every one of the 15 roles
                      (used by downstream scoring/explainability modules)

    Raises
    ------
    PredictionError : if none of the supplied skills are recognized by the model.
    """
    vocabulary = set(vectorizer.classes_)
    recognized = [s for s in merged_skills if s in vocabulary]
    unrecognized = [s for s in merged_skills if s not in vocabulary]

    if len(recognized) == 0:
        raise PredictionError(
            "None of the entered/extracted skills are recognized by the trained "
            "model. Please select at least one skill from the provided list, or "
            "upload a resume containing recognizable technical/soft skills."
        )

    # MultiLabelBinarizer.transform expects an iterable of iterables.
    feature_vector = vectorizer.transform([recognized])

    # Align predict_proba's column order with label_encoder's role names --
    # RandomForestClassifier.classes_ holds the *encoded integer* labels in
    # the order predict_proba's columns are returned, which is not guaranteed
    # to be [0, 1, 2, ...] unless we double check, so map explicitly rather
    # than assuming order.
    probabilities = model.predict_proba(feature_vector)[0]
    encoded_classes = model.classes_  # integer labels, in predict_proba column order
    role_names = label_encoder.inverse_transform(encoded_classes)

    all_probabilities = {
        role: float(prob) * 100.0 for role, prob in zip(role_names, probabilities)
    }

    ranked = sorted(all_probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_predictions = [
        {"role": role, "confidence": round(confidence, 2)}
        for role, confidence in ranked[:top_n]
    ]

    return {
        "recognized_skills": sorted(recognized),
        "unrecognized_skills": sorted(unrecognized),
        "predictions": top_predictions,
        "all_probabilities": all_probabilities,
    }
