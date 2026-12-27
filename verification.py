
def verify_prediction(predictions):
    """
    predictions: list of (class_name, confidence)
    confidence must be between 0 and 1.
    """

    if not predictions:
        return {
            "status": "Uncertain",
            "message": "No prediction available.",
            "verified": False
        }

    predictions = sorted(
        predictions,
        key=lambda item: item[1],
        reverse=True
    )

    top_class, top_confidence = predictions[0]

    second_confidence = (
        predictions[1][1] if len(predictions) > 1 else 0
    )

    confidence_percent = top_confidence * 100
    difference = (top_confidence - second_confidence) * 100

    if confidence_percent >= 75 and difference >= 15:
        status = "Higher model confidence"
        message = "Prediction is relatively clear. Expert review is still recommended."

    elif confidence_percent >= 50:
        status = "Moderate confidence"
        message = "Prediction is uncertain. Upload another clear leaf image."

    else:
        status = "Low confidence"
        message = "AI cannot make a reliable prediction. Please try another image."

    return {
        "status": status,
        "predicted_class": top_class,
        "confidence": round(confidence_percent, 2),
        "top2_difference": round(difference, 2),
        "verified": False,
        "message": message,
        "disclaimer": (
            "This is an AI prediction, not a confirmed plant disease diagnosis."
        )
    }
