import json

import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("models/titanic_model.onnx")

# Training minimum and maximum of Age and Fare, saved by the notebook
with open("models/scaler.json") as f:
    SCALER = json.load(f)

input_name = session.get_inputs()[0].name

output_name = session.get_outputs()[0].name

FEATURE_ORDER = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

def predict(input_data):
    """Predict from features in FEATURE_ORDER, with Age in years and Fare unscaled."""

    input_data = list(input_data)
    for feature, limits in SCALER.items():
        i = FEATURE_ORDER.index(feature)
        input_data[i] = (input_data[i] - limits["min"]) / (limits["max"] - limits["min"])

    input_data = np.array(input_data, dtype=np.float32).reshape(1, -1)

    result = session.run([output_name], {input_name: input_data})

    # The model returns a logit, so a sigmoid turns it into a probability
    probability = 1 / (1 + np.exp(-result[0].item()))

    prediction = int(probability > 0.5)

    return prediction


def predict_from_dict(input_dict):
    input_list = [input_dict[feature] for feature in FEATURE_ORDER]
    return predict(input_list)

if __name__ == "__main__":
    example_input = {
        "Pclass": 1,
        "Sex": 0,
        "Age": 38,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 71.2833,
        "Embarked": 0
    }
    prediction = predict_from_dict(example_input)
    print(f"Predicted class: {prediction}")
