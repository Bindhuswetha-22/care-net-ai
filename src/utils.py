import joblib

def load_models():
    model = joblib.load("models/symptom_model.pkl")
    encoder = joblib.load("models/symptom_encoder.pkl")
    return model, encoder

def predict_disease(symptoms: list):
    model, encoder = load_models()
    input_vec = encoder.transform([symptoms])
    pred = model.predict(input_vec)
    return pred[0]
