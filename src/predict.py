import pandas as pd
import joblib
import argparse
import os

def predict_admission(gre, toefl, university_rating, sop, lor, cgpa, research):
    model_path = 'models/admission_model.pkl'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please run src/train.py first.")
    
    model = joblib.load(model_path)
    
    # Feature columns expected by the model
    columns = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']
    input_data = pd.DataFrame([[gre, toefl, university_rating, sop, lor, cgpa, research]], columns=columns)
    
    prediction = model.predict(input_data)[0]
    return prediction

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Graduate Admission Chance")
    parser.add_argument("--gre", type=float, required=True, help="GRE Score")
    parser.add_argument("--toefl", type=float, required=True, help="TOEFL Score")
    parser.add_argument("--rating", type=float, required=True, help="University Rating")
    parser.add_argument("--sop", type=float, required=True, help="Statement of Purpose (SOP)")
    parser.add_argument("--lor", type=float, required=True, help="Letter of Recommendation (LOR)")
    parser.add_argument("--cgpa", type=float, required=True, help="Undergraduate CGPA")
    parser.add_argument("--research", type=int, required=True, help="Research Experience (0 or 1)")
    
    args = parser.parse_args()
    
    try:
        chance = predict_admission(
            args.gre, args.toefl, args.rating, args.sop, args.lor, args.cgpa, args.research
        )
        print(f"Predicted Chance of Admission: {chance:.2f} ({chance*100:.0f}%)")
    except Exception as e:
        print(f"Error: {e}")
