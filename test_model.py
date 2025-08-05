import joblib 
import numpy as np 


def test_model_prediction():
    model = joblib.load('model.pkl')
    sample_input = np.array([0.1,0.1])
    prediction = model.predict(sample_input)
    assert prediction in [[0],[1]]

