# Load the trained model
#import all the necessary libraries
from flask import Flask, render_template, request
import joblib
import numpy as np

#create a flask app
app = Flask(__name__)

#load the model
model = joblib.load('titanic_model.pkl')

#define the home route
@app.route('/')
def home():
    return render_template('index.html')

#define the predict route
@app.route('/predict', methods=['POST'])
def predict():
    

    try :
        #get the form data
        Pclass = int(request.form['Pclass'])    
        Sex = int(request.form['sex'])
        Age = float(request.form['age'])
        SibSp = int(request.form['sibsp'])
        Parch = int(request.form['parch'])
        Fare = float(request.form['fare'])

        #create an array with the form data
        features = np.array([[Pclass, Sex, Age, SibSp, Parch, Fare]])

        #make a prediction
        prediction = model.predict(features)
        probability = model.predict_proba(features)[0][1] * 100

        #return the result
        if prediction[0] == 1:
            result='The passenger survived'
            confidence= probability[1] * 100
        else:
            result='The passenger did not survive.'
        return render_template('result.html', result=result, confidence=confidence)
    except Exception as e:
        return render_template('error.html', error=str(e))
if __name__ == '__main__':
    app.run(debug=True)
