from flask import Flask, request, render_template
import numpy as np 
import pandas as pd 

# To use the particular pickle file 
from sklearn.preprocessing import StandardScaler

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

# Let's create a Flask Application 
application = Flask(__name__)

# Create a variable and assign it to an application 
app = application 

## Route for Home Page 
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        try:
            data = CustomData(
                Openning_Values=float(request.form.get('Openning_Values')),
                Highest_Values=float(request.form.get('Highest_Values')),
                Lowest_Values=float(request.form.get('Lowest_Values')),
                Closing_Values=float(request.form.get('Closing_Values')),
                Volume_of_Stocks=float(request.form.get('Volume_of_Stocks')),
                Divident_Amount=float(request.form.get('Divident_Amount'))
            )

            pred_df = data.get_data_as_data_frame()
            print(pred_df)
            print("\nStarting prediction...")

            predict_pipeline = PredictPipeline()
            results = predict_pipeline.predict(pred_df)
            
            print(f"Prediction successful! Result: {results[0]}")
            return render_template('home.html', results=results[0])
            
        except FileNotFoundError as e:
            error_message = str(e)
            print(f"\n{error_message}")
            return render_template('home.html', 
                                   error=error_message,
                                   results="Error: Please train the model first by running 'python train_pipeline.py'")
        except Exception as e:
            error_message = f"An error occurred: {str(e)}"
            print(f"\n{error_message}")
            return render_template('home.html', 
                                   error=error_message,
                                   results="Prediction failed. Please check the logs.")

if __name__ == "__main__":
    app.run(debug=True, port=5001)