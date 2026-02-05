import sys
import os
import pandas as pd
import numpy as np

from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            # Get the project root directory (where app.py is located)
            # Go up two levels from src/pipeline to reach project root
            current_dir = os.path.dirname(os.path.abspath(__file__))
            base_dir = os.path.dirname(os.path.dirname(current_dir))
            
            # Construct paths - artifact is at project root, not inside src
            model_path = os.path.join(base_dir, "artifact", "model.pkl")
            preprocessor_path = os.path.join(base_dir, "artifact", "preprocessor.pkl")

            print("="*70)
            print("Prediction Pipeline - File Paths")
            print("="*70)
            print(f"Current Directory: {current_dir}")
            print(f"Base Directory: {base_dir}")
            print(f"Model Path: {model_path}")
            print(f"Preprocessor Path: {preprocessor_path}")
            print(f"Model Exists: {os.path.exists(model_path)}")
            print(f"Preprocessor Exists: {os.path.exists(preprocessor_path)}")
            print("="*70)

            # Check if artifact directory exists
            artifact_dir = os.path.join(base_dir, "artifact")
            if not os.path.exists(artifact_dir):
                raise FileNotFoundError(
                    f"\n\n{'='*70}\n"
                    f"ERROR: Artifact directory not found!\n"
                    f"{'='*70}\n"
                    f"Location expected: {artifact_dir}\n\n"
                    f"SOLUTION: Please run the training pipeline first:\n"
                    f"  python train_pipeline.py\n\n"
                    f"This will:\n"
                    f"  1. Create the 'artifact' directory\n"
                    f"  2. Train the model and save it as 'model.pkl'\n"
                    f"  3. Create and save the preprocessor as 'preprocessor.pkl'\n"
                    f"{'='*70}\n"
                )

            # Check if model file exists
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"\n\n{'='*70}\n"
                    f"ERROR: Model file not found!\n"
                    f"{'='*70}\n"
                    f"Expected location: {model_path}\n\n"
                    f"SOLUTION: Please run the training pipeline first:\n"
                    f"  python train_pipeline.py\n"
                    f"{'='*70}\n"
                )

            # Check if preprocessor file exists
            if not os.path.exists(preprocessor_path):
                raise FileNotFoundError(
                    f"\n\n{'='*70}\n"
                    f"ERROR: Preprocessor file not found!\n"
                    f"{'='*70}\n"
                    f"Expected location: {preprocessor_path}\n\n"
                    f"SOLUTION: Please run the training pipeline first:\n"
                    f"  python train_pipeline.py\n"
                    f"{'='*70}\n"
                )

            # Load model and preprocessor
            print("\nLoading model and preprocessor...")
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            print("✓ Model and preprocessor loaded successfully!\n")

            # Transform and predict
            print("Transforming input features...")
            data_scaled = preprocessor.transform(features)
            print("Making prediction...")
            preds = model.predict(data_scaled)
            print(f"✓ Prediction completed: {preds}\n")

            return preds

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    def __init__(
        self,
        Openning_Values: float,
        Highest_Values: float,
        Lowest_Values: float,
        Closing_Values: float,
        Volume_of_Stocks: float,
        Divident_Amount: float,
    ):
        self.Openning_Values = Openning_Values
        self.Highest_Values = Highest_Values
        self.Lowest_Values = Lowest_Values
        self.Closing_Values = Closing_Values
        self.Volume_of_Stocks = Volume_of_Stocks
        self.Divident_Amount = Divident_Amount

    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "Openning Values": [self.Openning_Values],
                "Highest Values": [self.Highest_Values],
                "Lowest Values": [self.Lowest_Values],
                "Closing Values": [self.Closing_Values],
                "Volume of Stocks": [self.Volume_of_Stocks],
                "Divident Amount": [self.Divident_Amount],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)