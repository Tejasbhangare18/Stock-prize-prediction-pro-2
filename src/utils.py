import os
import sys
import dill

from src.exception import CustomException
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV


def save_object(file_path, obj):
    """
    Save a Python object to a file using dill.
    
    Args:
        file_path (str): Path where the object should be saved
        obj: Python object to save
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        
        print(f"✓ Object saved successfully to: {file_path}")

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    """
    Evaluate multiple models with hyperparameter tuning using GridSearchCV.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        models (dict): Dictionary of model names and model objects
        param (dict): Dictionary of hyperparameters for each model
    
    Returns:
        dict: Dictionary with model names as keys and R² scores as values
    """
    try:
        report = {}

        for i in range(len(list(models))):
            model_name = list(models.keys())[i]
            model = list(models.values())[i]
            para = param[model_name]

            print(f"\n{'='*70}")
            print(f"Training Model: {model_name}")
            print(f"{'='*70}")

            # Hyperparameter tuning with GridSearchCV
            if para:  # Only do GridSearch if parameters are provided
                print(f"Performing GridSearchCV with parameters: {para}")
                gs = GridSearchCV(model, para, cv=3, verbose=1, n_jobs=-1)
                gs.fit(X_train, y_train)
                
                print(f"Best parameters: {gs.best_params_}")
                model.set_params(**gs.best_params_)
            
            # Train model with best parameters
            model.fit(X_train, y_train)

            # Make predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            # Calculate R² scores
            train_score = r2_score(y_train, y_train_pred)
            test_score = r2_score(y_test, y_test_pred)

            print(f"Train R² Score: {train_score:.4f}")
            print(f"Test R² Score: {test_score:.4f}")
            
            report[model_name] = test_score

        print(f"\n{'='*70}")
        print("Model Evaluation Summary")
        print(f"{'='*70}")
        for model_name, score in report.items():
            print(f"{model_name}: {score:.4f}")
        print(f"{'='*70}\n")

        return report

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """
    Load a Python object from a file using dill.
    
    Args:
        file_path (str): Path to the file containing the object
    
    Returns:
        The loaded Python object
    """
    try:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "rb") as file_obj:
            obj = dill.load(file_obj)
        
        return obj

    except Exception as e:
        raise CustomException(e, sys)