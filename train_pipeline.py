import os
import sys

from src.exception import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


def train_model():
    """
    Complete training pipeline:
    1. Data Ingestion - Load and split data
    2. Data Transformation - Preprocess data
    3. Model Training - Train and evaluate model
    """
    try:
        logging.info("="*70)
        logging.info("Starting Complete Training Pipeline")
        logging.info("="*70)

        # Step 1: Data Ingestion
        logging.info("\n[Step 1/3] Starting Data Ingestion...")
        print(f"\n{'='*70}")
        print("[Step 1/3] Data Ingestion")
        print(f"{'='*70}")
        
        data_ingestion = DataIngestion()
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
        
        print(f"✓ Data ingestion completed")
        print(f"  Train data: {train_data_path}")
        print(f"  Test data: {test_data_path}")
        logging.info(f"Data ingestion completed. Train: {train_data_path}, Test: {test_data_path}")

        # Step 2: Data Transformation
        logging.info("\n[Step 2/3] Starting Data Transformation...")
        print(f"\n{'='*70}")
        print("[Step 2/3] Data Transformation")
        print(f"{'='*70}")
        
        data_transformation = DataTransformation()
        train_arr, test_arr, preprocessor_path = data_transformation.initiate_data_transformation(
            train_data_path, 
            test_data_path
        )
        
        print(f"✓ Data transformation completed")
        print(f"  Preprocessor saved at: {preprocessor_path}")
        logging.info(f"Data transformation completed. Preprocessor: {preprocessor_path}")

        # Step 3: Model Training
        logging.info("\n[Step 3/3] Starting Model Training...")
        print(f"\n{'='*70}")
        print("[Step 3/3] Model Training")
        print(f"{'='*70}")
        
        model_trainer = ModelTrainer()
        r2_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
        
        print(f"✓ Model training completed")
        print(f"  R² Score: {r2_score:.4f}")
        logging.info(f"Model training completed. R² Score: {r2_score}")

        # Final Summary
        print(f"\n{'='*70}")
        print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY! 🎉")
        print(f"{'='*70}")
        print(f"Best Model R² Score: {r2_score:.4f}")
        print(f"Model saved at: artifact/model.pkl")
        print(f"Preprocessor saved at: artifact/preprocessor.pkl")
        print(f"\nYou can now run the Flask app: python app.py")
        print(f"{'='*70}\n")
        
        logging.info("="*70)
        logging.info("Training Pipeline Completed Successfully!")
        logging.info(f"Final R² Score: {r2_score}")
        logging.info("="*70)

        return r2_score

    except Exception as e:
        logging.error(f"Error in training pipeline: {str(e)}")
        print(f"\n{'='*70}")
        print("❌ ERROR IN TRAINING PIPELINE")
        print(f"{'='*70}")
        print(f"Error: {str(e)}")
        print(f"{'='*70}\n")
        raise CustomException(e, sys)


if __name__ == "__main__":
    # Check if the dataset exists
    dataset_path = "notebook/MSFT_weekly_adjusted_stock_prize_no_date.csv"
    
    if not os.path.exists(dataset_path):
        print(f"\n{'='*70}")
        print("ERROR: Dataset not found!")
        print(f"{'='*70}")
        print(f"Expected location: {os.path.abspath(dataset_path)}")
        print("\nPlease ensure you have:")
        print("  1. A 'notebook' folder in your project root")
        print("  2. 'MSFT_weekly_adjusted_stock_prize_no_date.csv' inside the notebook folder")
        print(f"{'='*70}\n")
        sys.exit(1)

    print(f"\n{'='*70}")
    print("STOCK PRICE PREDICTION - TRAINING PIPELINE")
    print(f"{'='*70}")
    print(f"Dataset: {os.path.abspath(dataset_path)}")
    print(f"{'='*70}\n")

    train_model()