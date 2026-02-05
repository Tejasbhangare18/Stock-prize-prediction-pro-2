import os
import sys 
from dataclasses import dataclass 

import numpy as np 
import pandas as pd 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging 
from src.utils import save_object

@dataclass
class DataTransformationConfig: 
    preprocessor_obj_file_path = os.path.join("artifact", "preprocessor.pkl") 

class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig() 

    def get_data_transformer_obj(self):
        
        ## This function will Responsible for Data Transformation based on different data.      
        logging.info("Entered the Data Transformation")
        try:
            numerical_columns = [
                'Openning Values',
                'Highest Values',
                'Lowest Values',
                'Closing Values',
                # 'Adjusted Closing Values',
                'Volume of Stocks',
                'Divident Amount']
            

            # categorical_columns = [
            #     'gender',
            #     'race/ethnicity',
            #     'parental level of education',
            #     'lunch',
            #     'test preparation course'
            # ]

            ## We Create a Pipeline to Handle the Missing Values, Standardization and Encoding.  
            num_pipeline = Pipeline(
                steps = [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            # This Pipeline will work on the Training Dataset for Numeric Data 
            )

            # cat_pipeline = Pipeline(
            #     steps = [
            #         ("imputer", SimpleImputer(strategy="most_frequent")),
            #         ("one_hot_encoder", OneHotEncoder()),
            #         ("scaler", StandardScaler(with_mean=False))
            #     ]
            # )

            # logging.info(f"Categorical Columns {categorical_columns}")
            logging.info(f"Numerical Columns {numerical_columns}")

            ## Combineing these two Pipelines by Column Transformer
            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline", num_pipeline, numerical_columns),
                    # ("cat_pipeline", cat_pipeline, categorical_columns)
                ]
            )

            return preprocessor
        
        except Exception as e:
            raise CustomException(e, sys)
        
    ## I am starting my Data Transformation inside this function.
    def initiate_data_transformation(self, train_path, test_path):

        try:
            ## Reading our train and test dataset 
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read Train and Test data Completed.")

            logging.info("Obtaining preprocessing object")

            preprocessing_obj = self.get_data_transformer_obj()

            target_column_name = 'Adjusted Closing Values'
            numerical_columns = [
                'Openning Values',
                'Highest Values',
                'Lowest Values',
                'Closing Values',
                # 'Adjusted Closing Values',
                'Volume of Stocks',
                'Divident Amount']

            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1)
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns =[target_column_name], axis=1)
            target_feature_test_df = test_df[target_column_name]

            logging.info("Applying preprocessor object on Training and Testing Dataframe")

            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]

            logging.info("Saving preprocessing objects")

            ## For Saving the Pickle file
            save_object (
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessing_obj
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)
            