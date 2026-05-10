import pandas as pd
from src.utils.config import Config

class DataLoader:
    def __init__(self):
        self.train_path = Config.TRAIN_DATA_PATH
        self.test_path = Config.TEST_DATA_PATH

    def load_train_data(self):
        """Loads the training dataset from Excel."""
        df = pd.read_excel(self.train_path)
        return df

    def load_test_data(self):
        """Loads the testing dataset from Excel."""
        df = pd.read_excel(self.test_path)
        return df
