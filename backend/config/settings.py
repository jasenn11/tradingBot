import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    def __init__(self):
        self.mongodb_url = os.getenv('MONGODB_URL', 'mongodb://localhost:27017')
        self.mongodb_name = os.getenv('MONGODB_NAME', 'tradingbot')
        self.pocket_option_api_key = os.getenv('POCKET_OPTION_API_KEY', '')
        self.expert_option_api_key = os.getenv('EXPERT_OPTION_API_KEY', '')
        self.secret_key = os.getenv('SECRET_KEY', 'supersecret')
        self.debug = os.getenv('DEBUG', 'False') == 'True'
