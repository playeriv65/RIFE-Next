import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.envfile import read_env_file


def pytest_configure(config):
    """Load ROOT/.env like `source .env` does, without overriding the environment."""
    path = os.path.join(ROOT, '.env')
    if os.path.exists(path):
        for key, value in read_env_file(path).items():
            os.environ.setdefault(key, value)
