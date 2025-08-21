# main.py hoặc function_app.py
import azure.functions as func
import logging

# Import your Azure Functions optimized FastAPI app
from WrapperFunction import app as fastapi_app

# Configure logging
logging.basicConfig(level=logging.INFO)

# Create Azure Functions app
app = func.AsgiFunctionApp(app=fastapi_app, http_auth_level=func.AuthLevel.ANONYMOUS)