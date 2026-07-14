import os
import sys

# cPanel/Passenger often starts in a virtualenv or weird root.
# We need to find where 'api.py' actually is.
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 1. Try direct import first
try:
    from api import app
except ImportError:
    # 2. Search for api.py in subdirectories (max depth 2)
    found = False
    for root, dirs, files in os.walk(current_dir):
        if "api.py" in files:
            sys.path.insert(0, root)
            try:
                from api import app
                found = True
                break
            except ImportError:
                continue
    
    if not found:
        # If still not found, show debug page
        def application(environ, start_response):
            start_response('200 OK', [('Content-Type', 'text/plain')])
            return [b"Error: Could not locate api.py. Please ensure it is uploaded."]

# If import succeeded, wrap it
if 'app' in locals():
    from a2wsgi import ASGIMiddleware
    application = ASGIMiddleware(app)
