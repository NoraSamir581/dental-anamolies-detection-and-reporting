import time
print("Starting NLP test...")
start_time = time.time()

from nlp.nlp_adapter import get_nlp_service

print("Loading service (this might take a minute)...")
service = get_nlp_service()

print("Service loaded successfully!")
print("Status:", service.status())

print(f"Test finished in {time.time() - start_time:.2f} seconds.")