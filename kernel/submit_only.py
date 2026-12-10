import os
from kaggle.api.kaggle_api_extended import KaggleApi

print("Python version:", __import__('sys').version)
print("CWD:", os.getcwd())
print("Files in /kaggle/working:", os.listdir("/kaggle/working"))

SUB = "/kaggle/working/submission.csv"
print("Submission exists:", os.path.exists(SUB))
if os.path.exists(SUB):
    print("Submission size:", os.path.getsize(SUB))

# Submit to Kaggle leaderboard using Kaggle API Python
try:
    api = KaggleApi()
    api.authenticate()
    print("API authenticated")
    res = api.competition_submit(file_name=SUB,
                                  competition="enveda-CASMI26-molecule-id-mass-spectra",
                                  message="CPU nearest-neighbor submission v1")
    print("SUBMISSION RESULT:", res)
except Exception as e:
    print("Submit failed:", str(e)[:2000])

print("DONE.")
