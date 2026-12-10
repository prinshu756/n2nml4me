import os, subprocess
SUB = "/kaggle/working/submission.csv"
print("Checking submission file exists:", os.path.exists(SUB))
if os.path.exists(SUB):
    print("File size:", os.path.getsize(SUB))
print("Submitting via Kaggle CLI...")
res = subprocess.run(["kaggle", "competitions", "submit",
                      "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                      "-f", SUB,
                      "-m", "CPU nearest-neighbor submission"],
                     capture_output=True, text=True, timeout=120)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)
print("Return code:", res.returncode)
