# %% [markdown]
# Diagnostic: list /kaggle/input to see what data sources are mounted

# %%
import os, glob
print("CWD:", os.getcwd())
print("/kaggle/input contents:")
for p in sorted(os.listdir("/kaggle/input")):
    print("  ", p)
print("glob enveda:", glob.glob("/kaggle/input/*enveda*"))
print("isdir enveda-casmi:", os.path.isdir("/kaggle/input/enveda-casmi26-molecule-id-mass-spectra"))
print("DONE")
