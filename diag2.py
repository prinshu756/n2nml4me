# %% [markdown]
# Diag v2: explore all of /kaggle/input including nested competitions dir

# %%
import os
print("/kaggle/input contents:")
for p in sorted(os.listdir("/kaggle/input")):
    full = os.path.join("/kaggle/input", p)
    print(f"  {p}  dir={os.path.isdir(full)}")
print()
comp = "/kaggle/input/competitions"
print(f"{comp} exists={os.path.exists(comp)}")
if os.path.exists(comp):
    for p in sorted(os.listdir(comp)):
        print(f"  competitions/{p}")
print()
print("/kaggle working contents:")
for p in sorted(os.listdir("/kaggle/working")):
    print(f"  {p}")
