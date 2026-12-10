import json
import os

code_lines = [
    "import os\n",
    "\n",
    "print('Contents of /kaggle/input/:')\n",
    "for root, dirs, files in os.walk('/kaggle/input/'):\n",
    "    for f in files:\n",
    "        print(os.path.join(root, f))\n",
    "\n",
    "print('\\nContents of /kaggle/working/:')\n",
    "for root, dirs, files in os.walk('/kaggle/working/'):\n",
    "    for f in files:\n",
    "        print(os.path.join(root, f))\n",
    "\n",
    "print('DONE.')\n",
]

cells = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code_lines}]
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}
with open('kernel/check_data.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook created")