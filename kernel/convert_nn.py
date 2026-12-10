import json

with open('kernel/submit_nn_full.py', 'r') as f:
    lines = f.readlines()

code_lines = []
for line in lines:
    code_lines.append(line.rstrip('\n') + '\n')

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
with open('kernel/submit_nn_full.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook created")
