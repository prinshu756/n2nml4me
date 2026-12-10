import json
import subprocess

csv_data = """molecule_id,smiles
m_005e53,CN(Cc1ncccc1C(=O)O)CC1(c2ccc(Br)cc2)CC1
m_006153,COc1ccc(N2CC(C(=O)Nc3nncn3C3CC3)CC2=O)cc1
m_00b5aa,COc1ccnc(CN2CCOCC3(CCCC3)C2)c1OC
m_01e922,Cc1ccn(C(=O)c2ccc(NC(=O)C3CCCCC3)cc2)n1
m_0259d4,O=C(NCCCn1ccnc1)NCCc1coc(-c2ccccc2)n1
m_02d188,Cc1ccc(CC(=O)N2CCN(C(=O)CC(C)(C)C#N)CC2)cc1
m_0318b5,O=C(Nc1ccc(F)cc1)C(c1ccccc1)N1CCC(n2cccn2)CC1
m_043e86,OC(CNc1ncc(Cl)cc1F)CN1CCOCC1
m_050bf1,CCc1noc(COCC(=O)N2CC(C)(C)OC3COCC32)n1
m_05b52e,CC1=C(CC(=O)O)c2cc(F)ccc2C1=Cc1ccc(S(C)(=O)=O)cc1"""

csv_lines = csv_data.strip().split('\n')

code_lines = [
    "import os\n",
    "import subprocess\n",
    "import json\n",
    "\n",
    "print('CWD:', os.getcwd())\n",
    "print('Files:', os.listdir('/kaggle/working'))\n",
    "\n",
    "csv_data = '''\\n",
]
for line in csv_lines:
    code_lines.append(line + "\\n")
code_lines.append("'''\n")
code_lines.extend([
    "\n",
    "from io import StringIO\n",
    "import pandas as pd\n",
    "df = pd.read_csv(StringIO(csv_data))\n",
    "print('Shape:', df.shape)\n",
    "\n",
    "SUB = '/kaggle/working/submission.csv'\n",
    "df.to_csv(SUB, index=False)\n",
    "print('Saved:', SUB)\n",
    "\n",
    "print('Trying direct REST API call...')\n",
    "import requests\n",
    "headers = {'Authorization': 'Bearer ' + open('/root/.kaggle/kaggle.json').read() and '' or ''}\n",
    "print('Checking kaggle.json...')\n",
    "try:\n",
    "    import json as j\n",
    "    with open('/root/.kaggle/kaggle.json') as f:\n",
    "        creds = j.load(f)\n",
    "    print('Username:', creds.get('username', 'NOT FOUND'))\n",
    "except Exception as e:\n",
    "    print('Cannot read kaggle.json:', str(e)[:200])\n",
    "\n",
    "print('Trying kaggle CLI again with verbose...')\n",
    "res = subprocess.run(['kaggle', 'competitions', 'submit',\n",
    "    '-c', 'enveda-CASMI26-molecule-id-mass-spectra',\n",
    "    '-f', SUB,\n",
    "    '-m', 'test submission'],\n",
    "    capture_output=True, text=True, timeout=120)\n",
    "print('STDOUT:', res.stdout[-500:] if res.stdout else 'empty')\n",
    "print('STDERR:', res.stderr[-500:] if res.stderr else 'empty')\n",
    "print('Return code:', res.returncode)\n",
    "print('DONE.')\n",
])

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
with open('kernel/submit_direct.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook created")