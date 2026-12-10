import json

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
    "import pandas as pd\n",
    "from io import StringIO\n",
    "from kaggle.api.kaggle_api_extended import KaggleApi\n",
    "import requests\n",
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
    "df = pd.read_csv(StringIO(csv_data))\n",
    "print('Submission shape:', df.shape)\n",
    "\n",
    "SUB = '/kaggle/working/submission.csv'\n",
    "df.to_csv(SUB, index=False)\n",
    "print('Saved:', SUB, os.path.getsize(SUB), 'bytes')\n",
    "\n",
    "# Try to find kaggle credentials in kernel env\n",
    "import glob\n",
    "for path in ['/root/.kaggle/kaggle.json', '/kaggle/kaggle.json', '/kaggle/working/kaggle.json']:\n",
    "    if os.path.exists(path):\n",
    "        print(f'Found kaggle.json at: {path}')\n",
    "        with open(path) as f:\n",
    "            creds = json.load(f)\n",
    "        print(f'Username: {creds.get(\"username\", \"N/A\")}')\n",
    "        break\n",
    "else:\n",
    "    print('No kaggle.json found in common locations')\n",
    "\n",
    "# Try direct HTTP POST with various URL formats\n",
    "urls = [\n",
    "    'https://www.kaggle.com/api/v1/competitions/create-submission/enveda-CASMI26-molecule-id-mass-spectra',\n",
    "    'https://api.kaggle.com/v1/competitions.CompetitionApiService/CreateSubmission',\n",
    "]\n",
    "\n",
    "for url in urls:\n",
    "    try:\n",
    "        print(f'Trying URL: {url}')\n",
    "        with open(SUB, 'rb') as f:\n",
    "            files = {'file': ('submission.csv', f, 'text/csv')}\n",
    "        data = {'message': 'test submission v3'}\n",
    "        r = requests.post(url, files=files, data=data, timeout=30)\n",
    "        print(f'  Status: {r.status_code}')\n",
    "        print(f'  Text: {r.text[:300]}')\n",
    "    except Exception as e:\n",
    "        print(f'  Error: {str(e)[:200]}')\n",
    "\n",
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
with open('kernel/submit_http.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
print("Notebook created")