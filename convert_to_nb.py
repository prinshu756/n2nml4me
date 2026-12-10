import json

with open('solution_kaggle_kernel.py', 'r') as f:
    content = f.read()

# Split into lines
lines = content.split('\n')

# Create notebook cells - group related statements into logical cells
cells = []
current_lines = []

def finalize_cell():
    global current_lines
    if current_lines:
        cell_content = '\n'.join(current_lines)
        cell = {
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': cell_content.split('\n') + ['']
        }
        cells.append(cell)
        current_lines = []

for line in lines:
    # Start new cells at logical boundaries
    stripped = line.strip()
    if stripped.startswith('# Install deps') or stripped.startswith('# Download') or stripped.startswith('# Spectrum') or stripped.startswith('smiles_to_feat') or stripped.startswith('uniq_smiles') or stripped.startswith('test_mol_ids') or stripped.startswith('pred =') or stripped.startswith('final =') or stripped.startswith('SUB =') or stripped.startswith('api =') or stripped.startswith('res =') or stripped.startswith('print(') or stripped.startswith('TRAIN =') or stripped.startswith('train =') or stripped.startswith('test =') or stripped.startswith('sample =') or stripped.startswith('MZ_MIN'):
        finalize_cell()
    current_lines.append(line)
finalize_cell()

nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}
    },
    'nbformat': 4,
    'nbformat_minor': 4
}

with open('kernel/solution_kaggle_kernel.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print(f'Created notebook with {len(cells)} cells')
