import json, re, codecs
p = r'D:\MachineLearning\Kaggle_competitions\enveda\enveda-casmi26-molecule-id-cpu-fallback-v4.log'
raw = open(p, encoding='utf-8', errors='ignore').read()
print("=== STDOUT entries ===")
for m in re.finditer(r'"stream_name":"stdout","time":[\d.]+,"data":"(.*?)"\s*}', raw):
    try:
        d = codecs.decode(m.group(1), 'unicode_escape')
        print(d[:400])
    except Exception as e:
        print("ERR", e)
print("=== STDERR tail (non-warnings) ===")
for m in re.finditer(r'"stream_name":"stderr","time":[\d.]+,"data":"(.*?)"\s*}', raw):
    d = codecs.decode(m.group(1), 'unicode_escape')
    if 'SyntaxWarning' not in d and 're.sub' not in d and 'Converting' not in d and 'Writing' not in d and 'Debugger warning' not in d:
        print(d[:500])
