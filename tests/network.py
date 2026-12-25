"""Round-trip quantization and two-stage RTL inference with known logits."""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

script = Path(__file__).resolve().parents[1] / 'mnist.py'
rng = random.Random(25)
model = {}
for name, n, m in [('hidden', 784, 32), ('output', 32, 10)]:
    model[name] = dict(weights=[[0.0]*n for _ in range(m)], bias=[0.0]*m)
# Use both ends of the input and hidden vectors, including a clipped negative.
model['hidden']['weights'][0][0] = 1
model['hidden']['weights'][31][-1] = 0.5
model['hidden']['bias'][1] = -1
model['output']['weights'][9][31] = 2
model['output']['weights'][0][0] = -1
model['output']['weights'][1][1] = 1
model['output']['bias'][9] = 0.5

with tempfile.TemporaryDirectory() as tmp:
    src, dst, image = (Path(tmp)/name for name in ('float.json', 'int.json', 'image.json'))

    def run(pixels):
        src.write_text(json.dumps(model))
        image.write_text(json.dumps(pixels))
        subprocess.run([sys.executable, script, 'export', src, dst], check=True)
        return json.loads(subprocess.check_output([sys.executable, script, 'predict', dst, image]))

    result = run([128]+[0]*782+[192])
    if result != {'digit': 9, 'logits': [-2]+[0]*8+[5]}:
        raise AssertionError(result)
    for layer in model.values():
        for row in layer['weights']:
            row[:] = [rng.uniform(-0.125, 0.125) for _ in row]
    run([rng.randrange(256) for _ in range(784)])
    print('PASS: 784-32-10 export, RTL hidden feedback and ten logits (synthetic)')
