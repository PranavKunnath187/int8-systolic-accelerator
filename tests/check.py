"""Compare every valid tile output to a scalar integer dot product."""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = random.Random(42)
vectors = []
checks = []


def pack(values, width):
    mask = (1 << width) - 1
    return sum((v & mask) << (i * width) for i, v in enumerate(values))


def signed(v, bits):
    sign = 1 << (bits - 1)
    return ((v + sign) % (2 * sign)) - sign


def dense(x, weights, bias, shift, relu):
    results = []
    for j in range(0, len(weights), 4):
        block = weights[j:j+4]
        sums = bias[j:j+4] + [0] * (4-len(block))
        for k in range(0, len(x), 4):
            tile = [w[k:k+4] + [0]*4 for w in block] + [[0]*4]*4
            packed = pack([tile[c][r] for r in range(4) for c in range(4)], 8)
            vectors.append((1, packed, 0, 0, shift, relu))
            for t in range(7):
                west = x[k+t] << (8*t) if t < 4 and k+t < len(x) else 0
                north = sums[t] << (32*t) if t < 4 else 0
                vectors.append((0, 0, west & 0xffffffff, north % (1 << 128), shift, relu))
            # Recompute from the original bias, independently of tile feedback.
            for c, w in enumerate(block):
                total = bias[j+c] + sum(a*b for a, b in zip(x[:k+4], w))
                sums[c] = signed(total, 32)
                q = min(127, max(0 if relu else -128, sums[c] >> shift))
                checks.append((len(vectors)-4+c, c, sums[c], q))
                if k+4 >= len(x):
                    results.append(q)
    return results


def check_requant(value, shift, relu, expected):
    # Zero product passes the exact int32 bias through a single active lane.
    got = dense([0], [[0]], [value], shift, relu)
    if got != [expected]:
        raise AssertionError(('reference', value, shift, relu, expected, got))


# Hand-computed results anchor both the reference model and the RTL.
for shift, cases in {
    0: [(-129, -128), (-128, -128), (-127, -127), (0, 0),
        (126, 126), (127, 127), (128, 127)],
    2: [(-513, -128), (-512, -128), (-509, -128), (-5, -2),
        (-4, -1), (-1, -1), (3, 0), (5, 1), (507, 126),
        (508, 127), (511, 127), (512, 127)],
    31: [(-(2**31), -1), (-1, -1), (0, 0), (2**31-1, 0)],
}.items():
    for value, expected in cases:
        check_requant(value, shift, 0, expected)
        check_requant(value, shift, 1, max(0, expected))


def samples(n):
    return [rng.randrange(-128, 128) for _ in range(n)]


def layer(x, n, shift, relu):
    return dense(x, [samples(len(x)) for _ in range(n)], samples(n), shift, relu)


dense([-128], [[-128], [127]], [2**31-1, -2**31], 0, 0)
for size in (1, 3, 4, 5, 7, 8, 9):
    for width in (1, 4, 5, 10):
        layer(samples(size), width, rng.choice([0, 7, 12, 31]), rng.randrange(2))
hidden = layer(samples(784), 32, 11, 1)
logits = layer(hidden, 10, 9, 0)

with tempfile.TemporaryDirectory() as tmp:
    sources = [*sorted((ROOT/'rtl').glob('*.sv')), ROOT/'tests/tb.sv']
    subprocess.run(['iverilog', '-g2012', '-s', 'tb', '-o', 'sim', *sources],
                   cwd=tmp, check=True)
    with open(Path(tmp)/'vectors', 'w') as f:
        for row in vectors:
            print(*(format(v, 'x') for v in row), file=f)
    lines = subprocess.check_output(['vvp', 'sim'], cwd=tmp, text=True).splitlines()
    for cycle, lane, acc, quant in checks:
        raw, out = (int(v, 16) for v in lines[cycle].split())
        got = signed(raw >> (32*lane), 32), signed(out >> (8*lane), 8)
        if got != (acc, quant):
            raise AssertionError((cycle, lane, got, (acc, quant)))
print(f'PASS: {len(checks)} accumulator and requantization pairs')
print('Synthetic 784-32-10 reference logits:', logits)

with tempfile.TemporaryDirectory() as tmp:
    sources = [*sorted((ROOT/'rtl').glob('*.sv')), ROOT/'tests/controller_tb.sv']
    subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'controller_tb',
                    '-o', 'controller', *sources], cwd=tmp, check=True)
    subprocess.run(['vvp', 'controller'], cwd=tmp, check=True)

subprocess.run([sys.executable, ROOT/"tests/dense.py"], check=True)
subprocess.run([sys.executable, ROOT/"tests/network.py"], check=True)
