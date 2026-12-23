"""Stream complete dense layers through tile_controller and check final outputs."""
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pack(values, width):
    return sum((v % (1 << width)) << (i*width) for i, v in enumerate(values))


def commands(x, weights, bias, shift, relu):
    for j in range(0, len(weights), 4):
        for k in range(0, len(x), 4):
            tile = [weights[c][r] if c < len(weights) and r < len(x) else 0
                    for r in range(k, k+4) for c in range(j, j+4)]
            # Poison later biases to detect accidental accumulator reinitialization.
            seed = pack(bias[j:j+4], 32) if k == 0 else (1 << 128)-1
            yield (int(k == 0), int(k+4 >= len(x)), pack(x[k:k+4], 8),
                   pack(tile, 8), seed, shift, relu, (j//4 + len(x)) % 4)


def simulate(layers):
    with tempfile.TemporaryDirectory() as tmp:
        sources = [*sorted((ROOT/'rtl').glob('*.sv')), ROOT/'tests/dense_tb.sv']
        subprocess.run(['iverilog', '-Wall', '-g2012', '-s', 'dense_tb',
                        '-o', 'sim', *sources], cwd=tmp, check=True)
        with open(Path(tmp)/'commands', 'w') as f:
            for layer in layers:
                for row in commands(*layer):
                    print(*(format(v, 'x') for v in row), file=f)
        output = subprocess.check_output(['vvp', 'sim'], cwd=tmp, text=True)
    return [(int(a, 16), int(q, 16)) for line in output.splitlines()
            if line.startswith('group ') for _, a, q in [line.split()]]


def check():
    rng = random.Random(23)
    layers = []
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 33, 785):
        x = [rng.randrange(-128, 128) for _ in range(n)]
        for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            w = [[rng.randrange(-128, 128) for _ in x] for _ in range(m)]
            b = [rng.randint(-512, 512) for _ in w]
            layers.append((x, w, b, 8 if n < 32 else 12, m % 2))
    layers.append(([1]*5, [[1]*5, [-1]*5], [2**31-3, -2**31+2], 25, 0))
    actual = iter(simulate(layers))
    total = 0
    for x, weights, bias, shift, relu in layers:
        sums = [b + sum(a*w for a, w in zip(x, row)) for b, row in zip(bias, weights)]
        sums = [(s + 2**31) % 2**32 - 2**31 for s in sums]
        quant = [max(0 if relu else -128, min(127, s // (2**shift))) for s in sums]
        for j in range(0, len(sums), 4):
            want = pack(sums[j:j+4], 32), pack(quant[j:j+4], 8)
            got = next(actual, None)
            if got != want:
                raise AssertionError((len(x), len(sums), j, want, got))
        total += len(sums)
    if next(actual, None) is not None:
        raise AssertionError('extra output group')
    print(f'PASS: {len(layers)} dense layers, {total} outputs plus padding')


if __name__ == '__main__':
    check()
