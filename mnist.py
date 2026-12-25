"""Export a 784-32-10 float MLP and run its two layers through Icarus."""
import argparse
import json
import math
from pathlib import Path

from tests.dense import simulate


def export(model):
    """Float weights are output-major. All scales are powers of two."""
    result = []
    # Pixel and hidden scales are 128 and 16. Logits use 4 counts per unit.
    for name, inputs, outputs, scale, drop in (
            ('hidden', 784, 32, 128, 3), ('output', 32, 10, 16, 2)):
        rows, bias = model[name]['weights'], model[name]['bias']
        if len(rows) != outputs or len(bias) != outputs or any(len(r) != inputs for r in rows):
            raise ValueError(f'{name}: expected {outputs} rows of {inputs} and {outputs} biases')
        peak = max(abs(w) for r in rows for w in r)
        bits = max(0, min(24, math.floor(math.log2(127 / peak)))) if peak else 0
        gain = 1 << bits
        weights = [[round(w * gain) for w in row] for row in rows]
        offsets = [round(b * gain * scale) for b in bias]
        if any(abs(w) > 127 for row in weights for w in row):
            raise ValueError('weight exceeds symmetric int8 range')
        if any(not -2**31 <= b < 2**31 for b in offsets):
            raise ValueError('bias exceeds int32 range')
        result.append(dict(weights=weights, bias=offsets, shift=bits+drop))
    return result


def unpack(word, width):
    sign = 1 << (width-1)
    return [((word >> (i*width)) + sign) % (2*sign) - sign for i in range(4)]


def infer(model, pixels):
    if len(pixels) != 784 or any(type(p) is not int or not 0 <= p <= 255 for p in pixels):
        raise ValueError('expected 784 unsigned bytes')
    x = [p >> 1 for p in pixels]
    for index, (n, m) in enumerate(((784, 32), (32, 10))):
        layer = model[index]
        w, b, shift = layer['weights'], layer['bias'], layer['shift']
        if (len(w) != m or len(b) != m or any(len(row) != n for row in w)
                or type(shift) is not int or not 0 <= shift <= 31
                or any(type(v) is not int or not -128 <= v <= 127 for row in w for v in row)
                or any(type(v) is not int or not -2**31 <= v < 2**31 for v in b)):
            raise ValueError('invalid quantized layer')
        hidden = index == 0
        groups = simulate([(x, w, b, shift, int(hidden))])
        sums = [v for acc, _ in groups for v in unpack(acc, 32)]
        outputs = [v for _, q in groups for v in unpack(q, 8)]
        raw = [bias + sum(a*v for a, v in zip(x, row)) for bias, row in zip(b, w)]
        expected = [(v + 2**31) % 2**32 - 2**31 for v in raw] + [0]*(-m % 4)
        quant = [max(0 if hidden else -128, min(127, v >> shift)) for v in expected]
        if sums != expected or outputs != quant:
            raise AssertionError(f'RTL mismatch at layer {index}')
        x = outputs[:m]  # Feed the actual RTL bytes into the second simulation.
    return x


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'predict'])
    parser.add_argument('model', type=Path)
    parser.add_argument('file', type=Path, help='export destination or input image JSON')
    args = parser.parse_args()
    data = json.loads(args.model.read_text())
    if args.action == 'export':
        args.file.write_text(json.dumps(export(data)) + '\n')
    else:
        scores = infer(data, json.loads(args.file.read_text()))
        print(json.dumps(dict(logits=scores, digit=scores.index(max(scores)))))
