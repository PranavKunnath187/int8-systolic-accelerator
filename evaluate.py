"""Train a small ReLU MLP, evaluate its INT8 export and replay a prefix in RTL."""
import argparse
import json
from pathlib import Path

import numpy as np

from mnist import export, infer


def train(images, labels):
    rng = np.random.default_rng(187)
    x = (images.reshape(-1, 784) >> 1).astype(np.float32) / 128
    w = rng.normal(0, (2/784)**0.5, (784, 32)).astype(np.float32)
    v = rng.normal(0, (2/32)**0.5, (32, 10)).astype(np.float32)
    b = np.zeros(32, np.float32)
    c = np.zeros(10, np.float32)
    for epoch in range(12):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            idx = order[start:start+128]
            batch = x[idx]
            h = np.maximum(batch @ w + b, 0)
            scores = h @ v + c
            grad = np.exp(scores - scores.max(axis=1, keepdims=True))
            grad /= grad.sum(axis=1, keepdims=True)
            grad[np.arange(len(idx)), labels[idx]] -= 1
            grad *= (0.15 if epoch < 8 else 0.04) / len(idx)
            dh = (grad @ v.T) * (h > 0)
            v -= h.T @ grad
            c -= grad.sum(axis=0)
            w -= batch.T @ dh
            b -= dh.sum(axis=0)
    return {'hidden': {'weights': w.T.tolist(), 'bias': b.tolist()},
            'output': {'weights': v.T.tolist(), 'bias': c.tolist()}}


def evaluate(model, images, labels, count):
    pixels = images.reshape(-1, 784)
    if not 1 <= count <= len(pixels):
        raise ValueError('invalid RTL sample count')
    quant = export(model)
    fixed = (pixels >> 1).astype(np.int32)
    floating = fixed.astype(np.float32) / 128
    for name, layer in zip(('hidden', 'output'), quant):
        floating = floating @ np.array(model[name]['weights'], np.float32).T
        floating += np.array(model[name]['bias'], np.float32)
        if name == 'hidden':
            floating = np.maximum(floating, 0)
        fixed = fixed @ np.array(layer['weights'], np.int32).T
        fixed += np.array(layer['bias'], np.int32)
        fixed = np.clip(fixed >> layer['shift'], 0 if name == 'hidden' else -128, 127)
    for name, scores in [('float', floating), ('int8', fixed)]:
        print(name, int((scores.argmax(1) == labels).sum()), '/', len(labels), flush=True)
    for i in range(count):
        if infer(quant, pixels[i].tolist()) != fixed[i].tolist():
            raise AssertionError(f'logits differ on image {i}')
    print('RTL matches', count, 'images, correct',
          int((fixed[:count].argmax(1) == labels[:count]).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--rtl', type=int, default=100)
    parser.add_argument('--save', type=Path, help='write trained float JSON')
    args = parser.parse_args()
    with np.load(args.dataset, allow_pickle=False) as data:
        model = train(data['x_train'], data['y_train'])
        if args.save:
            args.save.write_text(json.dumps(model))
        evaluate(model, data['x_test'], data['y_test'], args.rtl)
