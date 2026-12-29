# INT8 systolic accelerator

SystemVerilog prototype for tiled dense neural network inference. The 4×4
weight-stationary array computes four signed dot products per tile.
The RTL controller schedules each tile and carries int32 partial sums
between tiles. Python sequences two RTL simulations. The trained INT8 model scored 96.33% on the MNIST test set in software.

## Run the regression

With Python 3.9+ and Icarus Verilog (iverilog and vvp) on PATH, run

    python3 tests/check.py

The seeded regression compares 6,640 pairs of int32 sums and int8 outputs,
including 46 directed rounding, saturation and ReLU cases, both directions of signed overflow, uneven input and output tiles,
and a synthetic 784 → 32 → 10 network with hidden ReLU. It checks each tile
independently. The synthetic network measures arithmetic correctness only.

The controller test also checks signed wraparound, cancellation across tiles,
output stalls, independent requests and reset during a transaction.

Run `python3 tests/dense.py` for the controller-level dense regression alone.
Python packs tiles and supplies bias once per output group. RTL carries the
partial sums. An untiled Python reference checks 662 outputs across 121 layers,
including all input and output remainders modulo four, signed overflow across
tiles, zero padding and output stalls. These tests use synthetic inputs.

## Tile controller

Assert synchronous reset for one rising edge. Send one tile when both
`in_valid` and `in_ready` are high. Set `first` to load four int32 biases
at the start of each output group. Subsequent tiles reuse the previous sums.
Pack activation r into byte r. Each tile takes a load edge and eight processing
edges. Set `last` on the final tile, using both flags for a single tile.
The final command selects shift and ReLU. Read the four int32 sums and four
int8 results when `out_valid` is asserted. They remain stable until the
rising edge with `out_ready` high.

## Array interface and timing

Lane 0 is least significant. Assert load for one rising edge to clear the
pipeline and capture weights, with byte 4r+c assigned to row r, column c.
Activations travel east and partial sums south one cell per clock.

Counting from edge 0 after load, inject activation r on west lane r at
edge r, and bias or prior partial sum c on north lane c at edge c.
Drive unused inputs to zero. Read south lane c just after edge 3+c.
Pad incomplete tiles with zero weights and ignore extra output lanes.

Each product is signed int8 × int8. Additions wrap modulo 2^32.
Keep full sums across input tiles. After the last tile, requant shifts
right arithmetically (rounding toward negative infinity), then clamps to
[-128,127] or [0,127] with ReLU. The testbench wires one scaler per lane.

No FPGA target, synthesis results or measured hardware throughput yet.

## Two-layer MNIST interface

    python3 mnist.py export float.json quantized.json
    python3 mnist.py predict quantized.json image.json

The float JSON has two objects named `hidden` and `output`. Each contains
an output-major `weights` matrix (32 × 784 and 10 × 32 respectively) and
a `bias` vector (32 and 10 entries). The exporter selects a symmetric
power-of-two weight scale per layer and rounds biases in accumulator units.
Use a flat JSON array of 784 grayscale bytes in row-major order for the image.

The host shifts pixels right once (128 counts per unit). Icarus runs the
hidden layer with ReLU at 16 counts per unit. Python unpacks those RTL
bytes and supplies them to a second RTL run at 4 counts per logit unit.
Both layers check full sums, quantized bytes and padding against integer
dot products. The first maximum among ten signed logits wins.

`python3 tests/network.py` exercises both commands with a known-answer
fixture and seeded random weights. These synthetic tests measure arithmetic
agreement. The trained INT8 checkpoint is in `mnist_int8.json`. Images are not bundled.

## Trained MNIST evaluation

| Execution path | Correct | Accuracy |
| --- | ---: | ---: |
| Float32 software | 9,645 / 10,000 | 96.45% |
| INT8 software | 9,633 / 10,000 | 96.33% |
| INT8 RTL simulation, first 100 test images | 99 / 100 | 99% |

All 1,000 simulated output logits matched the INT8 software model exactly.
The RTL subset is a correctness check. Use the full test set for accuracy.
Both models use the same seven-bit input pixels. Quantization reduced
accuracy by 0.12 percentage points. These measurements exclude FPGA timing.

To reproduce, install NumPy (tested with 2.3.5) and Icarus Verilog. Download
the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)
outside the repository. The archive used here has SHA-256
`731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`.

    VECLIB_MAXIMUM_THREADS=1 python3 evaluate.py ../mnist.npz --rtl 100 --save ../float.json
    python3 mnist.py predict mnist_int8.json image.json

Training uses the 60,000 training images, seed 187, 12 epochs and batches
of 128. Floating-point libraries can change the trained weights slightly.
The included checkpoint preserves the exact quantized parameters used here.
