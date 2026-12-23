# INT8 systolic accelerator

SystemVerilog prototype for tiled dense neural network inference. The 4×4
weight-stationary array computes four signed dot products per tile.
The RTL controller schedules each tile and carries int32 partial sums
between tiles. Layer sequencing and trained MNIST evaluation are pending.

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
