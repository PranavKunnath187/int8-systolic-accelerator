// One command per 4x4 tile. A first..last sequence produces four outputs.
module tile_controller (
    input logic clk, rst, in_valid, first, last,
    output wire in_ready,
    input logic [31:0] activations,
    input logic [127:0] weights, bias,
    input logic [4:0] shift,
    input logic relu,
    output logic out_valid,
    input logic out_ready,
    output logic [127:0] sums,
    output wire [31:0] result
);
    logic busy, final_tile, use_relu;
    logic [2:0] phase;
    logic [31:0] x;
    logic [4:0] scale;
    wire [31:0] west;
    wire [127:0] north, south;
    assign in_ready = !rst && !busy && !out_valid;
    wire load = in_valid && in_ready;

    array4 array_inst(.clk(clk), .load(load), .weights(weights),
                      .west(west), .north(north), .south(south));

    for (genvar i=0; i<4; i++) begin : lane
        wire inject = busy && phase == i;
        assign west[8*i+:8] = inject ? x[8*i+:8] : 8'd0;
        assign north[32*i+:32] = inject ? sums[32*i+:32] : 32'd0;
        requant quant(sums[32*i+:32], scale, use_relu, result[8*i+:8]);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 0;
            out_valid <= 0;
            sums <= 0;
            phase <= 0;
        end else if (load) begin
            busy <= 1;
            phase <= 0;
            x <= activations;
            final_tile <= last;
            scale <= shift;
            use_relu <= relu;
            if (first) sums <= bias;
        end else if (busy) begin
            // Column i updates south after edge 3+i. Capture one edge later.
            for (integer i=0; i<4; i++)
                if (phase == 3'(4+i)) sums[32*i+:32] <= south[32*i+:32];
            phase <= phase + 1'b1;
            if (phase == 7) begin
                busy <= 0;
                out_valid <= final_tile;
            end
        end else if (out_ready) out_valid <= 0;
    end
endmodule
