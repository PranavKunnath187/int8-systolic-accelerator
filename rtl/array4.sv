// One stationary weight per cell. Lane zero occupies the low bits.
module array4 (
    input logic clk, load,
    input logic [127:0] weights,
    input logic [31:0] west,
    input logic [127:0] north,
    output wire [127:0] south
);
    for (genvar r=0; r<4; r++) begin : row
        for (genvar c=0; c<4; c++) begin : col
            logic signed [7:0] w, x;
            logic signed [31:0] sum;
            wire signed [7:0] a;
            wire signed [31:0] psum;
            if (c==0) assign a = west[8*r+:8];
            else assign a = row[r].col[c-1].x;
            if (r==0) assign psum = north[32*c+:32];
            else assign psum = row[r-1].col[c].sum;
            wire signed [15:0] product = a*w;
            always_ff @(posedge clk) begin
                if (load) begin
                    w <= weights[8*(4*r+c)+:8];
                    x <= 0;
                    sum <= 0;
                end else begin
                    x <= a;
                    sum <= psum + {{16{product[15]}},product};
                end
            end
            if (r==3) assign south[32*c+:32] = sum;
        end
    end
endmodule
