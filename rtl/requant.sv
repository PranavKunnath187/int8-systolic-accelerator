// Arithmetic shift rounds down. Apply optional ReLU before int8 saturation.
module requant (
    input logic signed [31:0] value,
    input logic [4:0] shift,
    input logic relu,
    output logic signed [7:0] result
);
    wire signed [31:0] scaled = value >>> shift;
    always @* begin
        if (scaled > 127) result = 127;
        else if (relu && scaled < 0) result = 0;
        else if (scaled < -128) result = 8'h80;
        else result = scaled[7:0];
    end
endmodule
