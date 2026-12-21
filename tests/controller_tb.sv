module controller_tb;
    logic clk=0, rst=1, in_valid=0, first, last, relu, out_ready=0;
    logic [31:0] activations;
    logic [127:0] weights, bias;
    logic [4:0] shift;
    wire in_ready, out_valid;
    wire [127:0] sums;
    wire [31:0] result;
    tile_controller dut(.*);
    task tick;
        begin #1 clk=1; #1 clk=0; end
    endtask

    task send(input logic start, finish, input logic [31:0] a);
        begin
            if (in_ready !== 1) $fatal(1,"not ready");
            first=start; last=finish; activations=a; in_valid=1;
            tick();
            in_valid=0; activations='x; bias='x; weights='x;
            for (integer t=0;t<8;t++) begin
                if (in_ready !== 0 || out_valid !== 0) $fatal(1,"early handshake");
                tick();
            end
            if (out_valid !== finish) $fatal(1,"incorrect completion");
        end
    endtask

    initial begin
        tick(); rst=0; #1; shift=1; relu=0;
        bias={32'h7fffffff,32'd0,-32'sd5,32'd1};
        // Every row contributes to every output. Lane 0 exceeds int8 before cancellation.
        weights={4{32'h01ff0280}};
        send(1,0,32'h01020304);
        if (sums !== {32'h80000009,-32'sd10,32'd15,-32'sd1279})
            $fatal(1,"first tile %h",sums);
        weights={4{32'h0101ff7f}};
        send(0,1,32'h04030201);
        repeat (3) begin
            if (sums !== {32'h80000013,32'd0,32'd5,-32'sd9} ||
                result !== 32'h800002fb || out_valid !== 1 || in_ready !== 0)
                $fatal(1,"feedback or stall %h %h",sums,result);
            tick();
        end
        out_ready=1; tick();
        bias=0; relu=1; shift=0;
        weights=128'h01000000_00010000_00000100_00000001;
        send(1,1,32'h7f8003ff);
        if (result !== 32'h7f000300) $fatal(1,"restart %h",result);
        tick();
        in_valid=1; tick(); rst=1; tick(); rst=0; in_valid=0; #1;
        if (out_valid !== 0 || in_ready !== 1 || sums !== 0) $fatal(1,"reset");
        $display("PASS: tile feedback, wrap, backpressure, restart and reset");
        $finish;
    end
endmodule
