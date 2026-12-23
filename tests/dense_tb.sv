// Consume consecutive output groups without resetting between layers.
module dense_tb;
    logic clk=0, rst=1, in_valid=0, first, last, relu, out_ready=0;
    logic [31:0] activations;
    logic [127:0] weights, bias;
    logic [4:0] shift;
    wire in_ready, out_valid;
    wire [127:0] sums;
    wire [31:0] result;
    tile_controller dut(.*);
    integer fd, fields, stalls;
    logic [159:0] held;

    task tick;
        begin #1 clk=1; #1 clk=0; end
    endtask

    initial begin
        fd=$fopen("commands","r");
        if (!fd) $fatal(1,"missing commands");
        tick(); rst=0; #1;
        while (!$feof(fd)) begin
            fields=$fscanf(fd,"%h %h %h %h %h %h %h %d",
                first,last,activations,weights,bias,shift,relu,stalls);
            if (fields==8) begin
                if (in_ready !== 1) $fatal(1,"controller busy");
                in_valid=1; tick(); in_valid=0;
                activations='x; weights='x; bias='x; shift='x; relu='x;
                repeat (8) begin
                    if (out_valid !== 0) $fatal(1,"early output");
                    tick();
                end
                if (out_valid !== last) $fatal(1,"wrong completion");
                if (last) begin
                    held={sums,result};
                    repeat (stalls) begin
                        tick();
                        if (out_valid !== 1 || in_ready !== 0 || {sums,result} !== held)
                            $fatal(1,"output changed during stall");
                    end
                    $display("group %h %h",sums,result);
                    out_ready=1; tick(); out_ready=0;
                end
            end else if (fields>0 || !$feof(fd)) $fatal(1,"bad command");
        end
        $finish;
    end
endmodule
