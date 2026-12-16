module tb;
    logic clk=0, load, relu;
    logic [127:0] weights, north;
    logic [31:0] west;
    logic [4:0] shift;
    wire [127:0] south;
    wire [31:0] q;
    array4 dut(.*);
    for (genvar i=0;i<4;i++) begin : outputs
        requant scale(south[32*i+:32],shift,relu,q[8*i+:8]);
    end
    integer fd;
    initial begin
        fd=$fopen("vectors","r");
        if (!fd) $fatal(1,"Cannot open vectors");
        while ($fscanf(fd,"%h %h %h %h %h %h",load,weights,west,north,shift,relu)==6) begin
            #1 clk=1;
            #1 clk=0;
            $display("%h %h",south,q);
        end
        $finish;
    end
endmodule
