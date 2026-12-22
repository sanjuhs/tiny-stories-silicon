`default_nettype none
// One AXI4-Lite write and one read can be outstanding independently.
module vocab_ocl (
    input  wire clk, reset,
    input  wire [31:0] ocl_cl_awaddr, ocl_cl_wdata, ocl_cl_araddr,
    input  wire [3:0] ocl_cl_wstrb,
    input  wire ocl_cl_awvalid, ocl_cl_wvalid, ocl_cl_bready,
    input  wire ocl_cl_arvalid, ocl_cl_rready,
    output wire cl_ocl_awready, cl_ocl_wready, cl_ocl_arready,
    output reg  cl_ocl_bvalid, cl_ocl_rvalid,
    output reg  [31:0] cl_ocl_rdata,
    output reg  [1:0] cl_ocl_rresp, cl_ocl_bresp
);
    localparam [31:0] ID = 0, STATUS = 4, START = 8, INPUT_BYTE = 12, SCORE = 16;
    localparam [1:0] OKAY = 2'b00, SLVERR = 2'b10;

    // Capture either half first. Commit once both are present.
    reg have_addr, have_data;
    reg [31:0] addr, data;
    reg [3:0] strb;
    reg [7:0] count;
    reg busy, score_read;
    wire full = count[7];  // Saturates at 128 until START.
    wire write_ok = !reset && have_addr && have_data && !busy &&
                    (strb == 4'b0001 || strb == 4'b1111);
    wire load = write_ok && addr == INPUT_BYTE && !full;
    wire start = write_ok && addr == START && full && data < 32;
    wire [31:0] score;
    wire valid, last;
    wire pop = cl_ocl_rvalid && ocl_cl_rready && score_read;

    vocab_head head (
        .clk(clk), .reset(reset), .load(load), .start(start),
        .index(count[6:0]), .activation(data[7:0]), .shift(data[4:0]),
        .score(score), .valid(valid), .last(last), .ready(pop)
    );

    assign cl_ocl_awready = !reset && !have_addr && !cl_ocl_bvalid;
    assign cl_ocl_wready  = !reset && !have_data && !cl_ocl_bvalid;
    always @(posedge clk) begin
        if (reset) begin
            have_addr <= 0;
            have_data <= 0;
            cl_ocl_bvalid <= 0;
            cl_ocl_bresp <= OKAY;
            count <= 0;
            busy <= 0;
        end else begin
            if (cl_ocl_awready && ocl_cl_awvalid) begin
                addr <= ocl_cl_awaddr;
                have_addr <= 1;
            end
            if (cl_ocl_wready && ocl_cl_wvalid) begin
                data <= ocl_cl_wdata;
                strb <= ocl_cl_wstrb;
                have_data <= 1;
            end
            if (have_addr && have_data) begin
                have_addr <= 0;
                have_data <= 0;
                cl_ocl_bvalid <= 1;
                cl_ocl_bresp <= (load || start) ? OKAY : SLVERR;
            end else if (ocl_cl_bready) cl_ocl_bvalid <= 0;

            if (load) count <= count + 1'b1;
            if (start) begin
                count <= 0;
                busy <= 1;
            end else if (pop && last) busy <= 0;
        end
    end

    // Snapshot at AR. Only an accepted, successful SCORE response advances a row.
    assign cl_ocl_arready = !reset && !cl_ocl_rvalid;
    always @(posedge clk) begin
        if (reset) begin
            cl_ocl_rvalid <= 0;
            cl_ocl_rdata <= 0;
            cl_ocl_rresp <= OKAY;
            score_read <= 0;
        end else if (cl_ocl_arready && ocl_cl_arvalid) begin
            cl_ocl_rvalid <= 1;
            cl_ocl_rresp <= OKAY;
            score_read <= ocl_cl_araddr == SCORE && valid;
            case (ocl_cl_araddr)
                ID: cl_ocl_rdata <= 32'h57313346;
                STATUS: cl_ocl_rdata <= {28'b0, full, valid && last, valid, busy};
                SCORE: begin
                    cl_ocl_rdata <= valid ? score : 0;
                    cl_ocl_rresp <= valid ? OKAY : SLVERR;
                end
                default: begin
                    cl_ocl_rdata <= 0;
                    cl_ocl_rresp <= SLVERR;
                end
            endcase
        end else if (ocl_cl_rready) cl_ocl_rvalid <= 0;
    end
endmodule
`default_nettype wire
