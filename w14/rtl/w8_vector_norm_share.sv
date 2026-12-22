// A normalization request carries the launch and streaming inputs. A
// response carries readiness, stream requests/results, and completion.
// Request, MSB first:
//   cancel, start, centered affine, length, epsilon, read ready, value valid,
//   value, gamma, beta, output ready, done ready.
// Response, MSB first:
//   start ready, read valid, read index, read affine, value ready,
//   output valid, output index, output, done valid, error, saturated.
module w8_vector_norm_share #(
    parameter int CLIENTS = 4,
    localparam int OWNER_BITS = CLIENTS > 1 ? $clog2(CLIENTS) : 1
) (
    input logic clk,
    input logic reset,
    input logic [CLIENTS-1:0][143:0] request,
    output logic [CLIENTS-1:0][57:0] response
);
    localparam int CANCEL = 143, START = 142, DONE_READY = 0;
    localparam int START_READY = 57, DONE_VALID = 2;

    logic active;
    logic [OWNER_BITS-1:0] owner, target;
    logic offered;
    logic [143:0] command;
    logic [57:0] report;
    logic start, centered_affine, read_ready, value_valid, output_ready, done_ready;
    logic start_ready, read_valid, read_affine, value_ready, output_valid, done_valid, error, saturated;
    logic [8:0] length, read_index, output_index;
    logic [31:0] epsilon;
    logic signed [31:0] value, gamma, beta, output_q16;
    logic [CLIENTS-1:0] cancel_request, start_request;
    for (genvar client = 0; client < CLIENTS; client++) begin : command_control
        assign cancel_request[client] = request[client][CANCEL];
        assign start_request[client] = request[client][START];
    end
    wire cancel = active && cancel_request[owner];
    wire accepting = !reset && !active && offered && start_ready;
    wire retiring = active && (cancel || (report[DONE_VALID] && command[DONE_READY]));

    always_comb begin
        offered = 0;
        target = owner;
        if (!active) begin
            for (int client = 0; client < CLIENTS; client++) begin
                if (!offered && start_request[client] && !cancel_request[client]) begin
                    offered = 1;
                    target = OWNER_BITS'(client);
                end
            end
        end
    end

    assign command = (active || offered) ? request[target] : '0;
    assign {start, centered_affine, length, epsilon, read_ready, value_valid,
            value, gamma, beta, output_ready, done_ready} = command[142:0];
    assign report = {start_ready, read_valid, read_index, read_affine, value_ready,
                     output_valid, output_index, output_q16, done_valid, error, saturated};

    always_comb begin
        response = '0;
        if (!reset && active && !cancel) response[owner] = report;
        else if (accepting) response[target][START_READY] = 1;
    end

    w8_vector_norm engine (
        .clk, .reset(reset || cancel), .start_valid(!active && offered && start), .start_ready,
        .centered_affine, .vector_length(length), .epsilon_q32(epsilon),
        .read_valid, .read_ready, .read_index, .read_affine, .value_valid, .value_ready,
        .value_q16(value), .gamma_q16(gamma), .beta_q16(beta),
        .output_valid, .output_ready, .output_index, .output_q16,
        .done_valid, .done_ready, .done_error(error), .saturated
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 0;
            owner <= 0;
        end else if (accepting) begin
            active <= 1;
            owner <= target;
        end else if (retiring) active <= 0;
    end
endmodule
