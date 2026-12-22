# Digilent Arty A7-100T. RX and TX names here follow the FPGA's point of view.
# https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc
set_property PACKAGE_PIN E3  [get_ports clk]
set_property PACKAGE_PIN D9  [get_ports btn0]
set_property PACKAGE_PIN A9  [get_ports rx]
set_property PACKAGE_PIN D10 [get_ports tx]
set_property PACKAGE_PIN H5  [get_ports {led[0]}]
set_property PACKAGE_PIN J5  [get_ports {led[1]}]
set_property PACKAGE_PIN T9  [get_ports {led[2]}]
set_property PACKAGE_PIN T10 [get_ports {led[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {clk btn0 rx tx led[*]}]
create_clock -period 10.000 -name sysclk [get_ports clk]
# Both inputs enter dedicated synchronizers. The serial link and LEDs
# have no source-synchronous I/O timing relationship to sysclk.
set_false_path -from [get_ports {btn0 rx}]
set_false_path -to [get_ports {tx led[*]}]
