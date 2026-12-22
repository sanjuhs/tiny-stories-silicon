# Digilent Arty A7-100T revision D/E. JA1..4 and JA7.
# https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc
set_property PACKAGE_PIN E3  [get_ports clk]
set_property PACKAGE_PIN D9  [get_ports btn0]
set_property PACKAGE_PIN H5  [get_ports {led[0]}]
set_property PACKAGE_PIN J5  [get_ports {led[1]}]
set_property PACKAGE_PIN T9  [get_ports {led[2]}]
set_property PACKAGE_PIN T10 [get_ports {led[3]}]
set_property PACKAGE_PIN D13 [get_ports data_ready]
set_property IOSTANDARD LVCMOS33 [get_ports *]
create_clock -period 10.000 -name sysclk [get_ports clk]
set_false_path -from [get_ports btn0]
set_false_path -to [get_ports {data_ready led[*]}]
