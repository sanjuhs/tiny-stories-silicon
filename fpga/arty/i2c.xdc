set_property PACKAGE_PIN G13 [get_ports scl]
set_property PACKAGE_PIN B11 [get_ports sda]
set_false_path -from [get_ports {scl sda}]
