# Program the FINAL pulse-streamer bitstream into the board's SPI CONFIGURATION FLASH so the
# FPGA AUTO-BOOTS from flash on power-up -- the program then SURVIVES a power cycle / reboot
# with NO re-run of build_and_program.  (program_fpga.tcl only loads the VOLATILE FPGA config
# SRAM via program_hw_devices, which is lost the moment the board loses power -- this script is
# the persistent counterpart.)  The board.xdc already sets the QSPI boot bitstream properties
# (CONFIG_VOLTAGE 3.3 / CONFIGRATE 50 / SPI_BUSWIDTH 4 / SPI_FALL_EDGE Yes), so the built .bit is
# flash-boot ready; this script only generates the .mcs and writes it to flash.
#
# REQUIREMENTS on the bench (one-time):
#   * the board's MODE jumper/strap must select SPI/QSPI boot (not JTAG) so it loads from flash;
#   * nothing about the flash chip: the script writes to the chip Vivado reads off the board
#     (see "attach the configuration flash" below).
proc path_env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return [file normalize $::env($name)] }
    return $default
}
proc raw_env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
proc zlc_default_project_root {script_dir} {
    if {[info exists ::env(ZLC_PS_PROJECT_ROOT)] && $::env(ZLC_PS_PROJECT_ROOT) ne ""} {
        return [file normalize $::env(ZLC_PS_PROJECT_ROOT)]
    }
    return [file normalize [file join $script_dir .. build]]
}

set script_dir [file normalize [file dirname [info script]]]
set project_root [zlc_default_project_root $script_dir]
set project_dir [path_env_or ZLC_PS_PROJECT_DIR [file join $project_root ps]]
set top zlc_pulse_streamer_top
set default_bit_path [file join $project_dir ps.runs impl_1 ${top}.bit]
set bit_path [path_env_or ZLC_PS_VIVADO_BIT [path_env_or ZLC_PS_BIT $default_bit_path]]
set hw_server_url [raw_env_or ZLC_PS_HW_SERVER_URL [raw_env_or ZLC_HW_SERVER_URL ""]]
set expected_part [raw_env_or ZLC_PS_FPGA_PART ""]
if {$expected_part eq ""} { error "ZLC_PS_FPGA_PART is required; validate streamer_config.json before programming flash" }
set expected_parts [get_parts -quiet $expected_part]
if {[llength $expected_parts] != 1} {
    error "Vivado cannot resolve configured synthesis part '$expected_part'"
}
set expected_device [get_property DEVICE $expected_parts]
if {$expected_device eq ""} { error "Configured part '$expected_part' has no DEVICE property" }
# The flash chip to try first.  Vivado has no "which flash is this?" command: it reads the chip's
# ID only inside program_hw_cfgmem, after a chip has been named, and stops before erasing if the
# two differ.  So this name is only the first try; the chip Vivado reads back decides (below).
# mt25ql128 is what the lab board carries, so there the first try is already right.
set cfgmem_part_name [raw_env_or ZLC_PS_CFGMEM_PART "mt25ql128-spi-x1_x2_x4"]
set flash_size_mb [raw_env_or ZLC_PS_CFGMEM_SIZE_MB 16]
if {![string is integer -strict $flash_size_mb] || $flash_size_mb <= 0} {
    error "ZLC_PS_CFGMEM_SIZE_MB must be a positive integer"
}

puts "ZLC program_flash: persisting bitstream to SPI flash (survives power cycle)"
puts "ZLC program_flash bitstream: $bit_path"
puts "ZLC program_flash: flash chip tried first: $cfgmem_part_name"
if {![file exists $bit_path]} { error "Bitstream not found: $bit_path. Build it first (build_and_program.bat --build-only)." }

# --- generate the .mcs configuration-memory image from the .bit (QSPI x4, matching board.xdc) ---
set mcs_path [file rootname $bit_path].mcs
write_cfgmem -force -format mcs -interface SPIx4 -size $flash_size_mb \
    -loadbit [list up 0x0 $bit_path] $mcs_path
puts "ZLC program_flash generated: $mcs_path"

# --- connect to the board (same proven path as program_fpga.tcl) ---
if {[llength [info commands load_features]]} { catch {load_features labtools} }
if {[llength [info commands open_hw_manager]]} {
    open_hw_manager
} elseif {[llength [info commands open_hw]]} {
    open_hw
}
if {![llength [info commands connect_hw_server]]} {
    error "Vivado hardware Tcl commands are unavailable. Install/enable Vivado LabTools."
}
if {$hw_server_url ne ""} {
    connect_hw_server -url $hw_server_url
} elseif {[catch {connect_hw_server} zlc_connect_error]} {
    puts "connect_hw_server failed: $zlc_connect_error"
    connect_hw_server
}
catch {refresh_hw_server}
set zlc_targets {}
catch {set zlc_targets [get_hw_targets]}
puts "Available hardware targets: $zlc_targets"
if {[llength $zlc_targets] != 1} {
    error "Expected exactly one Vivado hardware target, found [llength $zlc_targets]: $zlc_targets"
}
set zlc_target $zlc_targets
current_hw_target $zlc_target
if {[catch {open_hw_target $zlc_target}]} { catch {close_hw_target}; after 2000; open_hw_target $zlc_target }
set zlc_devices [get_hw_devices]
if {[llength $zlc_devices] != 1} {
    error "Expected exactly one FPGA device, found [llength $zlc_devices]: $zlc_devices"
}
set device $zlc_devices
set actual_part [get_property PART $device]
if {![string equal -nocase $actual_part $expected_device]} {
    error "FPGA device mismatch: streamer_config.json part '$expected_part' resolves to '$expected_device', hardware reports '$actual_part'"
}
current_hw_device $device
refresh_hw_device -update_hw_probes false $device

# --- attach the configuration flash and program the .mcs into it ---
# Vivado's catalogue repeats one flash chip once per FPGA family it supports, so a single
# name comes back many times (137 for s25fl128s in 2019.2). What must be unique is the
# NAME: zero names = unknown chip, two or more = the name matched different chips.
proc zlc_attach_flash {device name mcs_path} {
    set parts [get_cfgmem_parts -quiet $name]
    set names {}
    foreach p $parts { lappend names [get_property NAME $p] }
    set names [lsort -unique $names]
    if {[llength $names] != 1} {
        error "Flash chip '$name' must name exactly one chip in Vivado's catalogue; it names [llength $names]: $names"
    }
    catch {delete_hw_cfgmem [get_property PROGRAM.HW_CFGMEM $device]}
    if {[catch {create_hw_cfgmem -hw_device $device [lindex $parts 0]} err]} {
        error "Could not attach flash chip '$name': $err"
    }
    set cfgmem [get_property PROGRAM.HW_CFGMEM $device]
    set_property PROGRAM.BLANK_CHECK  0 $cfgmem
    set_property PROGRAM.ERASE        1 $cfgmem
    set_property PROGRAM.CFG_PROGRAM  1 $cfgmem
    set_property PROGRAM.VERIFY       1 $cfgmem
    set_property PROGRAM.CHECKSUM     0 $cfgmem
    set_property PROGRAM.ADDRESS_RANGE {use_file} $cfgmem
    set_property PROGRAM.FILES [list $mcs_path] $cfgmem
    set_property PROGRAM.UNUSED_PIN_TERMINATION {pull-none} $cfgmem
    # the cfgmem-helper bitstream (it depends on the chip's interface) goes into the FPGA first
    create_hw_bitstream -hw_device $device [get_property PROGRAM.HW_CFGMEM_BITFILE $device]
    program_hw_devices $device
    return $cfgmem
}
# The chip Vivado read off the board: program_hw_cfgmem prints "Part identified : <chip>" into
# this run's log (fpga.ps1 names it) and only the message, not the Tcl error, carries it.
proc zlc_flash_read_off_board {} {
    if {![info exists ::env(ZLC_PS_LOG_DIR)]} { return "" }
    set log [file join $::env(ZLC_PS_LOG_DIR) program_flash.log]
    if {[catch {set fh [open $log r]; set text [read $fh]; close $fh}]} { return "" }
    set found [regexp -all -inline {Part identified\s*:\s*(\S+)} $text]
    if {[llength $found] == 0} { return "" }
    return [lindex $found end]
}

set cfgmem [zlc_attach_flash $device $cfgmem_part_name $mcs_path]
if {[catch {program_hw_cfgmem -hw_cfgmem $cfgmem} zlc_flash_err]} {
    # a chip mismatch stops before the erase, so nothing has been written yet
    set zlc_chip [zlc_flash_read_off_board]
    if {$zlc_chip eq "" || [string match -nocase "${zlc_chip}-*" $cfgmem_part_name]} {
        error "Flash programming failed with '$cfgmem_part_name': $zlc_flash_err (Vivado's reason is in the messages above)"
    }
    set cfgmem_part_name "${zlc_chip}-spi-x1_x2_x4"
    puts "ZLC program_flash: Vivado read flash chip '$zlc_chip' off the board; writing with '$cfgmem_part_name'."
    set cfgmem [zlc_attach_flash $device $cfgmem_part_name $mcs_path]
    program_hw_cfgmem -hw_cfgmem $cfgmem
}
puts "ZLC program_flash: flash written + verified."

# reboot the FPGA so it loads the freshly-written flash NOW (and on every future power-up)
boot_hw_device $device
puts "ZLC program_flash: rebooted from flash. The program now survives power cycles."
