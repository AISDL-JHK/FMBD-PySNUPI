"""VMD loader shared by all default FMBD structure outputs."""
from pathlib import Path
import warnings

VMD_LOADER_TCL = r'''# VMD loader for coarse FMBD output. Source once in the Tk Console:
#   source /path/to/output/load_vmd.tcl
#   fmbd_load /path/to/output initial 1 nm
# Args: directory, initial|final, trajectory 0|1, display units nm|angstrom.
# PSF supplies explicit FE/crossover bonds; no distance-based bond guessing.

proc fmbd_load {directory {which initial} {trajectory 1} {units nm}} {
    if {$which ni {initial final}} {error "which must be initial or final"}
    if {$units ni {nm angstrom}} {error "units must be nm or angstrom"}
    set directory [file normalize $directory]
    if {$which eq "initial"} {set bases {system initial unit_equilibrium}} else {set bases {final_structure final}}
    set base ""
    foreach candidate $bases {
        if {[file exists [file join $directory $candidate.psf]] && [file exists [file join $directory $candidate.cif]]} {
            set base $candidate
            break
        }
    }
    if {$base eq ""} {error "Matching coarse PSF/mmCIF files not found in $directory"}
    # mmCIF cell lengths are Angstrom; retain correct PBC dimensions in either
    # display unit, even when a native DCD has no explicit unit-cell records.
    set lengths [dict create]
    set header [open [file join $directory $base.cif] r]
    while {[gets $header line]>=0} {
        if {[regexp {^_cell\.length_([abc])[ \t]+([0-9.eE+-]+)} $line -> axis value]} {
            dict set lengths $axis $value
        }
        if {[string match "_atom_site.*" $line]} {break}
    }
    close $header
    set molid [mol new [file join $directory $base.psf] type psf waitfor all autobonds off]
    if {[catch {
        mol addfile [file join $directory $base.cif] type pdbx waitfor all molid $molid autobonds off
        set selection [atomselect $molid all]
        if {$units eq "nm"} {
            $selection frame 0
            $selection move {{0.1 0 0 0} {0 0.1 0 0} {0 0 0.1 0} {0 0 0 1}}
        }
        set dcd [file join $directory trajectory.dcd]
        if {$trajectory && [file exists $dcd]} {
            # The native DCD already includes its initial frame; avoid duplication.
            animate delete beg 0 end 0 $molid
            mol addfile $dcd type dcd waitfor all molid $molid autobonds off
            if {$units eq "angstrom"} {
                for {set frame 0} {$frame < [molinfo $molid get numframes]} {incr frame} {
                    $selection frame $frame
                    $selection move {{10 0 0 0} {0 10 0 0} {0 0 10 0} {0 0 0 1}}
                }
            }
        }
        $selection delete
        if {[dict size $lengths]==3} {
            if {$units eq "nm"} {set factor 0.1} else {set factor 1.0}
            set cell [list [expr {$factor*[dict get $lengths a]}] [expr {$factor*[dict get $lengths b]}] [expr {$factor*[dict get $lengths c]}] 90 90 90]
            for {set frame 0} {$frame < [molinfo $molid get numframes]} {incr frame} {
                molinfo $molid set frame $frame
                molinfo $molid set {a b c alpha beta gamma} $cell
            }
        }
        mol delrep 0 $molid
        mol representation Lines 1.5
        mol color SegName
        mol selection all
        mol material Opaque
        mol addrep $molid
        mol rename $molid "FMBD coarse: $base ($units)"
        molinfo $molid set frame 0
        display resetview
    } message options]} {
        mol delete $molid
        return -options $options $message
    }
    puts "FMBD: loaded [molinfo $molid get numatoms] coarse nodes / [molinfo $molid get numframes] frames; display unit $units"
    return $molid
}
'''


def write_vmd_loader(path):
    """Write the unit-aware coarse loader; preserve an existing customized file."""
    path=Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != VMD_LOADER_TCL:
            warnings.warn(f"Existing VMD loader retained: {path}", RuntimeWarning, stacklevel=2)
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(VMD_LOADER_TCL,encoding="utf-8",newline="\n")
    return path
