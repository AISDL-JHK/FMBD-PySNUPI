# FMBD-SNUPI

`FMBD-SNUPI` is an independent runtime package for flexible multibody Brownian
dynamics. PySNUPI remains an offline preprocessor that produces reduced-order
body data; this package owns reconstruction, interactions, dynamics, protocols
and output orchestration.

The distribution name is `FMBD-SNUPI`; the Python import namespace remains
`FMBD`:

```python
from FMBD import FMBDSystem
```

Internal units are nm, pN, ps, pN nm and rad.

The supported runtime uses Torch tensors on CPU and CUDA. It provides a stable
body-data schema, geometry and force abstractions, stateful interactions,
Brownian integration, live logging, and PDB/DCD observers. The default
integrator is stochastic midpoint Brownian; the former Euler Brownian update
remains selectable through `IntegratorOptions(scheme="euler_brownian")`.
Both schemes include the rigid translation thermal drift required for an
arbitrary body origin when translation and rotation are correlated. It is
computed from the supplied noise tensor and enabled with `pose_brownian`.
The same correction is used on CPU/CUDA and in scalar/batched updates.

From the repository root, install with `python -m pip install -e .`.
PDB/DCD writing uses NumPy and does not require MDAnalysis. The optional
`.[trajectory]` extra installs MDAnalysis for reading and inspecting outputs.


### Aqueous self-assembly

`FMBD.assembly` adds MC/FMBD orchestration using the existing `FMBDSystem`,
body models and integrator. `PotentialInteraction` accepts a Torch potential
(with automatic nodal forces and spatial moments) or a matching analytic force.
MC uses an explicit conservative energy contract; force-only and global
interactions remain in FMBD. Binding sites, docking/release rules and post-dock
relaxation are declarative inputs. Versioned checkpoints preserve cluster
geometry, mobility, physical time, relaxation deadlines and RNG state.

See the [Korean assembly guide](docs/assembly.md) and the short, CPU-default
[custom potential example](examples/assembly_custom_potential.py).
The optional `CampaignAssemblySimulation` preserves the calibrated accelerated
capture/Morse/DH experiment as a packaged preset. Its CUDA dependencies are
available via `.[assembly-cuda12]` or `.[assembly-cuda13]`; normal assembly
imports need only NumPy/Torch. Arbitrary user functions use the Torch evaluation
path and do not automatically acquire fused CUDA-packet performance.

### Optional nonlinear internal forces

`Simulation(..., internal_force_model={"body_id": provider})` replaces only
selected bodies' internal constitutive forces. The default remains `-Kq`.
`PySNUPIFixedPairInternalForce` optionally assembles actual nonlinear FE forces
and projects them into the unchanged modal basis, with batched evaluation for
bodies sharing a provider. It retains the supplied mobility/noise model and a
fixed intrabody ES-pair domain; it does not introduce a learned force model or
online contact search. Missing nonlinear energy diagnostics are omitted.
Install the matching optional `.[nonlinear-cuda12]` or `.[nonlinear-cuda13]`
dependencies and provide PySNUPI separately. See
[nonlinear internal forces](docs/nonlinear_internal_forces.md) for the API,
checkpoint identity, diagnostic energy coverage and validation limits.

### Safe live trajectories

Assembly output separates lossless frame recording from viewer publication.
It uses a single background copier with a pinned complete-frame prefix and
adaptive publication intervals (minimum 60 seconds, target 5% copy duty).
Integration does not wait for ordinary full-file viewer copies; normal
finalization drains the copier and publishes all final frames. See the
[assembly guide](docs/assembly.md) for its independent output policy options.

`DCDTrajectoryWriter(path, every=100, publish_every=10)` saves coordinates
every 100 integration steps and publishes a complete viewer-readable DCD
every 10 saved frames. Initial and final publication are always attempted.
The append-only `.<filename>.stream` journal is flushed and closed after each
frame; `path` is replaced atomically from a temporary snapshot. A Windows
viewer locking `path` only delays publication, never integration or journal
recording. Reopen the public DCD to see its latest snapshot. If it is still
locked at completion, a `<stem>_complete.dcd` final copy is published instead.
The journal retains all recorded frames for recovery.

Snapshots are copied with bounded memory, but copy cost grows with trajectory
length. Increase `publish_every` for long runs; it does not change sampling or
discard any saved frames. **FMBD 0.3 defaults to coarse mmCIF + PSF structure
output**, with `load_vmd.tcl` for explicit FE/crossover connectivity and numeric
body SEGIDs. Every coordinate record is one FE node, not a reconstructed atom.
`Simulation(..., output_dir=...)` adds `system.cif`/`system.psf` when no structure
observer was selected. Assembly outputs also include `final_structure.cif`/`.psf`.
The DCD observer and log intervals retain their existing behavior.

```python
from FMBD import MMCIFTopologyWriter, DCDTrajectoryWriter
observers = [MMCIFTopologyWriter("output/system.cif"),
             DCDTrajectoryWriter("output/trajectory.dcd", every=500)]
```

mmCIF uses standard **Angstrom** coordinates; native DCD, NPZ and dynamics remain
in **nm**. Source the generated VMD loader and run `fmbd_load /path/to/output
initial 1 nm` to reconcile units, PBC dimensions, node ordering and explicit
bonds. Use `angstrom` as the last argument for Angstrom display. Numeric body IDs
are retained through docking and can be supplied with `body_ids={"u2":2,"u42":42}`.
SNUPY residue/base information, helix IDs and all coarse edges are retained in
mmCIF categories; PSF carries explicit visualization bonds. Its charge 0/mass 1
are visualization placeholders and never simulation inputs.

`PDBTopologyWriter` remains an explicit compatibility choice for structures with
at most 99,999 nodes. Its coordinates remain nm unless `coordinate_scale` is set.
Previously generated files and the archived standalone NumPy/CuPy API are not
converted. See [structure output and migration](docs/structure_output.md).

Process log records follow the DCD frame-saving interval (`every`), independently
of the public DCD snapshot publication interval (`publish_every`). Simulation
automatically aligns registered log writers and evaluates force/energy
diagnostics on logged steps, even if `diagnostics_every` is omitted. If multiple
DCD writers are registered, the first sets the log interval. Without a DCD
writer, the log writer's configured interval is used.
The default saving/logging interval is 500 integration steps (2.5 ns at dt=5 ps).
Pass `InterBodyBond` entries to `MMCIFTopologyWriter` to include linker edges;
an implicit ssDNA linker is a bond, not an explicit nucleotide chain.

### Single-strand connectors

`FMBD.interaction.SingleStrandBeamInteraction` uses the PySNUPI mean ssDNA
material law, including length-dependent axial rigidity and corotational
bending/torsion. `SingleStrandDNAParameters.from_nucleotides(16)` means 16
unpaired nucleotides plus two attachment bases (bridge count 18). It determines
the axial rest length from the material rather than initial body placement.
Angular reference frames are captured at initialization. Nodal force/moment
are evaluated analytically in batches; potential quadrature runs only for
requested diagnostics. The midpoint integrator and generalized-force
projection are unchanged.

### Body batching

Body batching is enabled by default. Rigid pose updates group all dynamic
bodies by device/dtype, regardless of node or mode counts. ROM reconstruction,
elastic force, and nodal-wrench projection group bodies by node/NMA/POD counts
without padding. Repeated BodyModel instances share matrix storage through
zero-stride batch views; distinct equal-sized models use cached stacked
matrices. Mixed sizes run in separate groups. Single-body reconstruction and
force evaluation retain the scalar path.

Brownian draws preserve body insertion order and channel-specific enable
flags, so scalar and batched updates can be compared using the same seed.
Fixed bodies continue to contribute interactions and outputs but are not
integrated. To select the original execution path for comparison, use
`FMBDSystem(batch_bodies=False)` and
`IntegratorOptions(batch_bodies=False)`. No physical parameters or time steps
change. Immutable model matrices are cached; replacements and in-place tensor
updates invalidate stacked caches. Diagnostics norms are calculated only on
requested diagnostic steps in the batched integrator.

For CUDA execution, install the Torch build matching the server driver/runtime,
then install FMBD-SNUPI normally. A model selects a device when it is loaded:
`BodyModel.from_fmbd_data(path, device="cuda:0")`.

The intermediate NumPy/SciPy and CuPy implementation is retained under
`FMBD.legacy_numpy_cupy` for result reproduction and future backend work. It is
not the default runtime. Install `.[legacy-numpy-cupy]`,
`.[legacy-cuda12]`, or `.[legacy-cuda13]` only when that archived backend is
required. The old `cuda`, `cuda12`, and `cuda13` extras remain compatibility
aliases for environments created with FMBD-SNUPI 0.1.

PySNUPI's `snupy.mor_fmbd_input` pickle is loaded directly by
`BodyModel.from_fmbd_data(...)`; FMBD does not import PySNUPI at runtime.

See [the Korean quick-start guide](docs/quickstart_ko.md) and
[the two-body baseline template](examples/baseline_two_body.py).

### Technical theory

The [technical documentation](docs/theory/README.md) covers the mathematical
model, mode reduction, nodal force projection, hydrodynamic mobility, Brownian
integration, origin-dependent thermal drift, and built-in interactions.
It distinguishes the implemented approximations from exact finite-rotation
and configuration-dependent hydrodynamic formulations.

The explicit-topology `AcceleratedAssemblySimulation` extends the latest GPU-resident
cluster MC/FPT path to larger homogeneous bodies, including 7247-node 24HB units,
with packed nonlinear FMBD callbacks. See [its scope and validation](docs/accelerated_assembly.md).

Explicit-port campaigns may opt into `docking_criteria['stable_binding']` (0.4.1).
This operational classifier combines short/near contact counts, fitted material
port-frame tilt/roll, and **Morse-only** binding energy over a time-covered
rolling window. The same predicate acquires and retains bonds and gates the
FMBD-to-MC transition after `post_dock_relax_ns`; no all-pairs legacy bound is
reapplied. A failed observed window releases its bond and cancels the pending
hold. Unobserved MC gaps cannot count as dwell, and reactivated existing bonds
must regain full observation coverage before freezing. Windows are checkpointed
and policy changes are rejected on restart. Far-field MC/FPT, force parameters,
time steps and the legacy all-pairs mode are unchanged. These are operational
labels, not chemical binding-state or equilibrium guarantees.

### GPU-resident linear-NMA execution (0.5)

`GPUCellPairInteraction` and `CUDAGraphRunner` provide an opt-in fixed-topology
CUDA FP64 path for many-body capture + Morse + capped Debye-Huckel dynamics.
The ordinary Euler/midpoint Brownian integrator, all modes, full rigid mobility,
thermal drift and per-body random draw order are retained. This is linear NMA
(`-Kq`), not an implicit nonlinear FE, OU, mode truncation or larger time step.

```python
from FMBD import GPUCellPairInteraction, CUDAGraphRunner

# Configure normal bodies, NMA integrator, protocol, and an explicit CUDA
# torch.Generator first. bindings contains (body_a, node_a, body_b, node_b).
system.add_interaction(GPUCellPairInteraction(
    tuple(system.bodies), bindings, physics, skin_nm=2.0))
simulation.initialize()
runner = CUDAGraphRunner(simulation)
runner.advance(1000)  # no CPU/GPU readback inside these 1000 numerical steps
# State, RNG and geometry are current; it is now safe to publish/checkpoint.
```

The spatial hash rebuilds an exact Verlet CSR on the GPU only when the GPU
maximum-displacement guard requires it. Hash collisions are checked, periodic
cells are de-duplicated, native pairs are excluded from DH, and the original
physical cutoff is tested on every force evaluation. There is no capped
neighbor count: exceeding allocated CSR storage raises an error and the runner
rolls back the entire block, including RNG. Increase `neighbor_capacity` on the
interaction before retrying if necessary. Nonfinite coordinates likewise fail
without accepting a partial block. List row order and warp reduction order
are deterministic; comparison to older summation orders is at FP64 roundoff.

For compatible bodies, shared FP64 matrix tiles can be reused across bodies. A
one-time graph-timed comparison selects shared FP64 kernels or cuBLAS for
each position/elasticity/mobility/noise map and batch size without drawing from the simulation RNG. Selection
can differ across devices/processes; bitwise cross-device reproducibility is
not promised. `CUDAGraphRunner(..., shared_basis=False)` disables this tuning.
Full displacement and material frames are transparently lazy, not omitted;
the tensor properties `reconstruction.U`, `Qlocal`, and `Qglobal` remain
available for observers and ordinary beam/linker consumers.

This runner currently requires at least two CUDA FP64 bodies, body batching,
an explicit same-device generator, no resPOD/OU or nonlinear FE providers,
and either this GPU pair interaction or no interactions. Other physics must
use the ordinary `Simulation` path; it is explicitly rejected, never dropped.
Topology/model/options/state-buffer changes invalidate capture. A system must
not be mutated concurrently with an `advance()` block. Choose block boundaries
at every required MC coupling/routing/docking/output event; this API does not
authorize skipping those events. `step()` checks errors each step and runs
normal observer scheduling; requested diagnostic steps use eager evaluation,
including independent GPU diagnostic pair energies. Python scheduling, file
I/O, errors and block-boundary checks remain host responsibilities.

The general runtime also avoids projection for bodies that receive no nodal
loads, and the scalar nodal projection no longer repacks the large basis each
step. These optimizations preserve arbitrary moments and the CPU/autograd path.
Assembly structure exports reconstruct metadata-only model clones separately
so chain labels do not cause a full basis copy per output body (0.5.1).
