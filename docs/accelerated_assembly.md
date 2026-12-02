# Explicit-topology GPU-resident assembly (0.4)

`FMBD.assembly.AcceleratedAssemblySimulation` exposes the latest resident
cluster MC/cached-protection-radius FPT engine for identical bodies with
explicit left/right physical ports. The older `CampaignAssemblySimulation`
retains its calibrated 882-node/six-pair preset. Neither constructor launches
an integration; call `run()` explicitly. The general `AssemblySimulation`
remains the reference API for arbitrary Python potential callbacks.

## Topology, forces and scheduling

Supply `ports={"left": [...], "right": [...]}` with corresponding node order,
1..128 distinct nodes at each end, and explicit capture/Morse/DH parameters
and operational docking criteria. The optimized potential remains capture
(depth 8 kBT, width 1 nm, switch/cut 4/6 nm), Morse (switch/cut 1/2 nm),
DH (charge .7 e, 300 K, Mg 20 mM, dielectric 80, four-Debye-length cutoff).
Unsupported screening or force-law changes are rejected. Both R–L and L–R
are candidates; occupied ports have one partner. Only eligible exact binding
pairs are excluded from DH, including retention of an existing bound pair.
There is no whole-node electrostatic exclusion. For a purely geometric/dwell
basin, explicitly use `binding_energy_upper_kBT=None`; no energy threshold
is added to such a criterion.

No 6HB geometry, drag or modal dimension is substituted. The supplied model
sets its reference geometry, modal operators and full rigid resistance.
Generalized runs require an explicit validated initial `q/R/c` dictionary.
They bypass the 882-node singleton BUFFER helper and immediately use the
general resident cluster MC/FPT engine. Up to 128 bodies are supported.

`flexible_setup(world, system)` is an explicit optional callback: active bodies
have already been added as `u0`, `u1`, etc.; add interactions and return a
body-name → internal-force-provider mapping (or None for linear ROM).
The callback can use a packed GPU interaction and nonlinear projected FE
provider. Its energy **must match the supplied MC law**. Arbitrary custom
forces without an equivalent supported MC energy cannot use this accelerated
path. Omitting the callback uses the built-in interactions and linear ROM.
The caller supplies `dynamics_signature`, hashing its code and constitutive
inputs. The 24HB application in Simulation_Scripts demonstrates this contract.

Pure MC executes packets of 64 sweeps by default; contact, protection radii,
MH acceptance and endpoint gates stay on GPU. Near MC is 10 ps. The archived
adaptive buffer schedule spans 10–1000 ps with the actual cluster's largest
translational diffusion eigenvalue replacing the six-HB scheduling constant.
During FMBD, remote MC advances 10 ps followed by two 5 ps Euler Brownian
FMBD steps, on the same clock (a truncated final interval is shared equally).
No FPT is used while any FMBD group is active. OU stays off. All active bodies
retain their internal modes, translation and rotation.

## FPT and its modeling scope

Each rigid cluster's resistance is assembled from all members, transformed
to its center of mobility. Its full 6×6 tensor drives near MC, including
translation/rotation coupling. Protection spheres use the current frozen
physical shape, periodic minimum-image center separation and a 7 nm safety
separation beyond the finite force support. Radii and diffusion are cached
until the cluster layout/shape changes. FPT requires every radius ≥110 nm.

For each domain, draw a survival quantile, invert the centered absorbing-sphere
survival law, scale by radius²/diffusion and choose the earliest exit. Every
cluster advances by this same elapsed time. Its winner is uniformly on the
boundary; survivors are sampled from the killed heat kernel conditional on
survival. A physical-time cap interrupts *all* domains with the survivor law.
Discard unobserved future exits and reconstruct all domains at the new time.
No free Gaussian is substituted for an interrupted survivor.

The retained far-field approximation is **isotropic translation with
trace(Dtt)/3**, followed by a separate rotational Brownian walk, or uniform
SO(3) after the archived rotational mixing threshold. Rotation is not frozen.
This is not exact anisotropic, coupled six-dimensional first passage. That
approximation is retained from the latest archived implementation, rather
than introducing a new FPT model during a performance port.

## Memory, output and restart

Binding cardinality is compiled independently of the six rigid DOFs. Sparse
list slots grow with actual neighbor demand. Overflow rolls back the
incomplete MC sweep and retries its *same* noise row. Multi-block GPU discovery
retains stable ascending pair indices and avoids a dense (m,m,3) FP64 tensor;
there is no 2048-node fallback for a 7247-node unit. Sparse scalar energies use
the same builder. No cutoff, exclusion, potential or RNG law changes with
list capacity.

Native coarse `system.cif/.psf`, `final_structure.cif/.psf`, DCD, VMD loader,
progress/events/logs and checkpoints use the FMBD output module. mmCIF is Å;
DCD/state arrays remain nm. Logging/publication policy is the existing campaign
policy. Docking is checked every 500 FMBD steps (2.5 ns at 5 ps); a 10 ns dwell
is inferred from consecutive checks, not continuous-time crossing detection.
Post-dock relaxation deadlines remain in physical time, including on restart.

A restart writes to a separate directory. Model SHA, topology, all physical
and docking parameters, the caller's dynamics signature and a versioned CUDA/
algorithm signature must agree. Only termination, device and output intervals
can change. Compact CuPy call-tape RNG and explicit Torch integrator RNG are
restored. Exact replay requires a matching GPU/CuPy/CUDA environment. Different
packet layouts or reference algorithms do not imply bitwise-identical paths.
A failed partial MC/FMBD interval cannot replace the last consistent restart.
`run(max_intervals=N)` is an explicit short verification cap, not a timestep.

## Verification

Optional CUDA tests compare 24-pair fused energy to an independent CPU KDTree,
include an occupied port, check list-overflow rollback/noise reuse, all-24-pair
docking, the 200 ns deadline and aggregate resistance. GPU FPT inverse
quantiles are checked against the CPU survival function; killed-kernel radial
moments are checked against the absorbing-sphere spectral density.

The application additionally validates the actual 7247-node/500-mode inputs:
CPU/GPU/packed-FMBD energy parity, truncated FPT with frozen q, nonlinear FMBD
coupled to a remote MC cluster, bitwise state/RNG restart and same-state short
physical-span timings. Those timings do not establish a natural long-run
assembly speed, equilibrium, yield or probability of ring closure.

## Exact MC screening certificates (0.5.2)

Resident cluster MC reuses the current center-distance calculation for the
proposal screen, compacts candidates with an ordered warp scan, and reuses
each pair's four periodic-image shifts across its nodes and binding sites.
The periodic image still uses the original FP64 division and rounding; no
fast-math, lower precision, cutoff change or new neighbor approximation is used.

For at least eight MC clusters, an ordered pair below the unchanged 110 nm
FPT gate is retained as a witness. Its current separation is recomputed on
every sweep. While that actual pair still proves the gate cannot pass, the
full all-pair protection scan is unnecessary. A failed certificate immediately
restores the full scan; handoff, FPT, output, end and packet exits also compute
the exact returned minimum. This changes neither protection domains nor FPT
sampling, and does not add asynchronous local FPT.

A frozen-coordinate enclosing box also bounds the maximum node displacement
under a proposed rigid move, including all four old/trial periodic-image
choices and explicit FP64 roundoff padding. If the existing exact minimum and
this conservative displacement envelope prove zero DH energy, only the
actual native binding sites must be tested for capture. Otherwise the original
all-node certificate and sequential Metropolis evaluations run unchanged.
`ResidentClusterMC(..., fpt_witness=False, displacement_bounds=False)` disables
these two certificates for independent same-noise checks.

Optional CUDA regressions cover stable pair order up to 128-body workspaces,
periodic contacts, heterogeneous rigid dimers, crossing the FPT gate, partial
end/output boundaries, and conservative displacement envelopes over widely
varying coordinate scales. Noise draws, proposal covariance, Metropolis order,
physical clocks and capacity-retry reuse are unchanged. The versioned kernel
signature changes, so an older checkpoint is not silently accepted.

Short MC benchmarks are not a 100 ms assembly runtime prediction: a single
close pair still limits the global MC interval, and routing, active FMBD,
docking and output must be measured in the full campaign.

## Exact in-flight trial lists (0.5.3)

Large bodies (4096..16384 nodes) use a device-side cell hash for an in-flight
MC trial neighbor rebuild instead of checking every node pair twice. Cell
hash collisions are resolved by checking full integer cell coordinates and
the original FP64 distance test. A transposed bitmap restores the original
256-thread strided list order, so subsequent energy summation, acceptance,
noise consumption and physical clocks are unchanged. The bitmap costs about
N²/8 bytes once per engine (about 6.6 MB for 7247 nodes), not per body pair.
Small bodies and unencodable coordinates retain the dense reference builder;
`ResidentClusterMC(..., trial_cells=False)` explicitly selects that reference.

Neither builder publishes a new list count on capacity overflow. The existing
retry grows the list and reuses the same proposal noise, without exposing an
unfilled list tail. Counters distinguish cell/dense trial builds. Tests cover
periodic images, cutoff ULPs, forced hash collisions, empty/dense lists,
unencodable coordinates, capacity overflow and identical full-noise MC tapes.

No single-cluster multi-GPU sharding is enabled: it was slower in the measured
two-body workload on a P2P-unavailable four-3090 server. Future whole-simulation
parallel scheduling must demonstrate end-to-end benefit and preserve all
cross-component forces, the common physical clock, sequential Metropolis
updates and joint FPT survival/first-event semantics. Independent replicas
improve throughput, not the elapsed time of one trajectory.

## Single-trajectory MC prefetch (0.5.4, experimental, opt-in)

`mc_prefetch_devices=[0, 1]` and `mc_prefetch_chunk_steps=32` enable speculative
execution of consecutive slices of **one** resident MC packet. The first
device must be the simulation's authoritative `device`. The ordered device
list accepts one to four distinct device indices; the initial hardware
validation uses devices 0 and 1, not a claimed four-device scaling result.
The default remains the original single-device path.

The coordinator generates exactly the original three normal/key/uniform tape
draws. A cheap free-move predictor estimates later slice starting poses and
times. Every worker executes the original MC kernel on its own consecutive
tape rows, including the original MH ordering, adaptive intervals and event
gates. These are uncommitted future calculations, not independent replicas.

A later slice is used only after its predicted incoming cluster/body poses
and time match the authoritative predecessor, **and** the full initialized
persistent cache is unchanged from its supplied starting cache. This gate
includes neighbor slot assignment, valid ordered list entries, counts,
reference coordinates and cached energies. Equal poses alone are insufficient:
these caches can affect timestep selection and floating-point energy sums.
Otherwise, subsequent work is discarded and the original engine recomputes
the unused rows of the *same* tape. No timestep is enlarged, potential/cutoff
is dropped or random variate redrawn to recover from a failed prediction.
Cached mirrors are reused only after an exact cache comparison.

Rigid-only worker mirrors hold frozen cluster geometry and mobility, not a
duplicate FMBD system, ROM integration or output trajectory. Only the
authoritative world owns the physical clock, RNG, outputs and checkpoint.
Worker layouts are rebuilt after topology/occupancy/layout changes. Active
FMBD intervals retain the existing single-device MC/FMBD coupling; this
feature does not shard a flexible cluster or alter the FPT sampler/scheduler.
The low-level `PrefetchedClusterMC` wrapper must be closed by its owner; the
assembly runner does so on finalization.

This preserves the existing discrete simulation path, not a new claim of
continuous-time Brownian/first-passage exactness. Communication, cache checks,
discarded speculation, layout setup and output must be included when measuring
whole-run performance. High rejection/cache-rebuild rates can erase the gain.
Short MC improvements do not demonstrate a 100 ms assembly finishing in a day.

The campaign adoption gate is at least **1.5x end-to-end speedup over the
best optimized single-device execution of the same algorithm**, including
communication, synchronization, retries and output. A matched 157.37185 us
natural pilot of the initial prefetch candidate achieved only about 1.10x;
prefetch remains experimental and disabled by default. That pilot is not a
benchmark of subsequent single-device packet-domain optimizations.

## Certified spatial MC packets (0.5.5)

For 16 or more bodies, `ResidentClusterMC` prepares a GPU-resident ordered
pair graph once per kernel launch. Each body has an enclosing periodic
domain around its initial body origin, with 8 nm of displacement padding.
Pairs whose entire domains are separated beyond both the original broad
phase support and adaptive-timestep saturation need not be screened again
at every sweep. The graph preserves the original ascending body-pair order.
It is a calculation certificate, not a physical boundary or a new cutoff.

Every current and trial enclosing body sphere is checked against its domain.
On escape, borderline/nonfinite geometry, the unchanged proposal is evaluated
with the original dense screen; no move is reflected, rejected or redrawn
because of a domain boundary. Checks cover all old/trial combinations and
periodic minimum-image distances. Frozen node geometry, original 6x6 noise
factors, midpoint pose arithmetic, sequential MH ordering, physical intervals,
FPT threshold and random tape are unchanged. Flexible bodies and multi-body
rigid clusters retain their original semantics.

An omitted pair cannot set a shorter adaptive interval: its coarse gap is
beyond `max(8.5, 6 + sqrt(0.4*D_max))` nm, with numerical padding. Every public
packet/event/output endpoint restores the exact original diagnostic minimum.
Graphs are reconstructed on every launch, including neighbor/capacity retries
and after external FPT/FMBD/pose changes; no new physical restart state is
introduced. `packet_domains=False` selects the dense reference path. Low-level
`domain_padding_nm` changes only certificate lifetime, not allowed motion.

Large bodies also use a launch-local rigid-motion certificate to avoid
rechecking all nodes when the original 2 nm Verlet skin is certainly valid.
The certificate uses the actual frozen-node AABB and accumulated poses;
uncertain checks retain the original node maximum reduction and threshold.
Reference arrays, ordered lists and rebuild decisions remain unchanged.
`verlet_guard=False` selects the original check. Counters expose sparse
screens, domain fallbacks, skipped skin checks and full skin checks.

These changes reduce the global *work* induced by a close pair but do not
remove the global small-step clock or enable local FPT. The current FPT uses
an isotropic translational approximation whereas MC uses the full coupled
6x6 diffusion. Expanding that approximation to individually isolated bodies
requires separate anisotropic/rotational/no-passage validation, plus a local
event queue, domain bursting and checkpointed latent-domain state. No such
physics or FPT scheduler change is part of 0.5.5.

## Verified full-6x6 free packets (0.5.6)

The next optimization evaluates the original small midpoint rigid steps on
multiple SMs of **one GPU**, one warp per rigid cluster. It is not an isotropic
FPT propagator or a combined larger Brownian step. The supplied Gaussian,
permutation and acceptance tapes are unchanged. Flexible/active-FMBD worlds
retain their original path. Rigid aggregates use their actual heterogeneous
6x6 factors and the original body-to-cluster mapping.

Predictions never modify authoritative poses, clocks or caches. Each current
and trial body sphere must remain in the packet domains. For potentially
interacting pairs, the verifier reproduces the original coarse candidate
screen and proves either all four node AABBs are separated or that the exact
cached neighbor list remains valid for all old/trial combinations. The latter
checks the original all-node reference displacement maxima against the 2 nm
skin, a node-distance/movement certificate against the actual DH cutoff, and
all allowed native pairs independently against the 6 nm capture support.
Only the same original zero-energy certificates may bypass sequential MH.
Nonzero finite cached energies in the node-list path, or any required
list/reference change, force fallback.

For adaptive intervals, the first implementation supports the existing binary
10 ps / 1 ns regime when `D_max <= 15.625 nm^2/us`. The current gap determines
the candidate interval; the verifier confirms that choice before **every**
predicted proposal. Other diffusion bounds retain the original engine unless
an explicit fixed interval is supplied. Internal pairs in a rigid aggregate
do not contribute MC interaction energies or the adaptive gap; available
internal docking ports must nevertheless retain the original handoff checks.

The unchanged 110 nm FPT gate must remain blocked at every nonterminal
predicted state. Physical ends and unclipped output-step stopping semantics
are retained. The original zero-step endpoint screen supplies exact diagnostic
minima and event priority. On success, cached energies are set to zero only for
the exact union of pairs the original MH broad phase would certify. Ordered
lists, reference arrays, slot assignments and all other initialized cache bits
remain unchanged. On any uncertainty the entire uncommitted prediction is
discarded and the original engine consumes the **same** already supplied tape.

`free_packets=False` selects the previous packet engine. Free prediction
buffers are derived, disposable state; they introduce no new physical clock,
random stream or checkpoint state. Counters distinguish attempts, discarded
predictions and committed physical steps. `stage_cycles_scope` explicitly
excludes the new multi-SM kernels from the sequential-kernel counters; compare
GPU-synchronized whole wall time, not those incomplete stage fractions.

The AABB-only prototype was not adopted: its isolated far-MC benchmark was
about 3x faster, but its matched natural pilot took 128.15 s versus 125.84 s.
Qualification must include the near/list-valid path, natural mixed workloads,
all saved states/RNG/caches and end-to-end cost. No full-day result is implied.

## Exact nonzero-energy lookahead (0.5.7)

For pure rigid worlds with at least 16 bodies, energy lookahead also evaluates
nonzero DH/capture/Morse interactions. It is selected only when a current
domain pair already has a finite nonzero cached energy. Unknown/zero-energy
states retain the existing free prediction or original bulk fallback; failed
zero-energy/ref-validity predictions must not spawn repeated energy lookahead
attempts. A first ordinary bulk packet may initialize energies before this
optimization becomes eligible. Each pair's four old/trial combinations
over the predicted small-step path run on separate GPU blocks. They use the
original ordered Verlet entries, native exclusions, FP64 expressions and
256-thread reduction tree. An initialized old cached energy must bit-match its
recomputation; it is not silently replaced to make prediction succeed.

The verifier visits interacting clusters in the original key/tie order and
uses the original log-uniform acceptance tape. It records cache/dirty histories
only for completed, all-accepted sweeps. A later rejection, timestep switch,
domain uncertainty or reference change stops certification at the preceding
verified prefix. Only that prefix's poses and cache row are committed; zero
certificates from an unverified future are never applied. The original engine
then executes exactly the next unverified sweep with the same noise/key/uniform
row. The remaining suffix is predicted again, without recursion or RNG redraw.

Intermediate prefixes do not run a duplicate zero-step screen: the immediately
following original sweep supplies that screen and all event priorities. Final
packet endpoints still use the original diagnostic reduction. Public
`run_tape` consumes the same supplied rows, returns the original total counts
and every traced pose, and restores the owner clock even on an exception.
No derived prediction is checkpoint state. Active-FMBD worlds, unsupported
diffusion/interval regimes, dense domain graphs (more than 16 pairs) and short
suffixes retain the original sampler. `energy_packets=False` disables this
extension while retaining the 0.5.6 zero-energy path; `free_packets=False`
disables both prediction paths. Multi-GPU prefetch remains separately opt-in,
and still requires at least 1.5x whole-simulation speedup for adoption.

A whole-packet all-accepted prototype was not adopted: one rejection forced
the complete packet to be repeated, reducing a short 8.16x result to 1.44x on
a longer 94-body nonzero-energy fixture. Prefix recovery removed that repeated
work. Qualification must include real rejections and reference rebuilds,
full-tape cache/pose/RNG equivalence, and natural whole-wall cost. These are
single-GPU MC optimizations, not removal of the global close-pair FPT gate or
validation of a 100 ms/day assembly run.

## Reused predicted coordinates and external energy work (0.5.8)

Nonzero-energy packets can materialize the exact frozen-frame node transform
once for each predicted pose and external domain-pair endpoint. The reference
verifier and four old/trial energy choices reuse those FP64 values. Transform,
periodic-image, native-exclusion, potential and strided reduction arithmetic
are unchanged; this is not a compressed shape or a different propagator.

The coordinate owner grows only as needed and is reused by shorter recovery
suffixes. Its default live-buffer budget is 256 MiB (excluding allocator pool
overhead). An oversized request or optional-buffer allocation failure keeps
the on-the-fly exact transform path. `energy_node_cache=False` disables
coordinate reuse without changing the energy sampler or noise tape.

The 16-pair energy work guard now counts only pairs from DIFFERENT existing
rigid clusters. Internal pairs cannot contribute inter-cluster MC energies
and no longer exhaust this guard as rigid aggregates grow. The original FULL
domain list remains authoritative for all internal/external docking-port,
geometry, timestep and FPT checks. Temporary external pair indices and
coordinates are disposable derived state, not new physical rigid merges,
checkpoint state, neighbor lists or interaction cutoffs. Their compaction
preserves the original relative pair order for sequential energy sums.

Known nonzero-energy suffixes of at least four sweeps may use prediction;
shorter/unknown/zero-energy work retains the existing bulk/free behavior.
Every unverified row still goes through the original sampler. Qualification
must include memory-budget/OOM fallback, short outputs and physical ends,
real rejections, unequal body/group maps and aggregates with more than 16
internal domain pairs. No global FPT scheduling/model change is included.

For pure rigid worlds with at least 16 bodies, zero-energy prediction also retains the completed certified
prefix of a zero-energy prediction. A domain/rotation validity certificate is
separate from the NEXT sweep's reference, timestep, handoff and FPT checks:
the latter must not discard an already completed safe sweep. The next original
unverified row is replayed before predicting its suffix. A failure at row zero
keeps the existing bulk fallback, rather than repeatedly predicting one row.
Only zero-energy cache writes certified within the committed prefix are applied;
flags from discarded future rows never change canonical caches. Fully verified
packets reuse their original clock and union fast path. `free_prefix_packets=False`
retains the previous all-or-nothing zero-energy prediction; worlds below 16 bodies
retain that default unless explicitly enabled. `free_packets=False` disables
both prediction paths. Prefix recovery introduces no larger Brownian step,
new random draw, isotropic propagator or asynchronous FPT event.

## Additional exact reuse (0.5.9)

Private `world.reuse_mc_route=True` permits run-local reuse of a reason-zero,
nonempty resident endpoint's no-handoff certificate. The native minimum must
exceed the original threshold by its existing numerical margin, and there
must be no active group or pending post-dock relaxation. Other event reasons,
FPT transitions and flexible intervals use the original route. Every output
or checkpoint hook discards the certificate, as does returning from `run()`.
It defaults on for at least 16 bodies; `world.reuse_mc_route=False` disables it. The derived
routing sparse cache may be materialized less often; canonical resident MC
energies, references, lists, clocks, noise and per-packet states must match.

`energy_endpoint_reuse=True` omits the duplicated old/old energy
of later predicted sweeps. In an all-accepted, unchanged-list prefix it is
the preceding trial/trial energy, with identical poses, periodic images,
native exclusions, FP64 expressions and reduction order. The initial old/old
is still recomputed and checked against the canonical incoming cache. A
rejection or reference/port uncertainty stops the prefix and the unchanged
sampler consumes the next original tape row; a new suffix starts with a fresh
initial old/old check. Skipped output slots explicitly contain NaN, so any
unintended consumer fails rather than reading an uninitialized value. This
option defaults on for at least 16 bodies, with an explicit false override.

The private `world.fmbd_world_views=True` graph path binds
BodyState q/R/c and reconstructed y/x to the corresponding packed global GPU
views. `CUDAGraphRunner(..., geometry_outputs=...)` accepts disjoint contiguous
matching-device/dtype y/x buffers for every body, rejects overlap with model
or state storage, and includes output identities in graph invalidation.
Captured numerical expressions, noise draws, checks and shape-radius arithmetic
are unchanged. Outputs and state aliases are restored transactionally on a
failed prepare/replay, including RNG restoration. The hybrid driver skips its
second set of per-body copies only while EVERY state/geometry pointer still
matches; diagnostic/observer detachment falls back to the original copies.
This defaults on for the graph hybrid driver; `world.fmbd_world_views=False`
retains the original copies. Eager integration is unchanged. A cold CUDA compilation cost must be recorded separately
from warmed steady integration; neither is hidden by a short isolated timing.
