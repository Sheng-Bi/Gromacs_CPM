# Flexible CPM regression checks

Run `python3 tests/flexible_cpm/check_pair.py` at the repository root with a C++17 compiler.
This extracts the CPU short-range functions into a minimal double precision serial harness.
It checks the Gaussian correction against a central difference, changes the separation
without changing the neighbour list, crosses the real cutoff in both directions and changes the box.
A CUDA build and trajectory checks are separately required for device coverage.

For a bonded electrode without listed 1–4 pairs, compare three single points with identical
coordinates and zero electrode LJ epsilon **for the diagnostic only**.

1. No bonded exclusions (nrexcl 0).
2. Original bonded exclusions (e.g. CNT 3).
3. Original exclusions with GMX_CPM_RESTORE_EXCLUDED=1.

Compare forces on electrode atoms in 1 and 3, using 2 to quantify the removed point term.
Use the original LJ parameters for dynamics. Compare CPU, GPU nonbonded with CPU PME
and full GPU PME on identical snapshots. Use the same-step charge order on GPU.
Different trajectories will diverge, so use replica means for production comparisons.

The pair test also checks all nine direct virial components against strain
derivatives of the pair energy, with a periodic image and unequal widths.

Run the following from the repository root with a compiled binary. The CPU
test needs no CUDA device. The hybrid and CUDA tests need a compatible GPU.

```sh
python3 tests/flexible_cpm/check_slab.py /path/to/gmx --mode cpu
python3 tests/flexible_cpm/check_slab.py /path/to/gmx --mode hybrid
python3 tests/flexible_cpm/check_slab.py /path/to/gmx --mode cuda
python3 tests/paper2026/cpm_testsuite/test_3dc.py /path/to/gmx
python3 tests/paper2026/cpm_testsuite/test_3dc.py /path/to/gmx --gpu
```

The moving slab test compares the Gaussian correction enabled and disabled
for two short pairs in XYZ and XY with two walls. It reads the written TRR
forces and EDR Potential and Vir-XX, checking the energy/force relation,
virial sign and factor, action/reaction, and unchanged liquid forces.
The tiny time step isolates the correction at effectively fixed positions.
This does not test long-time dynamics or barostat stability.

### Triclinic geometry and energy-only reruns

Run the CPU test with an independent **GMX_GPU=OFF** build. Selecting CPU
kernels in a CUDA build does not exercise the same rerun energy flags.

```sh
python3 tests/flexible_cpm/check_triclinic.py /path/to/cpu/gmx --mode cpu
python3 tests/flexible_cpm/check_triclinic.py /path/to/cuda/gmx --mode hybrid
python3 tests/flexible_cpm/check_triclinic.py /path/to/cuda/gmx --mode cuda
```

These compare written MD and rerun energies, translation by one quarter of
the b vector with rewrapping, excluded-pair restoration, and dense versus
matrix-free charges. A four-frame rerun changes only the shear, moving an
electrode pair from outside the buffered neighbor list to 0.15 nm. The CUDA
test checks the first post-shear force. XYZ and XY walls use separate cells.
The pair harness additionally covers multiple translations involving c.
