"""Run 3DC regressions on a six-site slab. Usage: python3 test_3dc.py /path/to/gmx [--gpu]."""
import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

SITES = [(0.70, 1.00, 2.00), (1.30, 1.00, 2.12),
         (0.70, 1.00, 6.00), (1.30, 1.00, 5.88),
         (1.20, 1.30, 3.30), (0.70, 0.60, 4.90)]
BOX = (3., 3., 8.)


def run(directory, command, env=None):
    result = subprocess.run(command, cwd=directory, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{result.stdout}")


def inputs(directory, zfac, epsilon, solver, charges, shift):
    points = [(x, y, z + shift) for x, y, z in SITES]
    atoms = ["Cu"] * 4 + ["Na"] * 2
    directory.joinpath("slab.gro").write_text(
        "corrugated slab\n6\n" + "".join(
            f"{i:5d}{a:5s}{a:>5s}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
            for i, (a, (x, y, z)) in enumerate(zip(atoms, points), 1)) + "3 3 8\n")
    directory.joinpath("topol.top").write_text(
        "[ defaults ]\n1 2 no 1 1\n[ atomtypes ]\nCu 63 0 A 0.2 0.01\nNa 23 0 A 0.2 0.01\n"
        + "".join(f"[ moleculetype ]\nM{i} 1\n[ atoms ]\n1 {a} 1 {a} {a} 1 {q:.10f}\n"
                  for i, (a, q) in enumerate(zip(atoms, charges)))
        + "[ system ]\nslab\n[ molecules ]\n" + "".join(f"M{i} 1\n" for i in range(6)))
    mdp = f"""integrator = md
dt = 0.000001
nsteps = 1
nstenergy = 1
nstlog = 1
nstfout = 1
nstxout = 1
comm-mode = None
cutoff-scheme = Verlet
nstlist = 10
rlist = 1.0
rvdw = 0.9
rcoulomb = 0.9
verlet-buffer-tolerance = -1
coulombtype = PME
ewald-geometry = 3dc
epsilon-r = {epsilon}
fourier-nx = 32
fourier-ny = 32
fourier-nz = {64*zfac}
ewald-rtol = 1e-6
freezegrps = Cu
freezedim = Y Y Y
"""
    if zfac != 1:
        mdp += f"pbc = xy\nnwall = 2\nwall-type = 12-6\nwall-atomtype = Cu Cu\nwall-ewald-zfac = {zfac}\n"
    if solver is not None:
        mdp += f"userint1 = 4\nuserint2 = {solver}\nuserint4 = 1\nuserreal1 = 19.79\nuserreal2 = -1\n"
    directory.joinpath("run.mdp").write_text(mdp)
    # Positions-only single-precision GROMACS TRR, four identical snapshots.
    with directory.joinpath("frames.trr").open("wb") as stream:
        for step in range(4):
            stream.write(struct.pack(">3i", 1993, 13, 12) + b"GMX_trn_file")
            stream.write(struct.pack(">13i2f", 0, 0, 36, 0, 0, 0, 0, 72, 0, 0, 6,
                                     step, 0, step * 1e-6, 0))
            stream.write(struct.pack(">9f", BOX[0], 0, 0, 0, BOX[1], 0, 0, 0, BOX[2]))
            stream.write(b"".join(struct.pack(">3f", *xyz) for xyz in points))


def liquid_forces(path):
    frames = []
    with path.open("rb") as stream:
        while header := stream.read(76):
            fields = struct.unpack(">13i", header[24:])
            precision = fields[9] // (6 * 3)
            if precision not in (4, 8):
                raise ValueError(f"Invalid force precision in {path}")
            stream.seek(2 * precision + sum(fields[:9]), 1)
            fmt = ">18f" if precision == 4 else ">18d"
            frames.append(struct.unpack(fmt, stream.read(fields[9]))[-6:])
    if len(frames) != 4:
        raise ValueError(f"Expected four force frames in {path}")
    return frames


def simulate(root, name, args, zfac, epsilon, solver, charges, shift, q2, tf):
    directory = root / name
    directory.mkdir()
    inputs(directory, zfac, epsilon, solver, charges, shift)
    (directory / "potential_control.dat").write_text(f"Q2 = {q2}\n-1.0\n")
    if tf and solver is not None:
        (directory / "electrode_tf.dat").write_text("0.04 0.012\n")
    run(directory, [args.gmx, "grompp", "-f", "run.mdp", "-c", "slab.gro", "-p", "topol.top",
                    "-o", "run.tpr", "-maxwarn", "4"])
    backend = "gpu" if args.gpu else "cpu"
    command = [args.gmx, "mdrun", "-s", "run.tpr", "-ntmpi", "1", "-ntomp", "1",
               "-nb", backend, "-pme", backend, "-pin", "off"]
    env = dict(os.environ, GMX_CPM_PER_ATOM_CHARGES="1", GMX_CPM_FORCE_AFTER_SOLVE="1")
    if solver is not None:
        run(directory, command + ["-deffnm", "step"], env)
        rows = [line.split() for line in (directory / "per_atom_charges.dat").read_text().splitlines()
                if line and not line.startswith("#")]
        solved = [float(row[2]) for row in rows[-4:]]
        check(solved[:2], [-1.0], 2e-5, name + " Q1", total=True)
        check(solved[2:], [q2], 2e-5, name + " Q2", total=True)
    else:
        solved = charges[:4]
    run(directory, command + ["-deffnm", "static", "-rerun", "frames.trr"], env)
    return solved, liquid_forces(directory / "static.trr")


def check(actual, expected, tolerance, label, total=False):
    actual = [sum(actual)] if total else actual
    if len(actual) != len(expected) or not all(math.isfinite(x) for x in [*actual, *expected]):
        raise AssertionError(f"{label}: invalid data: {actual} vs {expected}")
    largest = max(abs(a - b) for a, b in zip(actual, expected))
    if largest > tolerance:
        raise AssertionError(f"{label}: max difference {largest:.6g} exceeds {tolerance}")
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gmx", type=lambda path: str(Path(shutil.which(path) or path).resolve()))
    parser.add_argument("--gpu", action="store_true", help="request GPU NB and PME, check the first force")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for zfac, epsilon, q2, tf in [(1, 1, -1., False), (2, 2, -1., True), (3, 2, 0., False)]:
            tag = f"zfac{zfac}-eps{epsilon}-q2{q2:g}"
            reference = None
            for solver in (0, 2):
                for shift in (0., 0.5):
                    name = f"{tag}-solver{solver}-shift{shift}"
                    q, force = simulate(root, name, args, zfac, epsilon, solver, [0.]*4+[1.]*2,
                                        shift, q2, tf)
                    # Rebuild the topology with solved site charges. Native PME then provides
                    # an independent force reference, including the genuinely charged slab term.
                    _, native = simulate(root, name+"-native", args, zfac, epsilon, None, q+[1.]*2,
                                         shift, q2, False)
                    error = check(force[-1], native[-1], 0.008, name+" native liquid forces")
                    if args.gpu:
                        check(force[0], native[0], 0.008, name+" first-force snapshot")
                    if reference is None:
                        reference = q
                    check(q, reference, 3e-5, name+" translated/dense/matrix-free charges")
                    print(f"PASS {name} max liquid force error {error:.6g}", flush=True)


if __name__ == "__main__":
    main()
