"""Compare Gaussian pair corrections in TRR and EDR on a mobile six-site slab."""
import argparse
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'paper2026/cpm_testsuite'))
import test_3dc as slab


def simulate(directory, gmx, mode, zfac, enabled):
    directory.mkdir()
    # Two close pairs parallel to x, no cross-pair inside the real cutoff.
    slab.SITES = [(.70, 1., 2.), (.85, 1., 2.), (.70, 1., 6.), (.85, 1., 6.),
                  (.70, 1., 2.31), (.85, 1., 5.66)]
    slab.inputs(directory, zfac, 1, 2, [0.] * 4 + [1.] * 2, 0.)
    (directory / 'potential_control.dat').write_text('Q2 = -1.0\n-1.0\n')
    mdp = directory / 'run.mdp'
    mdp.write_text(''.join(line for line in mdp.read_text().splitlines(True)
                           if not line.startswith('freeze')))
    env = dict(os.environ, GMX_CPM_FORCE_AFTER_SOLVE='1', OMP_NUM_THREADS='2')
    env.pop('GMX_CPM_NO_SR_FORCE', None)
    if not enabled:
        env['GMX_CPM_NO_SR_FORCE'] = '1'
    slab.run(directory, [gmx, 'grompp', '-f', 'run.mdp', '-c', 'slab.gro',
                         '-p', 'topol.top', '-o', 'run.tpr', '-maxwarn', '4'], env)
    slab.run(directory, [gmx, 'mdrun', '-s', 'run.tpr', '-ntmpi', '1', '-ntomp', '2',
                         '-nb', 'cpu' if mode == 'cpu' else 'gpu',
                         '-pme', 'gpu' if mode == 'cuda' else 'cpu',
                         '-pin', 'off', '-deffnm', 'md'], env)
    subprocess.run([gmx, 'energy', '-f', 'md.edr', '-o', 'energy.xvg', '-xvg', 'none'],
                   input='Potential\nVir-XX\n0\n', text=True, cwd=directory, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    time, energy, virial = map(float, (directory / 'energy.xvg').read_text().splitlines()[-1].split())
    with (directory / 'md.trr').open('rb') as stream:
        while header := stream.read(76):
            fields = struct.unpack('>13i', header[24:])
            size = fields[9] // 18
            stream.seek(2 * size + sum(fields[:9]), 1)
            forces = struct.unpack('>18f' if size == 4 else '>18d', stream.read(fields[9]))
    return forces, energy, virial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gmx', type=lambda path: str(Path(path).resolve()))
    parser.add_argument('--mode', choices=['cpu', 'hybrid', 'cuda'], default='cpu')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for zfac in (1, 2):
            root = Path(tmp) / str(zfac)
            root.mkdir()
            f, u, v = simulate(root / 'on', args.gmx, args.mode, zfac, True)
            off, u0, v0 = simulate(root / 'off', args.gmx, args.mode, zfac, False)
            df = [a - b for a, b in zip(f, off)]
            # The 1e-6 ps step leaves the geometry unchanged to output precision.
            r = .15
            eta = 19.79 / math.sqrt(2.)
            erfc = math.erfc(eta * r)
            derivative = erfc / r**2 + 2 * eta * math.exp(-(eta*r)**2) / (math.sqrt(math.pi)*r)
            force = df[0] + df[6]
            if not 90 < force < 110:
                raise AssertionError(f'Unexpected pair force sum {force}')
            expected = [-force * erfc / (r * derivative), .5 * r * force]
            slab.check([u-u0, v-v0], expected, .002, args.mode)
            slab.check(df, [df[0], 0, 0, -df[0], 0, 0, df[6], 0, 0, -df[6]] + [0]*8,
                       .003, 'pair antisymmetry and liquid forces')
            print(f'PASS {args.mode} zfac={zfac} dU={u-u0:.6f} dVirXX={v-v0:.6f}', flush=True)


if __name__ == '__main__':
    main()
