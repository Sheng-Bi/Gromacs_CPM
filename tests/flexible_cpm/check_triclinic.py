"""Exercise triclinic CPM and compare MD and rerun energies on the same snapshots."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from check_slab import slab


def energy(gmx, d, prefix):
    subprocess.run([gmx, 'energy', '-f', prefix+'.edr', '-o', 'e.xvg', '-xvg', 'none'],
                   input='Potential\nCoul.-recip.\n0\n', cwd=d, text=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return list(map(float, (d/'e.xvg').read_text().splitlines()[-1].split()[1:]))


def system(d, solver, inside, zfac, excluded, tilt):
    d.mkdir()
    # The two configurations differ by a grid-aligned translation and wrapping b.
    y = .075 + (.75 if inside else 0.)
    x2, y2 = (.7, y-.15) if inside else (1.7, y+2.85)
    slab.SITES = [(.7, y, 2.), (x2, y2, 2.), (.7, y, 6.), (x2, y2, 6.),
                  (.7, y, 2.31), (.70, y, 5.66)]
    if inside:
        slab.SITES = [(x + .25, y, z) for x, y, z in slab.SITES]
    slab.inputs(d, zfac, 1, solver, [0.]*4+[1.]*2, 0.)
    (d/'potential_control.dat').write_text('Q2 = -1.0\n-1.0\n')
    mdp = d/'run.mdp'
    # Resolve the short electrode pair when comparing mesh PME to explicit Ewald.
    mdp.write_text(mdp.read_text().replace('nx = 32', 'nx = 48').replace('ny = 32', 'ny = 48')
                   .replace(f'nz = {64*zfac}', f'nz = {128*zfac}'))
    if solver == 2:
        mdp.write_text(''.join(l for l in mdp.read_text().splitlines(True) if not l.startswith('freeze')))
    gro = d/'slab.gro'
    bx, cx, cy = tilt
    gro.write_text(gro.read_text().replace('3 3 8\n', f'3 3 8 0 0 {bx} 0 {cx} {cy}\n'))
    # Only for this diagnostic, suppress electrode LJ so that nrexcl=0
    # is an independent point-Coulomb reference for restored exclusions.
    (d/'topol.top').write_text(f"""[ defaults ]
1 2 no 1 1
[ atomtypes ]
Cu 63 0 A 0.2 0
Na 23 0 A 0.2 0.01
[ moleculetype ]
pair {int(excluded)}
[ atoms ]
1 Cu 1 Cu Cu 1 0
2 Cu 2 Cu Cu 2 0
[ bonds ]
1 2 5
[ moleculetype ]
ion 0
[ atoms ]
1 Na 1 Na Na 1 1
[ system ]
slab
[ molecules ]
pair 2
ion 2
""")


def simulate(args, d, solver=2, inside=False, zfac=1, excluded=False, disable=False):
    system(d, solver, inside, zfac, excluded, (1., -.375, .5) if zfac == 1 else (1., 0., 0.))
    env = dict(os.environ, GMX_CPM_FORCE_AFTER_SOLVE='1', GMX_CPM_PER_ATOM_CHARGES='1',
               GMX_CPM_RESTORE_EXCLUDED=str(int(excluded)), OMP_NUM_THREADS='2')
    env.pop('GMX_CPM_NO_SR_FORCE', None)
    if disable:
        env['GMX_CPM_NO_SR_FORCE'] = '1'
    gmx = args.gmx
    slab.run(d, [gmx, 'grompp', '-f', 'run.mdp', '-c', 'slab.gro', '-p', 'topol.top',
                 '-o', 'run.tpr', '-maxwarn', '4'], env)
    run = [gmx, 'mdrun', '-s', 'run.tpr', '-ntmpi', '1', '-ntomp', '2', '-pin', 'off',
           '-nb', 'cpu' if args.mode == 'cpu' else 'gpu', '-pme', 'gpu' if args.mode == 'cuda' else 'cpu']
    slab.run(d, run+['-deffnm', 'md'], env)
    q = [float(l.split()[2]) for l in (d/'per_atom_charges.dat').read_text().splitlines()
         if l and not l.startswith('#')][-4:]
    with (d/'md.trr').open('rb') as stream:
        while header := stream.read(76):
            fields = struct.unpack('>13i', header[24:])
            size = fields[9] // 18
            stream.seek(2 * size + sum(fields[:9]), 1)
            forces = struct.unpack('>18f' if size == 4 else '>18d', stream.read(fields[9]))
    u = energy(gmx, d, 'md')
    if solver == 2 and not (inside or excluded or disable):
        slab.run(d, run+['-deffnm', 'replay', '-rerun', 'md.trr'], env)
        replay = energy(gmx, d, 'replay')
        print('MD / rerun', u, replay, flush=True)
        slab.check(u, replay, .005, 'rerun energy')
        if zfac == 1:
            solved = shear(d, run, env, forces)
            slab.check(q, solved, 3e-5, 'post-shear charges')
    return q, forces, u


def shear(d, run, env, ref):
    # Change b_x alone: the first box excludes the close pair from the
    # buffered list. The next box must rebuild it at unchanged coordinates.
    with (d/'frames.trr').open('r+b') as stream:
        for bx in (-.5, 1., 1., 1.):
            stream.seek(84, 1)
            stream.write(struct.pack('>9f', 3, 0, 0, bx, 3, 0, -.375, .5, 8))
            stream.seek(72, 1)
    slab.run(d, run+['-deffnm', 'shear', '-rerun', 'frames.trr'], env)
    frames = []
    with (d/'shear.trr').open('rb') as stream:
        while header := stream.read(76):
            fields = struct.unpack('>13i', header[24:])
            size = fields[9] // 18
            stream.seek(2 * size + sum(fields[:9]), 1)
            frames.append(struct.unpack('>18f' if size == 4 else '>18d', stream.read(fields[9])))
    if len(frames) != 4 or abs(frames[0][1]-ref[1]) < 100:
        raise AssertionError('Shear did not move the pair inside the cutoff')
    # The CPU predictor uses charge history. Check solved charges as well
    # as the immediate force response on force-after-solve CUDA.
    rows = [float(l.split()[2]) for l in (d/'per_atom_charges.dat').read_text().splitlines()
            if l and not l.startswith('#')]
    if '-nb' in run and run[run.index('-nb')+1] == 'gpu':
        slab.check(frames[1], ref, .02, 'first post-shear force')
    return rows[-4:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gmx', type=lambda p: str(Path(p).resolve()))
    parser.add_argument('--mode', choices=['cpu','hybrid','cuda'], default='cpu')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for z in (1, 2):
            root = Path(tmp)/str(z)
            root.mkdir()
            q, f, u = simulate(args, root/'edge', zfac=z)
            for name, opt in [('inside', dict(inside=True)), ('restore', dict(excluded=True))]:
                q2, f2, u2 = simulate(args, root/name, zfac=z, **opt)
                print(name, 'errors', max(abs(a-b) for a,b in zip(q,q2)),
                      max(abs(a-b) for a,b in zip(f,f2)), u2[1]-u[1], flush=True)
                slab.check(q, q2, 3e-5, name+' charges')
                slab.check(f, f2, .02, name+' forces')
                slab.check(u[1:], u2[1:], .005, name+' potential')
            _, off, _ = simulate(args, root/'off', zfac=z, disable=True)
            slab.check([f[1]-off[1]], [-49.18], .1, 'Gaussian correction')
            dense, _, _ = simulate(args, root/'dense', solver=0, zfac=z)
            print('dense error',max(abs(a-b) for a,b in zip(q,dense)),flush=True)
            slab.check(q, dense, 3e-5, 'dense vs matrix-free')
            print(f'PASS {args.mode} zfac={z}', flush=True)


if __name__ == '__main__':
    main()
