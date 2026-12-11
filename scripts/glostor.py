"""GloSTOR command line. <out> is one run folder; every step skips work already on disk, so a stopped run resumes.

  python scripts/glostor.py mask     <out> <case>     1  corroborated tissue masking (CPU)
  python scripts/glostor.py predict  <out> <case>     2a glomerulus probability maps (GPU; needs mask)
  python scripts/glostor.py register <out> <case>     3  register every section pair (GPU)
  python scripts/glostor.py case     <out> <case>     2b outlines + 4a links (CPU; needs predict and register)
  python scripts/glostor.py cohort   <out>            4b stacks, tracks, orders over all finished cases (CPU)
  python scripts/glostor.py stacks   <out> <case>     5  3D stacks of one case (CPU; needs cohort)
  python scripts/glostor.py all      <out> [case ...] every step in turn on this machine (GPU needed)
  python scripts/glostor.py list                      cases in the slide manifest
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glostor.data import cases, log  # noqa: E402


def case_step(out, case):
    from glostor.outlines import outlines_case
    from glostor.links import links_case
    links_case(out, case, outlines_case(out, case))
    open(os.path.join(out, 'cases', case, 'DONE'), 'w').write(time.ctime() + '\n')
    log(case, 'outlines and links done')


def run_step(cmd, out, case=None):
    if cmd == 'mask':
        from glostor.masking.run import mask_case
        mask_case(out, case)
    elif cmd == 'predict':
        from glostor.segment import predict_case
        predict_case(out, case)
    elif cmd == 'register':
        from glostor.register import register_case
        register_case(out, case)
    elif cmd == 'case':
        case_step(out, case)
    elif cmd == 'cohort':
        from glostor.cohort import run_cohort
        run_cohort(out)
    elif cmd == 'stacks':
        from glostor.frame3d import stack_outputs
        stack_outputs(out, case)
    else:
        sys.exit(f'unknown command {cmd!r}\n{__doc__}')


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return
    if argv[0] == 'list':
        print(' '.join(cases()))
        return
    cmd, out = argv[0], os.path.abspath(argv[1])
    os.makedirs(os.path.join(out, 'cases'), exist_ok=True)
    if cmd != 'all':
        run_step(cmd, out, argv[2] if len(argv) > 2 else None)
        return
    selected = argv[2:] or cases()
    for c in selected:
        for step in ('mask', 'predict', 'register', 'case'):
            run_step(step, out, c)
    run_step('cohort', out)
    for c in selected:
        run_step('stacks', out, c)


if __name__ == '__main__':
    main(sys.argv[1:])
