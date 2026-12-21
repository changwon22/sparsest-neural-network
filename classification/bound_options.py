"""Coefficient bound options shared by the classification and batch drivers."""


def add_bound_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--globalbounds', action='store_true',
                       help='compute bounds preserving minimum sparsity on this sample. '
                            'Overrides manual bounds and retries')
    group.add_argument('--refinedbounds', action='store_true',
                       help='use opposite-label interpolation bounds for one attempt, '
                            'overriding manual bounds and retries. Heuristic for mixed '
                            'labels when K is below the number of distinct training inputs')


def bound_mode(args):
    if args.globalbounds:
        return 'global'
    if args.refinedbounds:
        return 'refined'
    return None


def bound_flags(mode, w_bound, b_bound):
    """Forward the selected option to the next driver."""
    if mode:
        return [f'--{mode}bounds']
    return ['--w_bound', str(w_bound), '--b_bound', str(b_bound)]


def bound_tag(tag, mode):
    """Keep resumed experiments separate across bound choices."""
    if not mode:
        return tag
    return f'{tag}_{mode.upper()}' if tag else mode.upper()
