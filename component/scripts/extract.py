"""Extract GEDI shots without the app, and copy them to and from a shot store:

    gedi-shots run --plots plots.csv --country LAO --direct-access
    gedi-shots push s3://bucket/gedi-shots
    gedi-shots pull s3://bucket/gedi-shots

(or `python -m component.scripts.extract` in place of `gedi-shots`)

`run` reads the same granules into the same caches as the app's Extract button given the same plots, region and
products, so shots extracted next to NASA's archive and pulled where the app runs need no extraction there.
"""
import argparse
import os
import sys
import time
from pathlib import Path

from component.parameter import SAMPLE_GRANULES, WORK_DIR
from component.scripts.shots import FIRST_DATE

PROGRESS_SECONDS = 30


def main(argv=None):
    arguments = _parser().parse_args(argv)
    shots_dir = Path(arguments.work_dir) / 'shots'
    if arguments.command == 'run':
        failed = extract(arguments)
        sys.exit(1 if failed else 0)
    from . import shot_store
    if arguments.command == 'push':
        copied = shot_store.push(shots_dir, arguments.store, arguments.anonymous)
    else:
        copied = shot_store.pull(arguments.store, shots_dir, arguments.anonymous)
    print(f'{copied} granule files copied')


def extract(arguments):
    """Plan and run the extraction, printing progress. Returns the failures by granule."""
    from . import pipeline, shots
    if arguments.direct_access:
        os.environ[shots.DIRECT_ACCESS_ENV] = '1'
    plots = pipeline.read_plots(arguments.plots, _columns(arguments))
    region = pipeline.read_region(arguments.country, arguments.region_file, arguments.admin1)
    products = [name for name, on in (('l2b', arguments.l2b), ('l4a', arguments.l4a)) if on]
    request = pipeline.GediRequest(
        plots=plots,
        region_bounds=tuple(region.bounds),
        shot_filter=shots.ShotFilter(from_date=arguments.from_date, to_date=arguments.to_date),
        read_l2b=arguments.l2b,
        read_l4a=arguments.l4a,
        sample_granules=arguments.sample_granules,
        workers=arguments.workers,
        near_dir=pipeline.near_plots_dir(arguments.work_dir, plots, products),
        sample_dir=pipeline.sample_dir(arguments.work_dir, region.bounds),
    )
    print(f'{len(plots)} plots; searching NASA\'s archive', flush=True)
    plan = pipeline.plan_extraction(request)
    print(f'{plan.near} granules near the plots, {plan.sampled} of the region\'s {plan.region} sampled; '
          f'{len(plan.tasks)} to read', flush=True)
    started = time.monotonic()
    reported = [started]

    def on_progress(done, total, failed):
        if time.monotonic() - reported[0] >= PROGRESS_SECONDS or done == total:
            reported[0] = time.monotonic()
            print(f'{done}/{total} granules, {len(failed)} failed, {(reported[0] - started) / 60:.1f} min', flush=True)

    _, failed = shots.run(plan.tasks, request.workers, on_progress)
    for name, error in failed.items():
        print(f'FAILED {name}: {error}', file=sys.stderr)
    print(f'Shots near the plots in {request.near_dir}\nSampled shots in {request.sample_dir}')
    return failed


def _columns(arguments):
    from . import pipeline
    guessed = pipeline.guess_columns(pipeline.read_columns(arguments.plots))
    columns = pipeline.PlotColumns(**{name: getattr(arguments, name) or getattr(guessed, name)
                                      for name in ('plot_id', 'longitude', 'latitude', 'year', 'value')},
                                   group=guessed.group)
    missing = [name for name in ('longitude', 'latitude', 'value') if not getattr(columns, name)]
    if missing:
        raise SystemExit(f'Name the plot table\'s {", ".join(missing)} column: --{" --".join(missing)}')
    return columns


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--work-dir', default=WORK_DIR, help='the app\'s work folder (default: %(default)s)')
    commands = parser.add_subparsers(dest='command', required=True)

    run = commands.add_parser('run', parents=[common],
                              help='read the granules near the plots and a sample of the region\'s')
    run.add_argument('--plots', required=True, help='CSV of field plots, as loaded in the app')
    for name in ('plot_id', 'longitude', 'latitude', 'year', 'value'):
        run.add_argument(f'--{name.replace("_", "-")}', dest=name, help=f'its {name} column, if not guessed')
    region = run.add_mutually_exclusive_group(required=True)
    region.add_argument('--country', help='alpha-3 code of the country chosen in the app, e.g. LAO')
    run.add_argument('--admin1', help='ISO 3166-2 code of the first-level unit chosen in the app, e.g. LA-VI')
    region.add_argument('--region-file', help='vector file of the region, as chosen in the app')
    run.add_argument('--l2b', action=argparse.BooleanOptionalAction, default=False, help='read L2B fields')
    run.add_argument('--l4a', action=argparse.BooleanOptionalAction, default=True, help='read L4A fields')
    run.add_argument('--sample-granules', type=int, default=SAMPLE_GRANULES)
    run.add_argument('--from-date', default=FIRST_DATE, help='first date searched (default: %(default)s)')
    run.add_argument('--to-date', help='date the search ends before (default: the latest)')
    run.add_argument('--workers', type=int, default=16)
    run.add_argument('--direct-access', action='store_true',
                     help='read from NASA\'s S3 buckets, possible only in AWS us-west-2')

    for name, description in (('push', 'copy the cached shots to the store'),
                              ('pull', 'copy the store\'s shots to the cache')):
        command = commands.add_parser(name, parents=[common], help=description)
        command.add_argument('store', help='s3://bucket/prefix, or another fsspec URL')
        command.add_argument('--anonymous', action='store_true', help='use a public bucket without credentials')
    return parser


if __name__ == '__main__':
    main()
