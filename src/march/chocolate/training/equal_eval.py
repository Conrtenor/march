"""One locked test pass. No training or parameter selection on held-out labels."""

from pathlib import Path


from march.chocolate.training.equal_data import WIDTH, PACK


def file_counts(manifest):
    import sysconfig
    root = Path(sysconfig.get_path('stdlib'))
    return [(name,(root.joinpath(name).stat().st_size-WIDTH)//PACK)
            for name in manifest['test']['files']]


