"""Peak resident memory of this process, in bytes."""
import resource
import sys


def rss_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
