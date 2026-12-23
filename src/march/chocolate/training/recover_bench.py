"""Compare frozen recovery candidates under the previous 10M-byte protocol."""
import hashlib


from march.chocolate.training.paths import checkpoint


def load(name, digest):
    raw = checkpoint(name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    return raw


def stats(values):
    n,h,top5,loss = values
    return dict(n=int(n),correct=int(h),accuracy=float(h/n),
                top5=float(top5/n),bits=float(loss/n))
