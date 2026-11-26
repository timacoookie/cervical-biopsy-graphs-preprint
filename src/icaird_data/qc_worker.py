"""Run the fixed GrandQC checkpoint in its own Python environment."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version

import numpy as np


def read_exact(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise EOFError("GrandQC worker closed its data stream during a batch")
    return value


class QCClient:
    def __init__(self, process, versions):
        self.process = process
        self.versions = versions

    def infer_batch(self, contexts):
        n = len(contexts)
        self.process.stdin.write(struct.pack("<I", n))
        for image in contexts:
            if image.dtype != np.uint8 or image.shape != (512, 512, 3):
                raise ValueError("Invalid GrandQC RGB context")
            self.process.stdin.write(np.ascontiguousarray(image).data)
        self.process.stdin.flush()
        return [np.frombuffer(read_exact(self.process.stdout, 512 * 512), dtype=np.uint8)
                .reshape(512, 512) for _ in range(n)]


@contextmanager
def open_worker(python, weights):
    with subprocess.Popen([str(python), "-m", "icaird_data.qc_worker", str(weights)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            if read_exact(proc.stdout, 1) != b"R":
                raise RuntimeError("Unexpected GrandQC startup response")
            size, = struct.unpack("<I", read_exact(proc.stdout, 4))
            if not 0 < size < 4096:
                raise ValueError("Invalid GrandQC environment record")
            yield QCClient(proc, json.loads(read_exact(proc.stdout, size)))
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("GrandQC worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    args = parser.parse_args()
    # Preserve stdout as a binary protocol and send package messages to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        from .qc import GrandQCAdapter
        model = GrandQCAdapter({"weights": args.weights})
        packages = ("numpy", "torch", "torchvision", "timm", "segmentation-models-pytorch", "Pillow")
        versions = json.dumps({name: version(name) for name in packages}).encode()
        output.write(b"R" + struct.pack("<I", len(versions)) + versions)
        output.flush()
        stream = sys.stdin.buffer
        while header := stream.read(4):
            n, = struct.unpack("<I", header)
            if n < 1:
                raise ValueError("Empty GrandQC request")
            images = [np.frombuffer(read_exact(stream, 512 * 512 * 3), dtype=np.uint8)
                      .reshape(512, 512, 3) for _ in range(n)]
            for classes in model.infer_batch(images):
                output.write(np.ascontiguousarray(classes).data)
            output.flush()


if __name__ == "__main__":
    main()
