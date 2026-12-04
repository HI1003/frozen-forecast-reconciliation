"""Measure deployment wall time on already-scored frozen forecast inputs."""

import platform
import statistics
import time

import torch
from threadpoolctl import threadpool_limits


def timing_device(device):
    dev = torch.device(device)
    hardware = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else (platform.processor() or 'CPU')
    return str(dev), hardware


def verify_timing(row, unit, device):
    if (row['unit'] != unit or (row['device'], row['hardware']) != timing_device(device)
            or (row['warmups'], row['repeats'], row['batch_size'], row['threads']) != (3, 7, 128, 1)):
        raise ValueError('Completed timing uses a different unit, hardware, or protocol')


def time_passes(predict, raw, device):
    """Time seven full passes after three full warm-up passes."""
    if len(raw) == 0:
        raise ValueError('Timing requires at least one forecast origin')

    def full_pass():
        for start in range(0, len(raw), 128):
            predict(raw[start:start+128])

    dev = torch.device(device)
    cuda = dev.type == 'cuda'
    before = torch.get_num_threads()
    elapsed = []
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for _ in range(3):
                full_pass()
            for _ in range(7):
                if cuda:
                    torch.cuda.synchronize(dev)
                start = time.perf_counter()
                full_pass()
                if cuda:
                    torch.cuda.synchronize(dev)
                elapsed.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(before)
    label, hardware = timing_device(dev)
    return dict(device=label, hardware=hardware,
                warmups=3, repeats=7, batch_size=128, threads=1, seconds=elapsed,
                origins=len(raw), median_ms_per_origin=1000*statistics.median(elapsed)/len(raw))
