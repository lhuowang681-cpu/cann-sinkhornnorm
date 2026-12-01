#!/usr/bin/env python3
"""NPU 主机上的设备锁；完整任务持锁，所有客户端共用 /tmp 路径。"""
import argparse
import json
import os
import socket
import time
from contextlib import contextmanager


def lock_path(device):
    return f"/tmp/cann-npu-{device}.lock"


@contextmanager
def device_lock(device, purpose):
    import fcntl

    # devbox exec -> h.py 是同一任务，沿用已继承的锁描述符。
    if os.environ.get("CANN_NPU_LOCK_DEVICE") == str(device):
        yield int(os.environ["CANN_NPU_LOCK_FD"])
        return

    previous_umask = os.umask(0)
    try:
        # Linux protected_regular may reject O_CREAT on another user's existing
        # world-writable /tmp lock. Open it without O_CREAT; only create a new
        # inode exclusively when it does not yet exist. Never replace the lock.
        try:
            descriptor = os.open(lock_path(device), os.O_RDWR)
        except FileNotFoundError:
            try:
                descriptor = os.open(lock_path(device), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
            except FileExistsError:
                descriptor = os.open(lock_path(device), os.O_RDWR)
    finally:
        os.umask(previous_umask)
    with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"NPU_LOCK_WAIT device={device} holder={handle.read().strip()}", flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        owner = {"host": socket.gethostname(), "device": device,
                 "pid": os.getpid(), "uid": os.getuid(),
                 "purpose": purpose, "started_at": time.time()}
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(owner, ensure_ascii=False) + "\n")
        handle.flush()
        os.set_inheritable(descriptor, True)
        os.environ["CANN_NPU_LOCK_DEVICE"] = str(device)
        os.environ["CANN_NPU_LOCK_FD"] = str(descriptor)
        print(f"NPU_LOCK_ACQUIRED device={device} pid={owner['pid']} purpose={purpose}", flush=True)
        try:
            yield descriptor
        finally:
            os.environ.pop("CANN_NPU_LOCK_DEVICE")
            os.environ.pop("CANN_NPU_LOCK_FD")
            fcntl.flock(handle, fcntl.LOCK_UN)
            print(f"NPU_LOCK_RELEASED device={device} pid={owner['pid']}", flush=True)


def status(device):
    import fcntl

    path = lock_path(device)
    if not os.path.exists(path):
        print(f"NPU_LOCK_STATE device={device} free")
        return
    with open(path, "r+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"NPU_LOCK_STATE device={device} busy holder={handle.read().strip()}")
        else:
            print(f"NPU_LOCK_STATE device={device} free")
            fcntl.flock(handle, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--purpose", default="exec")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.status:
        status(args.device)
        return 0
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required")
    with device_lock(args.device, args.purpose):
        os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    raise SystemExit(main())

