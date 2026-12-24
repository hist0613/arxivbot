"""상태 파일을 안전하게 덮어쓴다.

그냥 열어서 덮어쓰면 쓰는 도중 PC가 꺼졌을 때 파일이 통째로 날아간다(2026-12-24
블루스크린 때 게시 이력이 전부 0으로 채워져 리스너가 기동하지 못했다). 임시 파일에
다 쓰고 디스크까지 내려보낸 뒤 바꿔치기하면, 언제 꺼져도 이전 것이나 새것이 남는다.
"""
import os
import time
from contextlib import contextmanager

REPLACE_ATTEMPTS = 10
REPLACE_WAIT_SEC = 0.5


@contextmanager
def atomic_write(path, mode="w"):
    path = os.fspath(path)
    # 배치와 리스너가 같은 파일을 동시에 쓸 수 있어 프로세스마다 이름을 달리한다.
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, mode, encoding=None if "b" in mode else "utf-8") as fp:
            yield fp
            fp.flush()
            os.fsync(fp.fileno())
        _replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _replace(tmp, path):
    # Windows에서는 Dropbox나 다른 프로세스가 파일을 읽는 동안 교체가 거부된다.
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_WAIT_SEC)
