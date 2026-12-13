"""Small restartable jobs. Completed outputs are mirrored on Google Drive."""

import gc
import hashlib
import json
import logging
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def replace_text(path, text):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def logger_for(folder):
    log = logging.getLogger("avito.experiments")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)
    for handler in [
        logging.StreamHandler(),
        logging.FileHandler(folder / "run.log", encoding="utf-8"),
    ]:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(handler)
    return log


class Checkpoints:
    """Маркер записываем последним. Файл без него не считается завершённым."""

    def __init__(self, drive, local):
        self.drive, self.local = Path(drive), Path(local)
        for folder in (self.drive, self.local):
            folder.mkdir(parents=True, exist_ok=True)
        self.log = logger_for(self.drive)
        self.checked = set()

    def ready(self, name):
        return self.restore(name, self.drive)

    def restore(self, name, source):
        """Сверяем локальную копию с контрольной суммой в исходной папке."""
        local = self.local / name
        if name in self.checked and local.exists():
            return True
        remote = source / name
        marker = source / (name + ".sha256")
        if not marker.exists() or not remote.exists():
            return False
        expected = marker.read_text().strip()
        if not local.exists() or digest(local) != expected:
            temp = self.local / (name + ".part")
            shutil.copyfile(remote, temp)
            if digest(temp) != expected:
                self.log.warning("Контрольная сумма %s не совпала. Пересчитываю.", name)
                return False
            os.replace(temp, local)
        self.checked.add(name)
        return True

    @contextmanager
    def output(self, name):
        start = time.monotonic()
        self.log.info("Начинаю %s", name)
        temp = self.local / (name + ".part")
        try:
            yield temp
            checksum = digest(temp)
            remote = self.drive / (name + ".part")
            shutil.copyfile(temp, remote)
            os.replace(remote, self.drive / name)
            replace_text(self.drive / (name + ".sha256"), checksum)
            os.replace(temp, self.local / name)
            self.checked.add(name)
        except BaseException:
            self.log.exception("Прерван этап %s. Повторите запуск.", name)
            raise
        self.log.info("Готово %s за %.1f с", name, time.monotonic() - start)

    def save_table(self, name, table):
        with self.output(name) as path:
            table.to_csv(path, index=False)

    def save_json(self, name, obj):
        with self.output(name) as path:
            path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))

    def arrays(self, name, make):
        if self.ready(name):
            self.log.info("Уже есть %s", name)
            return
        with self.output(name) as path:
            values = make()
            with path.open("wb") as stream:
                np.savez_compressed(stream, **values)
        del values
        gc.collect()


def feature_array(table, keep):
    return dict(
        columns=np.array(table.columns, dtype=str),
        values=table.loc[keep].to_numpy(dtype=np.float32),
    )


def read_block(path):
    with np.load(path, allow_pickle=False) as data:
        return pd.DataFrame(data["values"], columns=data["columns"])
