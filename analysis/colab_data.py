"""Fetch only the three challenge files from a mounted directory or a shared Drive folder."""

import os
import shutil
from pathlib import Path

from avito_rank.checkpoints import digest

CHECKSUMS = {
    "train.csv.gz": "fa744dbefb700509a3905f1f2f768541f71368846681ffa4083a590fe2b467d8",
    "test.csv.gz": "77a09b9b08742985b896bce4761c7845cccf97dcf5a61f43bca470c36cefde48",
    "sample_submission.csv": "37291996208cacd7c8b7f8f09b74b565c734730b31c10931d0a616ca73adda38",
}


def open_shared_folder(folder_id):
    import google.auth
    from google.colab import auth
    from googleapiclient.discovery import build

    auth.authenticate_user()
    credentials, _ = google.auth.default()
    drive_api = build("drive", "v3", credentials=credentials, cache_discovery=False)
    response = (
        drive_api.files()
        .list(
            q=f"'{folder_id}' in parents and trashed = false",
            fields="files(id,name)",
            pageSize=1000,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    file_ids = {f["name"]: f["id"] for f in response["files"] if f["name"] in CHECKSUMS}
    return drive_api, file_ids


def copy_inputs(destination, folder_id, directory, log):
    destination.mkdir(parents=True, exist_ok=True)
    source = (
        Path(directory) if directory else Path("/content/drive/.shortcut-targets-by-id") / folder_id
    )
    api = None
    for name, checksum in CHECKSUMS.items():
        local = destination / name
        if local.exists() and digest(local) == checksum:
            log.info("Исходный файл уже проверен (%s)", name)
            continue
        temp = local.with_suffix(local.suffix + ".part")
        if (source / name).is_file():
            log.info("Копирую %s из папки Drive", name)
            shutil.copyfile(source / name, temp)
        elif directory:
            raise FileNotFoundError(f"В папке {directory} не найден {name}. Проверьте DATA_DIR.")
        else:
            from googleapiclient.http import MediaIoBaseDownload

            if api is None:
                log.info("Открываю исходную папку по ссылке. Подтвердите доступ к Диску в Colab.")
                api, ids = open_shared_folder(folder_id)
            if name not in ids:
                raise FileNotFoundError(
                    f"В общей папке не видно {name}. Укажите в DATA_DIR путь к папке на Моем диске."
                )
            request = api.files().get_media(fileId=ids[name], supportsAllDrives=True)
            with temp.open("wb") as stream:
                loader = MediaIoBaseDownload(stream, request, chunksize=32 * 1024**2)
                done = False
                while not done:
                    progress, done = loader.next_chunk(num_retries=4)
                    log.info("%s, %.0f%%", name, 100 * progress.progress())
        if digest(temp) != checksum:
            raise ValueError(
                f"{name} отличается от исходного файла. Нужен оригинал без перепаковки."
            )
        os.replace(temp, local)
        log.info("SHA-256 совпал для %s", name)
    return destination
