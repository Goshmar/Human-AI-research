"""Загрузка проверенных версий двух открытых наборов данных."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


def read_source(path: Path | None, url: str, digest: str) -> bytes:
    """Сверяем содержимое и для локального файла, и для загрузки из GitHub."""
    if path is None:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(
            f"Файл {path or url} отличается от проверенной версии. "
            "Сверьте источник и схему до изменения контрольной суммы."
        )
    return data
