"""
Metni sese dönüştürme yardımcıları.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from gtts import gTTS
from playsound import PlaysoundException, playsound

logger = logging.getLogger(__name__)


def _normalize_playback_path(file_path: Path) -> str:
    """playsound uyumluluğu için mutlak yol döndür."""
    resolved = file_path.resolve()
    if os.name == "nt":
        return str(resolved)  # Windows mci geri bölü çizgiyi bekliyor
    return resolved.as_posix()


def _fallback_play_with_powershell(file_path: Path) -> None:
    """
    playsound başarısız olduğunda Windows MediaPlayer üzerinden çalmayı dene.
    """
    if os.name != "nt":
        raise PlaysoundException("playsound başarısız oldu ve Windows fallback mevcut değil.")

    file_uri = file_path.resolve().as_uri()
    script = (
        "[System.Threading.Thread]::CurrentThread.ApartmentState = 'STA';"
        "Add-Type -AssemblyName presentationcore;"
        "$player = New-Object System.Windows.Media.MediaPlayer;"
        "$player.Open([Uri]::new('{uri}'));"
        "$player.Volume = 1.0;"
        "$player.Play();"
        "while (-not $player.NaturalDuration.HasTimeSpan) {{ Start-Sleep -Milliseconds 100 }};"
        "$duration = [int]$player.NaturalDuration.TimeSpan.TotalMilliseconds;"
        "Start-Sleep -Milliseconds $duration;"
        "$player.Close();"
    ).format(uri=file_uri.replace("'", "''"))

    logger.debug("Powershell fallback devreye giriyor.")
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-Command",
            script,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        logger.error("Powershell fallback başarısız: %s", completed.stderr.strip())
        raise PlaysoundException("Audio playback fallback failed.")


def synthesize_and_play(
    text: str,
    *,
    lang: str = "tr",
    slow: bool = False,
    temp_dir: Optional[Path] = None,
) -> None:
    """
    Metni sese dönüştür ve varsayılan ses çıkışından oynat.

    Args:
        text: Seslendirilmek istenen metin.
        lang: gTTS dil kodu. Varsayılan Türkçe.
        slow: True ise daha yavaş okuma yapar.
        temp_dir: Geçici dosya için kullanılacak dizin.
    """
    normalized = text.strip()
    if not normalized:
        logger.warning("Boş metin için seslendirme atlandı.")
        return

    temp_directory = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir())
    temp_directory.mkdir(parents=True, exist_ok=True)

    temp_file: Optional[Path] = None
    try:
        logger.debug("Ses sentezi başlatılıyor. Karakter sayısı: %d", len(normalized))
        tts = gTTS(text=normalized, lang=lang, slow=slow)

        with tempfile.NamedTemporaryFile(
            suffix=".mp3",
            dir=temp_directory,
            delete=False,
        ) as tmp_file:
            temp_file = Path(tmp_file.name)

        tts.save(str(temp_file))
        logger.debug("Geçici ses dosyası oluşturuldu: %s", temp_file)

        playback_path = _normalize_playback_path(temp_file)
        logger.debug("playsound ile çalınacak yol: %s", playback_path)
        try:
            playsound(playback_path)
        except PlaysoundException as exc:
            logger.warning("playsound başarısız oldu (%s). Fallback deneniyor.", exc)
            _fallback_play_with_powershell(temp_file)
    except PlaysoundException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Metin sese dönüştürülemedi: %s", exc)
        raise
    finally:
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink(missing_ok=True)
                logger.debug("Geçici ses dosyası silindi: %s", temp_file)
            except OSError:
                logger.debug("Geçici dosya silinemedi: %s", temp_file)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    synthesize_and_play("Patron, test seslendirmesi tamamlandı.")
