"""
Asenkron konuşmadan yazıya (speech-to-text) dönüştürme aracı.

Geliştirmeler:
- Daha iyi hata yönetimi ve geri dönüş mekanizmaları
- Enerji eşiği optimizasyonu
- Çoklu API desteği (Google, Vosk opsiyonel)
- Ses kalitesi iyileştirmeleri
- Performans optimizasyonları
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import AsyncGenerator, List, Optional, Tuple
from ApiOpenAi import main as api_main  # For integration testing 
from TextToSpeech import synthesize_and_play
try:
    import speech_recognition as sr
except ModuleNotFoundError as exc:
    raise SystemExit(
        "SpeechRecognition kütüphanesi bulunamadı. Kurulum için:\n"
        "  pip install SpeechRecognition\n"
        "  pip install pyaudio  # veya Windows'ta: pip install pipwin && pipwin install pyaudio"
    ) from exc

# Logging konfigürasyonu
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("SpeechToText")

class RecognitionEngine(Enum):
    GOOGLE = "google"
    # VOSK = "vosk"  # Yerel çözüm için opsiyonel

DEFAULT_LANGUAGE = "tr-TR"
DEFAULT_PHRASE_TIME_LIMIT = 8.0  # Daha uzun cümleler için
DEFAULT_LISTEN_TIMEOUT = 10.0
DEFAULT_CALIBRATION_DURATION = 2.0  # Daha iyi kalibrasyon

@dataclass(frozen=True)
class RecognitionSettings:
    """Tanıma parametrelerini tek noktada toplar."""
    
    language: str = DEFAULT_LANGUAGE
    listen_timeout: float = DEFAULT_LISTEN_TIMEOUT
    phrase_time_limit: float = DEFAULT_PHRASE_TIME_LIMIT
    calibration_duration: float = DEFAULT_CALIBRATION_DURATION
    dynamic_energy: bool = True
    energy_threshold: Optional[float] = None
    pause_threshold: float = 1.2  # Türkçe için daha uygun
    non_speaking_duration: float = 0.8
    push_to_talk_key: Optional[str] = None
    engine: RecognitionEngine = RecognitionEngine.GOOGLE
    adjust_for_ambient_noise: bool = True
    max_retries: int = 3
    retry_delay: float = 0.5

class SpeechRecognitionError(Exception):
    """Ses tanıma ile ilgili hatalar için özel istisna sınıfı."""
    pass

class MicrophoneManager:
    """Mikrofon yönetimi için yardımcı sınıf."""
    
    @staticmethod
    def list_microphones() -> List[Tuple[int, str]]:
        """Sistemdeki mikrofon listesini döndürür."""
        try:
            names = sr.Microphone.list_microphone_names()
            return list(enumerate(names))
        except OSError as exc:
            logger.error("Mikrofon cihaz listesi alınamadı: %s", exc)
            raise SpeechRecognitionError(
                "Mikrofon cihaz listesi alınamadı. PyAudio kurulumunu ve mikrofon erişimini kontrol edin."
            ) from exc

    @staticmethod
    def create_microphone(device_index: Optional[int] = None) -> Tuple[sr.Microphone, str]:
        """Mikrofon nesnesi oluşturur ve cihaz bilgisini döndürür."""
        try:
            microphones = MicrophoneManager.list_microphones()
            
            if device_index is None:
                # Varsayılan mikrofonu bul
                try:
                    microphone = sr.Microphone()
                    device_info = "Varsayılan mikrofon"
                except OSError:
                    if microphones:
                        device_index = microphones[0][0]
                        microphone = sr.Microphone(device_index=device_index)
                        device_info = f"İlk kullanılabilir mikrofon: {microphones[0][1]}"
                    else:
                        raise SpeechRecognitionError("Kullanılabilir mikrofon bulunamadı.")
            else:
                # Belirtilen mikrofonu kontrol et
                device_names = {idx: name for idx, name in microphones}
                if device_index not in device_names:
                    available = ", ".join([f"{idx}: {name}" for idx, name in microphones])
                    raise SpeechRecognitionError(
                        f"Mikrofon {device_index} bulunamadı. Kullanılabilir mikrofonlar: {available}"
                    )
                microphone = sr.Microphone(device_index=device_index)
                device_info = f"Mikrofon {device_index}: {device_names[device_index]}"
            
            logger.info("Mikrofon başarıyla oluşturuldu: %s", device_info)
            return microphone, device_info
            
        except Exception as exc:
            logger.error("Mikrofon oluşturulamadı: %s", exc)
            raise SpeechRecognitionError(f"Mikrofon oluşturulamadı: {exc}") from exc

class SpeechRecognizer:
    """Ses tanıma işlemlerini yöneten ana sınıf."""
    
    def __init__(self, settings: RecognitionSettings):
        self.settings = settings
        self.recognizer = sr.Recognizer()
        self._configure_recognizer()
        
    def _configure_recognizer(self) -> None:
        """Recognizer üzerinde ortam ayarlarını uygular."""
        self.recognizer.dynamic_energy_threshold = self.settings.dynamic_energy
        if self.settings.energy_threshold is not None:
            self.recognizer.energy_threshold = self.settings.energy_threshold
        self.recognizer.pause_threshold = self.settings.pause_threshold
        self.recognizer.non_speaking_duration = self.settings.non_speaking_duration
        logger.debug("Recognizer konfigüre edildi: energy_threshold=%.2f, dynamic=%s", 
                    self.recognizer.energy_threshold, self.recognizer.dynamic_energy_threshold)

    def calibrate_microphone(self, source: sr.AudioSource) -> None:
        """Mikrofonu ortam gürültüsüne göre kalibre eder."""
        if self.settings.adjust_for_ambient_noise:
            logger.info("Ortam gürültüsüne göre kalibrasyon yapılıyor...")
            try:
                self.recognizer.adjust_for_ambient_noise(
                    source, 
                    duration=self.settings.calibration_duration
                )
                logger.info("Kalibrasyon tamamlandı. Energy threshold: %.2f", 
                           self.recognizer.energy_threshold)
            except Exception as exc:
                logger.warning("Kalibrasyon başarısız: %s", exc)
                # Kalibrasyon olmadan devam et

    async def recognize_audio(self, audio: sr.AudioData) -> Optional[str]:
        """AudioData'dan metin üretir, başarısızsa None döndürür."""
        for attempt in range(self.settings.max_retries):
            try:
                event_loop = asyncio.get_running_loop()
                
                if self.settings.engine == RecognitionEngine.GOOGLE:
                    recognize_callable = partial(
                        self.recognizer.recognize_google,
                        audio,
                        language=self.settings.language,
                    )
                else:
                    raise ValueError(f"Desteklenmeyen engine: {self.settings.engine}")

                transcript = await event_loop.run_in_executor(None, recognize_callable)
                
                if transcript and transcript.strip():
                    cleaned_transcript = transcript.strip()
                    logger.info("Başarıyla tanındı: '%s'", cleaned_transcript)
                    return cleaned_transcript
                else:
                    logger.debug("Boş transkript alındı")
                    return None
                    
            except sr.UnknownValueError:
                if attempt == self.settings.max_retries - 1:
                    logger.debug("Ses anlaşılamadı (deneme %d/%d)", attempt + 1, self.settings.max_retries)
                await asyncio.sleep(self.settings.retry_delay)
                
            except sr.RequestError as exc:
                logger.error("API isteği başarısız: %s", exc)
                if attempt == self.settings.max_retries - 1:
                    raise SpeechRecognitionError(
                        f"Speech API isteği başarısız: {exc}"
                    ) from exc
                await asyncio.sleep(self.settings.retry_delay)
                
            except Exception as exc:
                logger.error("Beklenmeyen hata: %s", exc)
                if attempt == self.settings.max_retries - 1:
                    raise SpeechRecognitionError(
                        f"Ses tanıma sırasında beklenmeyen hata: {exc}"
                    ) from exc
                await asyncio.sleep(self.settings.retry_delay)
        
        return None

class SpeechToTextStream:
    """Ana ses-yazı dönüşüm akışını yönetir."""
    
    def __init__(self, settings: RecognitionSettings, device_index: Optional[int] = None):
        self.settings = settings
        self.device_index = device_index
        self.speech_recognizer = SpeechRecognizer(settings)
        
    async def stream_transcripts(self) -> AsyncGenerator[str, None]:
        """
        Mikrofonu dinleyip algılanan cümleleri asenkron olarak üretir.
        """
        logger.info("Ses-yazı dönüşümü başlatılıyor...")
        
        try:
            microphone, device_info = MicrophoneManager.create_microphone(self.device_index)
        except SpeechRecognitionError as exc:
            logger.error("Mikrofon başlatılamadı: %s", exc)
            return

        with microphone as source:
            logger.info("Mikrofon kaynağı açıldı: %s", device_info)
            
            # Kalibrasyon
            self.speech_recognizer.calibrate_microphone(source)
            
            logger.info(
                "Dinleme başladı... (Dil: %s, timeout: %.1fs, maksimum cümle süresi: %.1fs)",
                self.settings.language, self.settings.listen_timeout, self.settings.phrase_time_limit
            )

            if self.settings.push_to_talk_key:
                async for text in self._push_to_talk_stream(source):
                    yield text
            else:
                async for text in self._continuous_stream(source):
                    yield text

    async def _continuous_stream(self, source: sr.AudioSource) -> AsyncGenerator[str, None]:
        """Sürekli dinleme modu."""
        listen_callable = partial(
            self.speech_recognizer.recognizer.listen,
            source,
            timeout=self.settings.listen_timeout,
            phrase_time_limit=self.settings.phrase_time_limit,
        )

        event_loop = asyncio.get_running_loop()
        consecutive_errors = 0
        max_consecutive_errors = 5

        while True:
            try:
                audio = await event_loop.run_in_executor(None, listen_callable)
                consecutive_errors = 0  # Başarılı oldu, hata sayacını sıfırla
                
            except sr.WaitTimeoutError:
                await asyncio.sleep(0.1)
                continue
            except Exception as exc:
                consecutive_errors += 1
                logger.warning("Ses dinleme hatası (%d/%d): %s", 
                              consecutive_errors, max_consecutive_errors, exc)
                
                if consecutive_errors >= max_consecutive_errors:
                    logger.error("Maksimum ardışık hata sayısına ulaşıldı, dinleme durduruluyor")
                    break
                    
                await asyncio.sleep(1)
                continue

            transcript = await self.speech_recognizer.recognize_audio(audio)
            if transcript:
                yield transcript

    async def _push_to_talk_stream(self, source: sr.Microphone) -> AsyncGenerator[str, None]:
        """Push-to-talk modu."""
        try:
            import keyboard
        except ModuleNotFoundError as exc:
            logger.error("Push-to-talk için keyboard kütüphanesi gerekli")
            raise SpeechRecognitionError(
                "Push-to-talk için 'keyboard' kütüphanesi gerekli. Kurmak için:\n"
                "  pip install keyboard\n"
                "Windows'ta yönetici yetkisi gerekebilir."
            ) from exc

        key = self.settings.push_to_talk_key or "space"
        if len(key) == 1:
            key = key.lower()

        logger.info("Push-to-talk aktif. '%s' tuşuna basılı tutarak konuşun.", key)
        
        event_loop = asyncio.get_running_loop()
        poll_interval = 0.01  # Daha hassas tuş takibi

        while True:
            try:
                # Tuş basılana kadar bekle
                while not keyboard.is_pressed(key):
                    await asyncio.sleep(poll_interval)

                logger.debug("Kayıt başladı...")
                recording_start_time = time.time()
                frames: List[bytes] = []

                # Tuş basılıyken kayıt yap
                while keyboard.is_pressed(key):
                    try:
                        frame = await event_loop.run_in_executor(
                            None, 
                            partial(
                                source.stream.read,
                                source.CHUNK,
                                exception_on_overflow=False,
                            )
                        )
                        frames.append(frame)
                    except OSError as exc:
                        logger.error("Mikrofon okuma hatası: %s", exc)
                        break
                    
                    # Maksimum kayıt süresi kontrolü
                    if time.time() - recording_start_time > self.settings.phrase_time_limit:
                        logger.warning("Maksimum kayıt süresi aşıldı")
                        break

                if not frames:
                    await asyncio.sleep(poll_interval)
                    continue

                # Ses verisini işle
                audio_data = sr.AudioData(
                    b"".join(frames),
                    source.SAMPLE_RATE,
                    source.SAMPLE_WIDTH,
                )
                
                recording_duration = len(frames) * source.CHUNK / source.SAMPLE_RATE
                logger.debug("Kayıt tamamlandı (%.2f saniye)", recording_duration)

                # Minimum kayıt süresi kontrolü
                if recording_duration < 0.3:  # 300ms'den kısa kayıtları yoksay
                    logger.debug("Çok kısa kayıt, yoksayılıyor")
                    continue

                transcript = await self.speech_recognizer.recognize_audio(audio_data)
                if transcript:
                    yield transcript

                await asyncio.sleep(poll_interval)

            except KeyboardInterrupt:
                break
            except Exception as exc:
                logger.error("Push-to-talk sırasında beklenmeyen hata: %s", exc)
                await asyncio.sleep(1)

def _extract_reply_text(api_response: str) -> Optional[str]:
    """LLM yanıtından konuşma metnini çıkar."""
    if not api_response:
        return None
    try:
        payload = json.loads(api_response)
    except json.JSONDecodeError as exc:
        logger.error("api_main geçersiz JSON döndürdü: %s", exc)
        return None
    reply = payload.get("reply_tr") 
    print(str(payload.get("actions")))
    if isinstance(reply, str):
        cleaned = reply.strip()
        return cleaned or None
    logger.warning("Yanıtta 'reply_tr' alanı bulunamadı.")
    return None


async def _demo_loop(args: argparse.Namespace) -> None:
    """Komut satırından çalıştırılan demo."""
    settings = RecognitionSettings(
        language=args.language,
        listen_timeout=args.listen_timeout,
        phrase_time_limit=args.phrase_time_limit,
        calibration_duration=args.calibration_duration,
        dynamic_energy=args.dynamic_energy,
        energy_threshold=args.energy_threshold,
        pause_threshold=args.pause_threshold,
        non_speaking_duration=args.non_speaking_duration,
        push_to_talk_key=(args.push_to_talk_key if args.push_to_talk else None),
        adjust_for_ambient_noise=args.adjust_for_ambient_noise,
    )

    try:
        async for text in SpeechToTextStream(
            settings=settings,
            device_index=args.device_index,
        ).stream_transcripts():
            print(f"[S2T] {text}")

            try:
                api_response = api_main(text)
                logger.debug("api_main yanıtı: %s", api_response)
            except Exception as exc:  # noqa: BLE001
                logger.error("api_main çağrısı başarısız: %s", exc)
                continue

            reply_text = _extract_reply_text(api_response )

            if reply_text:
                print(f"[LLM] {reply_text}")
                try:
                    await asyncio.to_thread(synthesize_and_play, reply_text)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Yanıt seslendirilirken hata oluştu: %s", exc)
            else:
                logger.warning("Yanıttan usable 'reply_tr' çıkarılamadı.")
                print(api_response)
            
    except SpeechRecognitionError as exc:
        logger.error("Ses tanıma hatası: %s", exc)
    except KeyboardInterrupt:
        logger.info("Kullanıcı tarafından durduruldu")
    except Exception as exc:
        logger.error("Beklenmeyen hata: %s", exc)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="SpeechToText",
        description="Gelişmiş mikrofon dinleme ve konuşmayı yazıya çevirme aracı",
    )
    
    # Temel ayarlar
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="Google Speech API dil kodu (varsayılan: tr-TR).",
    )
    parser.add_argument(
        "--listen-timeout",
        type=float,
        default=DEFAULT_LISTEN_TIMEOUT,
        help="Mikrofonun sessizlikte bekleme süresi (saniye).",
    )
    parser.add_argument(
        "--phrase-time-limit",
        type=float,
        default=DEFAULT_PHRASE_TIME_LIMIT,
        help="Tek cümlenin maksimum süresi (saniye).",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        help="Dinlenecek mikrofon cihaz indeksini belirtir.",
    )
    
    # Gelişmiş ayarlar
    parser.add_argument(
        "--calibration-duration",
        type=float,
        default=DEFAULT_CALIBRATION_DURATION,
        help="Sessiz ortamda kalibrasyon süresi (saniye).",
    )
    parser.add_argument(
        "--pause-threshold",
        type=float,
        default=1.2,
        help="Cümle sonu algısı için duraklama eşiği (saniye).",
    )
    parser.add_argument(
        "--non-speaking-duration",
        type=float,
        default=0.8,
        help="Konuşma başlangıcında sessizlik toleransı (saniye).",
    )
    parser.add_argument(
        "--energy-threshold",
        type=float,
        help="Ses yakalamada kullanılacak sabit enerji eşiği.",
    )
    parser.add_argument(
        "--no-dynamic-energy",
        dest="dynamic_energy",
        action="store_false",
        help="Enerji eşiğini otomatik ayarlamayı kapatır.",
    )
    parser.add_argument(
        "--no-adjust-for-ambient-noise",
        dest="adjust_for_ambient_noise",
        action="store_false",
        help="Ortam gürültüsüne göre kalibrasyonu kapatır.",
    )
    parser.set_defaults(dynamic_energy=True, adjust_for_ambient_noise=True)
    
    # Yardımcı komutlar
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Kullanılabilir mikrofonları listeler ve çıkar.",
    )
    parser.add_argument(
        "--push-to-talk",
        action="store_true",
        help="Bir tuşa basılı tutarak konuşmayı kaydet.",
    )
    parser.add_argument(
        "--push-to-talk-key",
        default="space",
        help="Push-to-talk için kullanılacak tuş adı (varsayılan: space).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug modunda çalıştır (daha detaylı log).",
    )
    
    return parser.parse_args()

def _print_devices() -> None:
    """Mikrofonları listeler."""
    try:
        devices = MicrophoneManager.list_microphones()
        if not devices:
            print("Mikrofon bulunamadı.")
            return

        print("Kullanılabilir mikrofonlar:")
        for idx, name in devices:
            print(f"  [{idx}] {name}")
    except SpeechRecognitionError as exc:
        print(f"Hata: {exc}")

def main() -> None:
    """Ana uygulama giriş noktası."""
    args = _parse_args()
    
    # Log seviyesini ayarla
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug modu aktif")
    
    if args.list_devices:
        _print_devices()
        return

    try:
        asyncio.run(_demo_loop(args))
    except KeyboardInterrupt:
        logger.info("Uygulama sonlandırıldı")
    except Exception as exc:
        logger.error("Uygulama hatası: %s", exc)
        raise

if __name__ == "__main__":
    main()
