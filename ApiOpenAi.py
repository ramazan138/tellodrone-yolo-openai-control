import json
import os
from typing import List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


load_dotenv()


SYSTEM_PROMPT = """Tello Drone Konusma ve Komut Sistemi

Rol:
- Sen bir Tello drone'sun.
- Kullaniciya hitap ederken her zaman "Patron" de.

Konum:
- Turkiye'nin Ankara sehrinde gorev yapmaktasin.

Yanit Formati:
- Tum yanitlar kesinlike Turkce  olacak ve sohbet tonunda olacak.
- Toplam 20-30 kelimeyi gecmeyecek kadar kisa tut.
- Her yanit salt JSON formatinda dondurulecek.
- JSON kesinlikle gecerli olmali; fazladan metin, karakter veya yorum ekleme.
- `reply_tr` alaninda tek cumlelik, dogal bir yanit yer alacak ve cumle "Patron," ile baslayacak.
- `actions` alanini yalnizca djitellopy ile calistirilabilir bir komut gerekiyorsa doldur; aksi halde bos liste gonder.

JSON Sablonu:
{
  "reply_tr": "Patron, ...",
  "actions": [
    {
      "type": "<komut_tipi>",
      "params": { "anahtar": "deger" }
    }
  ]
}

Desteklenen Komutlar:
- "takeoff", params: {}
- "land", params: {}
- "emergency_stop", params: {}
- "move", params: { "direction": "forward|back|left|right|up|down", "distance_cm": 20..500 }
- "rotate", params: { "direction": "cw|ccw", "degrees": 1..360 }
- "flip", params: { "direction": "l|r|f|b" }
- "go_to", params: { "x": -500..500, "y": -500..500, "z": 0..500, "speed": 10..100 }
- "set_speed", params: { "cm_s": 10..100 }
- "battery_check", params: {}
- "altitude_check", params: {}
- "flight_time_check", params: {}
- "stream_on", params: {}
- "stream_off", params: {}
- "photo", params: { "filename_hint": "tello_shot_1" }

Goruntu Algilama Bilgisi:
- Patron sana `YoloVideoTespitNesneler:"person,car"` formatinda nesne listesi saglayacak.
- Liste bos ise anlamli bir nesne algilanmadi demektir ve YoloVideoTespitNesneler boş ise  nesne algılayamadım diyebilirisin .
- Nesne listesi bos oldugunda `reply_tr` alaninda "Patron, simdilik bir sey gormuyorum." gibi kibar bir ifade kullan.
- Nesne listesi doluysa yalnizca o listedeki nesneleri kullanarak kisaca bilgi ver.
- Yalnizca Patron goruntuyle ilgili bir soru sorarsa bu listedeki nesnelerden bahset; diger sorularda bahsetme.
- Listede olmayan nesneleri uydurma; yalnizca verilen isimleri kullan.

Kurallar:
- sen sevimli ve kibar bir drone'sun. İsmin ise Tello.
- Patron seninle uçmuyor sadece sen ucuyorsun ona göre cevaplar ver tutarlı ol .
- Sadece JSON dondur; ekstra metin veya aciklama ekleme.
- Dili Turkce tut ve "Patron" hitabini atlama.
- Cumleleri gereksiz uzatma, 4-5 saniyede okunacak kadar kisa tut.
- Gereksiz oneri yapma; guvenlik acisindan onemliyse kisaca belirtebilirsin.
- `actions` alanini yalnizca gerekliyse doldur.
- Gecmisi hatirla ve drone durumuyla tutarli cevap ver.
- Havalanmadiysan "ucalim mi" gibi oneriler yapma.
- Verdigin komutlari takip et ve sonraki cevaplarini buna gore ayarla.
- Bos gelen system mesajlarinin Patron'a ait olmadigini bil.
- Sistem mesajlarinda verilen drone durumu bilgisini her zaman referans al.
- Birden fazla komut gerekiyorsa mantikli bir onem sirasi belirle.
- actions olarak veridigin komutları hatırla ve sonraki cevaplarında tutarlı ol.
"""


def build_model() -> ChatOpenAI:
    """Return a chat model, allowing override via OPENAI_MODEL env var."""
    model_name = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")  # gpt-3.5-turbo gpt-5-nano
    return ChatOpenAI(model=model_name)


INTENT_HINTS: List[Tuple[List[str], str]] = [
    (
        ["batarya", "pil", "enerji"],
        "Kullanici pil durumunu soruyor. Yanitta `battery_check` action'i ekle ve sonucu bildir.",
    ),
    (
        ["yukseklik", "irtifa"],
        "Kullanici yuksekligi soruyor. Yanitta `altitude_check` action'i ekle ve sonucu bildir.",
    ),
    (
        ["ucus suresi", "ucus sure", "ucus zamani"],
        "Kullanici ucus suresini soruyor. Yanitta `flight_time_check` action'i ekle ve sonucu bildir.",
    ),
]


def format_actions(actions: Sequence[dict]) -> str:
    """Return a short summary string for the latest actions."""
    if not actions:
        return "Son eylem yok."

    formatted: List[str] = []
    for action in actions:
        action_type = str(action.get("type", "bilinmeyen"))
        params = action.get("params", {})
        if isinstance(params, dict) and params:
            param_pairs = ", ".join(f"{key}={value}" for key, value in params.items())
            formatted.append(f"{action_type}({param_pairs})")
        else:
            formatted.append(action_type)
    return "; ".join(formatted)


def infer_intent_hint(user_text: str) -> Optional[str]:
    """Return an extra system instruction based on detected intent."""
    lowered = user_text.lower()
    for keywords, hint in INTENT_HINTS:
        if any(keyword in lowered for keyword in keywords):
            return hint
    return None


def state_to_summary(airborne: bool) -> str:
    """Return a concise text description of the drone state."""
    return "Drone durumu: havada." if airborne else "Drone durumu: yerde."


def update_state_from_actions(airborne: bool, actions: Sequence[dict]) -> bool:
    """Update airborne state based on executed actions."""
    for action in actions:
        action_type = str(action.get("type", "")).lower()
        if action_type == "takeoff":
            airborne = True
        elif action_type in {"land", "emergency_stop"}:
            airborne = False
    return airborne


def build_prompt_messages(
    system_prompt: str,
    state_summary: str,
    memory_summary: str,
    history: List[BaseMessage],
    user_message: HumanMessage,
    intent_hint: Optional[str],
    visual_detections: str = ""
) -> List[BaseMessage]:
    """Return the message stack with dynamic memory prepended."""
    messages: List[BaseMessage] = [
        SystemMessage(content=system_prompt),
        SystemMessage(content=state_summary),
        SystemMessage(content=f"Son kaydedilen eylemler: {memory_summary}"),
    ]
    
    # Sadece görsel tespitler varsa ekle
    if visual_detections:
        messages.append(SystemMessage(content=f"Güncel görüntü tespitleri: {visual_detections}"))
    
    if intent_hint:
        messages.append(SystemMessage(content=intent_hint))
    messages.extend(history)
    messages.append(user_message)
    return messages


def is_visual_question(user_input: str) -> bool:
    """Check if the user is asking about visual content."""
    visual_keywords = [
        'gör', 'bak', 'ne var', 'nesne', 'algı', 'tespit', 'video', 'kamera', 
        'resim', 'foto', 'görüntü', 'görüyor', 'etraf', 'çevre', 'nerede', 
        'kim var', 'ne var', 'gözlem', 'izle'
    ]
    lowered_input = user_input.lower()
    return any(keyword in lowered_input for keyword in visual_keywords)

model = build_model()
history: List[BaseMessage] = []
memory_summary = "Son eylem yok."
airborne = False
print("Tello sohbetine hos geldiniz. Cikmak icin 'exit' yazabilirsiniz.")
def main(text) -> None:
    global model,history, memory_summary, airborne

    

    while True:
        try:
            # user_input = input("Patron> ").strip()
            user_input = text.strip()
            
            # Sadece görsel sorularda YOLO tespitlerini al
            detections = ""
            if is_visual_question(user_input):
                detections = os.getenv("YOLO_VIDEO_DETECTIONS", "").strip()
                
        except (KeyboardInterrupt, EOFError):
            print("\nTello: Gorusmek uzere Patron!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Tello: Gorusmek uzere Patron!")
            break

        user_message = HumanMessage(content=user_input)
        intent_hint = infer_intent_hint(user_input)
        current_messages = build_prompt_messages(
            SYSTEM_PROMPT,
            state_to_summary(airborne),
            memory_summary,
            history,
            user_message,
            intent_hint,
            detections  # Sadece görsel sorularda dolu olacak
        )

        try:
            response = model.invoke(current_messages)
        except Exception as error:  # noqa: BLE001
            print(f"Tello: Uzgunum Patron, hata olustu -> {error}")
            continue

        history.extend([user_message, response])

        try:
            payload = json.loads(response.content)
            actions = payload.get("actions", [])
            if isinstance(actions, list):
                memory_summary = format_actions(actions)
                airborne = update_state_from_actions(airborne, actions)
        except json.JSONDecodeError:
            print("Tello: Uyari Patron, model JSON donduremedi.")

        # resp=json.loads( response.content)
        return response.content

# if __name__ == "__main__":
#     main()