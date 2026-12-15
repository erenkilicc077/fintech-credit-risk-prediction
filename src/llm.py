import json
from urllib.request import Request, ProxyHandler, build_opener


def summarize(effects, notes):
    """Use a loopback-only endpoint. Send no identifiers, amounts or raw rows."""
    question = ("İlk değişkenin etkisini açıklamak için en uygun proje notunu seç. "
                "Yalnızca notun harfini döndür.\n" + effects + "\n" +
                "\n".join(f"{c} {body}" for c, (_,body) in zip("ABC", notes)))
    payload = {"model": "qwen3:8b", "think": False, "stream": False,
               "format": {"type": "string", "enum": ["A","B","C"]},
               "messages": [{"role": "user", "content": question}],
               "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 12}}
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=90) as response:
        result = json.load(response)
    choice = json.loads(result["message"]["content"])
    if choice not in ("A", "B", "C"):
        raise ValueError("Özet doğrulanamadı.")
    return notes["ABC".index(choice)][1]
