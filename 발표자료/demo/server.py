"""데모 웹페이지 + '직접 해 보기' 서버 (학교 GPU 서버에서 실행).

원본(Base+프롬프트)과 우리 모델(r64 SFT)을 평가 때와 같은 방식(tutor.generation.Teacher, 같은 system 템플릿·
렌더링·샘플링)으로 올리고, 페이지가 보내는 아이 말에 두 선생님이 각자 답한다. 표준 라이브러리 서버라 추가 설치는 없다.

  python 발표자료/demo/server.py --model models/Qwen3.5-4B \
      --sft_adapter KKJJHH/math-tutor-qwen3.5-4b-r64-sft --port 7860
  # 로컬 PC 에서: ssh -L 7860:localhost:7860 <서버>  → 브라우저 http://localhost:7860
"""
import argparse
import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tutor.prompts import build_system  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/Qwen3.5-4B")
ap.add_argument("--sft_adapter", default="KKJJHH/math-tutor-qwen3.5-4b-r64-sft", help="폴더 또는 허깅페이스 id")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--host", default="127.0.0.1", help="다른 PC 에서 바로 열려면 0.0.0.0")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_turns", type=int, default=12)
ap.add_argument("--dummy", action="store_true", help="GPU 없이 화면만 점검 (모델 대신 정해진 문장)")
a = ap.parse_args()


class Dummy:
    def __init__(self, text):
        self.text = text

    def generate(self, batch, seed=0):
        n = sum(m["role"] == "assistant" for m in batch[0])
        return [type("G", (), {"text": self.text.format(n=n + 1, kid=batch[0][-1]["content"])})()]


if a.dummy:
    BASE = Dummy("반가워요! 😊 **{n}번째 질문:** 오늘은 아주 쉬운 이야기부터 해 볼게요. " * 3 + r"$\frac{{1}}{{2}}$ 는 무엇일까요?")
    OURS = Dummy("'{kid}'라고 했네요. 그 답은 어떻게 나왔는지 말해 줄래요?")
else:
    from tutor.generation import Teacher
    print("모델 올리는 중: 원본(Base+프롬프트)")
    BASE = Teacher(model_path=a.model, mode="base_prompt", batch_size=1)
    print("모델 올리는 중: 우리 모델(SFT", a.sft_adapter, ")")
    OURS = Teacher(model_path=a.model, mode="sft", adapters=[a.sft_adapter], batch_size=1)
LOCK = threading.Lock()


def clean_history(h):
    out = []
    for m in h:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            out.append({"role": m["role"], "content": m["content"][:2000]})
    return out


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/health"):
            return self._json(200, {"ok": True, "base": a.model, "ours": a.sft_adapter})
        return super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/api/reply"):
            return self._json(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            system = {"role": "system", "content": build_system(req.get("grade_band", "3~4"),
                                                                req.get("standard_name", "수와 연산"))}
            out = {}
            for name, teacher in (("base", BASE), ("ours", OURS)):
                h = clean_history(req.get(name, []))
                if not h or h[-1]["role"] != "user":
                    return self._json(400, {"error": "마지막 말이 아이 말이어야 해요"})
                if sum(m["role"] == "assistant" for m in h) >= a.max_turns:
                    out[name] = "(수업이 너무 길어졌어요. 처음부터 다시 해 볼까요?)"
                    continue
                with LOCK:
                    out[name] = teacher.generate([[system] + h], seed=a.seed)[0].text
            return self._json(200, out)
        except Exception as e:  # 페이지에 오류를 그대로 보여 준다
            return self._json(500, {"error": repr(e)})

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s\n" % (fmt % args))


print(f"준비 끝: http://{a.host}:{a.port}  (Ctrl+C 로 끄기)")
ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(HERE))).serve_forever()
