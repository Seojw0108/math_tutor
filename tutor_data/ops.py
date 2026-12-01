"""수와 연산 42개 성취기준용 문제 종류(op) — v5 에서 추가.

op 하나 = 문제 꼴 하나. 각 op 는 다음을 정한다.
- gen(split, rng)   : 숫자 고르기 (train / test 숫자 범위가 겹치지 않음)
- expr(o)           : 선생님이 그대로 묻는 식 (problem.question)
- parse(text)       : 선생님 말에서 그 식을 찾기 (코드 학생·평가 하네스)
- correct(o)        : 정답 (문자열)
- in_split(o, s)    : 이 숫자가 그 split 범위인가 (validate)
- fields(o)         : 문장제 틀에 넣을 값
- contexts / templates : train 4가지, test 2가지 (A가 정한 것)
기존 op(sub, div, frac_add)는 problems.py / student.py 에 그대로 있다.
"""
from __future__ import annotations

import math
import random
import re
from fractions import Fraction

# ---------------------------------------------------------------- 공통 도구
HANGUL_DIGITS = "영일이삼사오육칠팔구"


def has_batchim(token: str) -> bool:
    """받침 여부. 숫자는 읽는 소리 기준(분수 a/b 는 'b분의 a' 라서 a 기준)."""
    t = str(token).strip()
    if not t:
        return False
    if "/" in t:
        t = t.split("/")[0]
    ch = t[-1]
    if ch.isdigit():
        return ch in "013678"
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    return False


def _rieul(token: str) -> bool:
    t = str(token).strip()
    if "/" in t:
        t = t.split("/")[0]
    ch = t[-1]
    if ch.isdigit():
        return ch in "178"
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 == 8
    return False


_JOSA = {"을(를)": ("을", "를"), "이(가)": ("이", "가"), "은(는)": ("은", "는"),
         "과(와)": ("과", "와"), "으로(로)": ("으로", "로")}
_JOSA_RX = re.compile(r"([^\s(]+?)(을\(를\)|이\(가\)|은\(는\)|과\(와\)|으로\(로\))")


def fix_josa(text: str) -> str:
    def rep(m):
        w, j = m.group(1), m.group(2)
        a, b = _JOSA[j]
        if j == "으로(로)":
            return w + (a if has_batchim(w) and not _rieul(w) else b)
        return w + (a if has_batchim(w) else b)
    return _JOSA_RX.sub(rep, text)


def kor_read(n: int) -> str:
    """1~9999 를 한글 수 읽기로 (3050 → 삼천오십)."""
    out = []
    for unit, name in ((1000, "천"), (100, "백"), (10, "십")):
        d = n // unit % 10
        if d:
            out.append(("" if d == 1 else HANGUL_DIGITS[d]) + name)
    if n % 10:
        out.append(HANGUL_DIGITS[n % 10])
    return "".join(out)


def kor_parse(s: str) -> int | None:
    total, cur = 0, None
    for ch in s:
        if ch in "일이삼사오육칠팔구":
            cur = HANGUL_DIGITS.index(ch)
        elif ch in "십백천":
            total += (1 if cur is None else cur) * {"십": 10, "백": 100, "천": 1000}[ch]
            cur = None
        else:
            return None
    return total + (cur or 0)


def mixed(w: int, n: int, d: int) -> str:
    if n == 0:
        return str(w)
    return fix_josa(f"{w}과(와) {n}/{d}")


def fmt_dec(x) -> str:
    """유한소수를 끝의 0 없이 (Fraction/int → '4.77')."""
    x = Fraction(x)
    for k in range(0, 7):
        v = x * 10 ** k
        if v.denominator == 1:
            s = str(abs(v.numerator)).rjust(k + 1, "0")
            body = s if k == 0 else s[:-k] + "." + s[-k:]
            return ("-" if x < 0 else "") + body
    return str(round(float(x), 6))


def dec(s: str) -> Fraction:
    return Fraction(s)


_MIXED_RX = re.compile(r"^\s*(\d+)\s*[과와]?\s+(\d+)\s*/\s*(\d+)\s*$|^\s*(\d+)\s*[과와]\s*(\d+)\s*/\s*(\d+)\s*$")


def to_value(s: str):
    """답 문자열의 값. 정수·소수·분수·대분수('2와 1/3'). 아니면 None (나눗셈 'q…r', 비교 등)."""
    s = str(s).strip()
    m = _MIXED_RX.match(s)
    if m:
        g = [x for x in m.groups() if x is not None]
        w, n, d = map(int, g)
        return w + Fraction(n, d) if d else None
    try:
        if re.fullmatch(r"\d+\s*/\s*\d+", s):
            a, b = s.replace(" ", "").split("/")
            return Fraction(int(a), int(b)) if int(b) else None
        if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def unsolved(text: str, m: re.Match) -> bool:
    """'=' 뒤에 답이 붙은 식(이미 푼 식)은 문제가 아니다."""
    return not re.match(r"\s*=\s*\d", text[m.end():])


def last_match(rx: re.Pattern, text: str, need_unsolved: bool = True):
    ms = [m for m in rx.finditer(text) if not need_unsolved or unsolved(text, m)]
    return ms[-1] if ms else None


def numeric_slips(ans: str) -> list[str]:
    """계산실수 후보 (한 자리 어긋남)."""
    s = str(ans).strip()
    if re.fullmatch(r"\d+", s):
        v = int(s)
        return [str(x) for x in (v + 1, v - 1, v + 10, v - 10) if x >= 0]
    if re.fullmatch(r"\d+\.\d+", s):
        k = len(s.split(".")[1])
        step = Fraction(1, 10 ** k)
        v = Fraction(s)
        return [fmt_dec(v + step), fmt_dec(v - step)] if v - step > 0 else [fmt_dec(v + step)]
    m = re.fullmatch(r"(\d+)/(\d+)", s)
    if m:
        n, d = int(m.group(1)), int(m.group(2))
        return [f"{n + 1}/{d}"] + ([f"{n - 1}/{d}"] if n > 1 else [])
    m = _MIXED_RX.match(s)
    if m:
        w, n, d = map(int, [x for x in m.groups() if x is not None])
        out = [mixed(w, n + 1, d) if n + 1 < d else mixed(w + 1, n, d)]
        if n > 1:
            out.append(mixed(w, n - 1, d))
        return out
    m = re.fullmatch(r"(\d+)…(\d+)", s)
    if m:
        q, r = int(m.group(1)), int(m.group(2))
        return [f"{q}…{r + 1}", f"{q + 1}…{r}"] + ([f"{q}…{r - 1}"] if r > 1 else [])
    return []


def rint(rng, lo, hi):
    return rng.randint(lo, hi)


# ---------------------------------------------------------------- op 바탕
class Op:
    name = ""
    contexts: dict = {}
    templates: dict = {}
    choice = False  # 답이 두 수 중 하나를 고르는 문제(계산실수 없음)

    def gen(self, split, rng):
        raise NotImplementedError

    def expr(self, o) -> str:
        raise NotImplementedError

    def parse(self, text):
        raise NotImplementedError

    def correct(self, o) -> str:
        raise NotImplementedError

    def in_split(self, o, split) -> bool:
        raise NotImplementedError

    def fields(self, o) -> dict:
        return {}

    def slips(self, ans: str) -> list[str]:
        return [] if self.choice else numeric_slips(ans)

    def word(self, template: str, context: str, o) -> str:
        return fix_josa(template.format(c=context, **self.fields(o)))


C_COUNT = {"train": ["사탕", "구슬", "연필", "색종이"], "test": ["단추", "젤리"]}
C_FOOD = {"train": ["피자", "케이크", "초콜릿", "빵"], "test": ["수박", "떡"]}
C_LIQ = {"train": ["우유", "주스", "물", "차"], "test": ["끈", "리본"]}  # v5b: train=마실 것(L), test=길이(m)


# ================================================================ 1~2학년
class Groups10(Op):  # [2수01-01]
    name = "groups10"
    R = {"train": (1, 5), "test": (6, 9)}
    contexts = C_COUNT
    templates = {
        "train": {"T01": "{c}을(를) 10개씩 묶었더니 {a}묶음이 되고 {b}개가 남았어요. {c}은(는) 모두 몇 개일까요?",
                  "T02": "{c}이(가) 10개씩 든 봉지가 {a}개, 봉지 밖에 {b}개 있어요. 모두 몇 개일까요?",
                  "T03": "{c}을(를) 10개씩 {a}줄 놓고, {b}개를 더 놓았어요. 모두 몇 개일까요?",
                  "T04": "상자 {a}개에 {c}이(가) 10개씩 있고, 밖에 {b}개가 있어요. 모두 몇 개일까요?"},
        "test": {"T05": "{c}을(를) 10개씩 접시 {a}개에 담았더니 {b}개가 남았어요. 모두 몇 개일까요?",
                 "T06": "{c}이(가) 10개씩 {a}묶음과 {b}개 있어요. 세어 보면 몇 개일까요?"},
    }
    RX = re.compile(r"10\s*개씩\s*묶음\s*(\d+)\s*개(?:와|하고|,)?\s*낱개\s*(\d+)\s*개")

    def gen(self, split, rng):
        a, b = rint(rng, *self.R[split]), rint(rng, 1, 9)
        return (a, b) if a != b else None

    def expr(self, o):
        return f"10개씩 묶음 {o[0]}개와 낱개 {o[1]}개"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if 1 <= a <= 9 and 0 <= b <= 9 else None

    def correct(self, o):
        return str(10 * o[0] + o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class KorNum(Op):  # [2수01-02]
    name = "kor_num"
    R = {"train": (1000, 4999), "test": (5000, 9999)}
    contexts = {"train": ["색종이", "구슬", "스티커", "사탕"], "test": ["단추", "쿠키"]}
    templates = {
        "train": {"T01": "가게에 {c}이(가) {kor}개 있어요. 숫자로 쓰면 어떻게 쓸까요?",
                  "T02": "{c} {kor}개를 모았어요. 이 수를 숫자로 써 볼까요?",
                  "T03": "우리 반이 {c}을(를) {kor}개 샀어요. 숫자로는 어떻게 쓸까요?",
                  "T04": "상자에 든 {c}은(는) {kor}개예요. 숫자로 쓰면 무엇일까요?"},
        "test": {"T05": "{c} {kor}개가 있어요. 이 수를 숫자로 나타내 볼까요?",
                 "T06": "학교에서 {c}을(를) {kor}개 만들었어요. 숫자로 어떻게 쓸까요?"},
    }
    RX = re.compile(r"([일이삼사오육칠팔구십백천]+)\s*(?:을|를)?\s*숫자로")

    def gen(self, split, rng):
        n = rint(rng, *self.R[split])
        s = str(n)
        inner = any(s[i] == "0" and any(c != "0" for c in s[i + 1:]) for i in (1, 2))
        return (n,) if inner else None

    def expr(self, o):
        return fix_josa(f"{kor_read(o[0])}을(를) 숫자로")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        n = kor_parse(m.group(1))
        return (n,) if n and 100 <= n <= 9999 else None

    def correct(self, o):
        return str(o[0])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"kor": kor_read(o[0]), "n": o[0]}


class NextNum(Op):  # [2수01-03]
    name = "next_num"
    R = {"train": (1000, 4999), "test": (5000, 9989)}
    contexts = {"train": ["구슬", "스티커", "색종이", "사탕"], "test": ["단추", "쿠키"]}
    templates = {
        "train": {"T01": "{c}이(가) {n}개 있어요. {k}개를 더 받으면 몇 개가 될까요?",
                  "T02": "{n}부터 {k}씩 뛰어 세면 다음 수는 무엇일까요?",
                  "T03": "{c}을(를) {n}개 모았어요. 내일 {k}개를 더 모으면 몇 개일까요?",
                  "T04": "줄을 선 사람이 {n}명이에요. {k}명이 더 오면 몇 명일까요?"},
        "test": {"T05": "{c} {n}개에 {k}개가 더 생겼어요. 이제 몇 개일까요?",
                 "T06": "수를 {k}씩 커지게 써요. {n} 다음 수는 무엇일까요?"},
    }
    RX = re.compile(r"(\d+)\s*보다\s*(1|10|100)\s*(?:만큼\s*)?큰\s*수")

    def gen(self, split, rng):
        k = rng.choice([1, 10, 100])
        n = rint(rng, *self.R[split])
        pos = {1: 0, 10: 1, 100: 2}[k]
        s = list(str(n))
        s[-1 - pos] = "9"
        n = int("".join(s))
        lo, hi = self.R[split]
        return (n, k) if lo <= n <= hi and n + k <= 9999 else None

    def expr(self, o):
        return f"{o[0]}보다 {o[1]} 큰 수"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return str(o[0] + o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"n": o[0], "k": o[1]}


class Compose(Op):  # [2수01-04]
    name = "compose"
    R = {"train": (4, 10), "test": (11, 20)}
    contexts = {"train": ["사탕", "구슬", "쿠키", "풍선"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c} {t}개를 두 접시에 나눠 담아요. 한 접시에 {p}개를 담으면 다른 접시에는 몇 개일까요?",
                  "T02": "{c}이(가) {t}개 있어요. 나와 동생이 나누는데 내가 {p}개를 받으면 동생은 몇 개일까요?",
                  "T03": "{c} {t}개를 두 손에 나눠 들었어요. 한 손에 {p}개면 다른 손에는 몇 개일까요?",
                  "T04": "{c} {t}개를 상자 두 개에 넣어요. 한 상자에 {p}개면 다른 상자에는 몇 개일까요?"},
        "test": {"T05": "{c} {t}개를 두 봉지에 나눠요. 한 봉지에 {p}개를 넣으면 다른 봉지에는 몇 개일까요?",
                 "T06": "{c} {t}개를 친구와 둘이 나눠요. 친구가 {p}개를 받으면 나는 몇 개일까요?"},
    }
    RX = re.compile(r"(\d+)\s*[은는]\s*(\d+)\s*[과와]\s*몇(?:으로|과|와)?")

    def gen(self, split, rng):
        t = rint(rng, *self.R[split])
        p = rint(rng, 1 if split == "train" else 2, t - 1)
        return (t, p)

    def expr(self, o):
        return fix_josa(f"{o[0]}은(는) {o[1]}과(와) 몇으로 가르기")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        t, p = int(m.group(1)), int(m.group(2))
        return (t, p) if 0 < p < t else None

    def correct(self, o):
        return str(o[0] - o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"t": o[0], "p": o[1]}


class CompareMore(Op):  # [2수01-05]
    name = "compare_more"
    R = {"train": (6, 15), "test": (16, 30)}
    contexts = {"train": ["사탕", "구슬", "연필", "풍선"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "내 {c}은(는) {a}개, 동생 {c}은(는) {b}개예요. 내가 몇 개 더 많을까요?",
                  "T02": "내 {c}은(는) {a}개, 친구 {c}은(는) {b}개예요. 내 것이 몇 개 더 많을까요?",
                  "T03": "{c}이(가) 언니는 {a}개, 나는 {b}개 있어요. 언니가 몇 개 더 많을까요?",
                  "T04": "어제 {c}을(를) {a}개, 오늘 {b}개 샀어요. 어제가 몇 개 더 많을까요?"},
        "test": {"T05": "우리 반 {c}은(는) {a}개, 옆 반 {c}은(는) {b}개예요. 우리 반이 몇 개 더 많을까요?",
                 "T06": "큰 상자에 {c}이(가) {a}개, 작은 상자에 {b}개 있어요. 큰 상자에 몇 개 더 있을까요?"},
    }
    RX = re.compile(r"(\d+)\s*개[는은]\s*(?:[가-힣]+\s+)?(\d+)\s*개보다\s*몇\s*개\s*더\s*많")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        return (a, rint(rng, 2, a - 2))

    def expr(self, o):
        return f"{o[0]}개는 {o[1]}개보다 몇 개 더 많은지"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if a > b else None

    def correct(self, o):
        return str(o[0] - o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class Add2(Op):  # [2수01-06]
    name = "add2"
    R = {"train": (10, 49), "test": (50, 89)}
    contexts = {"train": ["사탕", "스티커", "구슬", "색종이"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c}이(가) {a}개 있었는데 {b}개를 더 받았어요. 모두 몇 개일까요?",
                  "T02": "{c}을(를) 어제 {a}개, 오늘 {b}개 모았어요. 모두 몇 개일까요?",
                  "T03": "나는 {c}이(가) {a}개, 동생은 {b}개 있어요. 둘이 합하면 몇 개일까요?",
                  "T04": "상자에 {c} {a}개, 봉지에 {b}개가 있어요. 모두 몇 개일까요?"},
        "test": {"T05": "{c} {a}개에 {b}개를 더 넣으면 모두 몇 개일까요?",
                 "T06": "우리 반은 {c}을(를) {a}개, 옆 반은 {b}개 모았어요. 모두 몇 개일까요?"},
    }
    RX = re.compile(r"(?<![\d.])(\d+)\s*\+\s*(\d+)(?![\d./])")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        if 99 - a < 10:
            return None
        b = rint(rng, 10, 99 - a)
        return (a, b) if a % 10 + b % 10 >= 10 and a + b < 100 else None

    def expr(self, o):
        return f"{o[0]} + {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if 10 <= a <= 99 and 10 <= b <= 99 else None

    def correct(self, o):
        return str(o[0] + o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class AddSubRel(Op):  # [2수01-07]
    name = "addsub_rel"
    R = {"train": (2, 9), "test": (10, 19)}
    contexts = {"train": ["사탕", "구슬", "쿠키", "풍선"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c} {a}개와 {b}개를 모으면 {s}개예요. {b}개를 빼면 몇 개가 남을까요?",
                  "T02": "{c}이(가) 접시에 {a}개, 컵에 {b}개, 모두 {s}개 있어요. 컵에 있는 것을 빼면 몇 개가 남을까요?",
                  "T03": "나는 {c} {a}개, 동생은 {b}개, 둘이 {s}개예요. 동생 것을 빼면 몇 개일까요?",
                  "T04": "{c} {s}개는 {a}개와 {b}개를 모은 거예요. {b}개를 빼면 몇 개일까요?"},
        "test": {"T05": "{c} {a}개와 {b}개를 모으면 {s}개예요. {b}개를 빼면 몇 개가 될까요?",
                 "T06": "상자에 {c}이(가) {s}개 있어요. {a}개는 빨간색, {b}개는 노란색이에요. 노란색을 빼면 몇 개일까요?"},
    }
    RX_SUB = re.compile(r"(?<![\d.])(\d+)\s*[−\-–]\s*(\d+)(?![\d./])")
    RX_ADD = re.compile(r"(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        b = rint(rng, 2, 9)
        if a == b or a + b < 10:
            return None
        return (a, b, rng.choice([a, b]))

    def expr(self, o):
        a, b, y = o
        return f"{a} + {b} = {a + b}, {a + b} − {y}"

    def parse(self, text):
        m = last_match(self.RX_SUB, text)
        if not m:
            return None
        x, y = int(m.group(1)), int(m.group(2))
        for f in self.RX_ADD.finditer(text):
            a, b, s = map(int, f.groups())
            if a + b == s == x and y in (a, b):
                return (a, b, y)
        return None

    def correct(self, o):
        a, b, y = o
        return str(a + b - y)

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1], "s": o[0] + o[1]}


class ThreeNum(Op):  # [2수01-08]
    name = "three_num"
    R = {"train": (20, 59), "test": (60, 99)}
    contexts = {"train": ["사탕", "구슬", "스티커", "색종이"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c}이(가) {a}개 있었는데 {b}개를 주고 {cc}개를 더 샀어요. 몇 개가 되었을까요?",
                  "T02": "버스에 {a}명이 타고 있었어요. {b}명이 내리고 {cc}명이 탔어요. 몇 명일까요?",
                  "T03": "{c} {a}개 중 {b}개를 친구에게 주고, {cc}개를 다시 받았어요. 몇 개일까요?",
                  "T04": "{c}을(를) {a}개 모았다가 {b}개를 잃어버리고 {cc}개를 찾았어요. 몇 개일까요?"},
        "test": {"T05": "{c} {a}개에서 {b}개를 쓰고 {cc}개를 더 받으면 몇 개일까요?",
                 "T06": "놀이터에 {a}명이 있었어요. {b}명이 집에 가고 {cc}명이 왔어요. 몇 명일까요?"},
    }
    RX = re.compile(r"(?<![\d.])(\d+)\s*[−\-–]\s*(\d+)\s*\+\s*(\d+)(?![\d./])")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        b, c = rint(rng, 2, 19), rint(rng, 2, 19)
        return (a, b, c) if b + c < a else None

    def expr(self, o):
        return f"{o[0]} − {o[1]} + {o[2]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return tuple(int(x) for x in m.groups()) if m else None

    def correct(self, o):
        return str(o[0] - o[1] + o[2])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1], "cc": o[2]}


class BoxAdd(Op):  # [2수01-09]
    name = "box_add"
    R = {"train": (10, 30), "test": (31, 60)}
    contexts = {"train": ["사탕", "구슬", "연필", "쿠키"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c}이(가) 몇 개 있었는데 {b}개를 더 받아서 {s}개가 되었어요. 처음에 몇 개였을까요?",
                  "T02": "주머니에 {c}이(가) 조금 있어요. {b}개를 넣었더니 {s}개가 되었어요. 처음에 몇 개였을까요?",
                  "T03": "{c} {b}개에 몇 개를 더 사서 {s}개가 되었어요. 몇 개를 더 샀을까요?",
                  "T04": "어제 {c}을(를) 몇 개 모으고, 오늘 {b}개를 모아서 {s}개예요. 어제 몇 개 모았을까요?"},
        "test": {"T05": "{c}이(가) 몇 개 있어요. {b}개가 더 생겨서 {s}개가 되었어요. 처음에 몇 개였을까요?",
                 "T06": "상자에 {c} {b}개와 몇 개를 넣었더니 {s}개예요. 몇 개를 더 넣었을까요?"},
    }
    RX1 = re.compile(r"[□☐ㅁ]\s*\+\s*(\d+)\s*=\s*(\d+)")
    RX2 = re.compile(r"(\d+)\s*\+\s*[□☐ㅁ]\s*=\s*(\d+)")

    def gen(self, split, rng):
        s = rint(rng, *self.R[split])
        b = rint(rng, 2, min(19, s - 2))
        return (rng.choice([0, 1]), b, s)

    def expr(self, o):
        f, b, s = o
        return f"□ + {b} = {s}" if f == 0 else f"{b} + □ = {s}"

    def parse(self, text):
        best = None
        for f, rx in ((0, self.RX1), (1, self.RX2)):
            for m in rx.finditer(text):
                if best is None or m.start() > best[0]:
                    best = (m.start(), (f, int(m.group(1)), int(m.group(2))))
        if best and best[1][2] > best[1][1]:
            return best[1]
        return None

    def correct(self, o):
        return str(o[2] - o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[2] <= hi

    def fields(self, o):
        return {"b": o[1], "s": o[2]}


class GroupsMul(Op):  # [2수01-10]
    name = "groups_mul"
    R = {"train": (2, 6), "test": (7, 9)}
    contexts = {"train": ["사탕", "쿠키", "연필", "풍선"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "접시 {b}개에 {c}이(가) {a}개씩 있어요. {c}은(는) 모두 몇 개일까요?",
                  "T02": "{c}을(를) {a}개씩 {b}봉지에 담았어요. 모두 몇 개일까요?",
                  "T03": "친구 {b}명에게 {c}이(가) {a}개씩 있어요. 모두 몇 개일까요?",
                  "T04": "상자 {b}개에 {c}이(가) {a}개씩 들어 있어요. 모두 몇 개일까요?"},
        "test": {"T05": "{c}이(가) {a}개씩 {b}줄 있어요. 모두 몇 개일까요?",
                 "T06": "바구니 {b}개에 {c}을(를) {a}개씩 넣었어요. 모두 몇 개일까요?"},
    }
    RX = re.compile(r"(\d+)\s*(?:개)?\s*씩\s*(\d+)\s*묶음")

    def gen(self, split, rng):
        return (rint(rng, *self.R[split]), rint(rng, 2, 9))

    def expr(self, o):
        return f"{o[0]}씩 {o[1]}묶음"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if 2 <= a <= 9 and 2 <= b <= 9 else None

    def correct(self, o):
        return str(o[0] * o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class Mul1(Op):  # [2수01-11]
    name = "mul1"
    R = {"train": (2, 6), "test": (7, 9)}
    contexts = {"train": ["사탕", "쿠키", "연필", "색종이"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "{c}이(가) 한 봉지에 {a}개씩 {b}봉지 있어요. 모두 몇 개일까요?",
                  "T02": "{c}을(를) 한 사람에게 {a}개씩, {b}명에게 주려면 몇 개가 있어야 할까요?",
                  "T03": "한 줄에 {c}이(가) {a}개씩, {b}줄 있어요. 모두 몇 개일까요?",
                  "T04": "{c} {a}개짜리 묶음이 {b}개 있어요. 모두 몇 개일까요?"},
        "test": {"T05": "{c}이(가) 한 상자에 {a}개씩 {b}상자 있어요. 모두 몇 개일까요?",
                 "T06": "{c}을(를) {a}개씩 {b}번 샀어요. 모두 몇 개일까요?"},
    }
    RX = re.compile(r"(?<![\d./])(\d)\s*[×xX\*]\s*(\d)(?![\d./])")

    def gen(self, split, rng):
        return (rint(rng, *self.R[split]), rint(rng, 2, 9))

    def expr(self, o):
        return f"{o[0]} × {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return str(o[0] * o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


# ================================================================ 3~4학년
PLACES = (10000, 1000, 100, 10, 1)


class BigCompose(Op):  # [4수01-01]
    name = "big_compose"
    R = {"train": (1, 4), "test": (5, 9)}
    contexts = {"train": ["색종이", "구슬", "스티커", "연필"], "test": ["단추", "쿠키"]}
    templates = {
        "train": {"T01": "학교에서 {c}을(를) 모았어요. {parts}만큼이에요. 모두 몇 개일까요?",
                  "T02": "가게에 {c}이(가) {parts}만큼 있어요. 모두 몇 개일까요?",
                  "T03": "{c} 상자를 세어 보니 {parts}만큼이었어요. 이 수는 무엇일까요?",
                  "T04": "가게에서 {c}을(를) {parts}만큼 팔았어요. 모두 몇 개일까요?"},
        "test": {"T05": "학교에 {c}이(가) {parts}만큼 있어요. 이 수를 숫자로 쓰면 무엇일까요?",
                 "T06": "{c}을(를) {parts}만큼 모았어요. 모두 몇 개일까요?"},
    }
    RX = re.compile(r"((?:(?:10000|1000|100|10|1)\s*이\s*\d\s*개\s*(?:,|와|과|하고)?\s*)+)인\s*수")
    RX_P = re.compile(r"(10000|1000|100|10|1)\s*이\s*(\d)\s*개")

    def gen(self, split, rng):
        d = [rint(rng, *self.R[split])] + [rint(rng, 0, 9) if rng.random() < 0.55 else 0 for _ in range(4)]
        nz = [i for i, x in enumerate(d) if x]
        if len(nz) < 3:
            return None
        if not any(d[i] == 0 for i in range(nz[0], nz[-1])):  # 중간에 빈 자리
            return None
        return tuple(d)

    def expr(self, o):
        return ", ".join(f"{p}이 {x}개" for p, x in zip(PLACES, o) if x) + "인 수"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        d = dict.fromkeys(PLACES, 0)
        for p, x in self.RX_P.findall(m.group(1)):
            d[int(p)] = int(x)
        return tuple(d[p] for p in PLACES) if d[10000] else None

    def correct(self, o):
        return str(sum(p * x for p, x in zip(PLACES, o)))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"parts": ", ".join(f"{p}이 {x}개" for p, x in zip(PLACES, o) if x)}


class CmpBig(Op):  # [4수01-02]
    name = "cmp_big"
    choice = True
    L = {"train": (5, 6), "test": (7, 8)}
    contexts = {"train": ["사람", "자동차", "책", "나무"], "test": ["꽃", "버스"]}
    templates = {
        "train": {"T01": "한 마을에는 {c}이(가) {x}, 다른 마을에는 {y} 있어요. 어느 마을이 더 많을까요?",
                  "T02": "어제 {c} {x}, 오늘 {y}을(를) 셌어요. 어느 날이 더 많을까요?",
                  "T03": "{c}이(가) 가 공원에 {x}, 나 공원에 {y} 있어요. 어디가 더 많을까요?",
                  "T04": "두 나라의 {c} 수는 {x}과(와) {y}예요. 어느 쪽이 더 많을까요?"},
        "test": {"T05": "한 학교에는 {c}이(가) {x}, 다른 학교에는 {y} 있어요. 어느 학교가 더 많을까요?",
                 "T06": "{c}을(를) 아침에 {x}, 저녁에 {y} 셌어요. 언제가 더 많을까요?"},
    }
    RX = re.compile(r"(?<![\d.])(\d{4,})\s*(?:과|와|,|하고)\s*(\d{4,})\s*(?:중|가운데)")

    def gen(self, split, rng):
        lens = self.L[split]
        x = rint(rng, 10 ** (rng.choice(lens) - 1), 10 ** lens[1] - 1)
        y = rint(rng, 10 ** (rng.choice(lens) - 1), 10 ** lens[1] - 1)
        if len(str(x)) not in lens or len(str(y)) not in lens or x == y:
            return None
        return (x, y)

    def expr(self, o):
        return fix_josa(f"{o[0]}과(와) {o[1]} 중 더 큰 수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m and m.group(1) != m.group(2) else None

    def correct(self, o):
        return str(max(o))

    def in_split(self, o, s):
        return all(len(str(v)) in self.L[s] for v in o)

    def fields(self, o):
        return {"x": f"{o[0]:,}".replace(",", ""), "y": o[1]}


class Mul21(Op):  # [4수01-04]
    name = "mul21"
    R = {"train": (12, 49), "test": (50, 99)}
    contexts = {"train": ["사탕", "연필", "색종이", "구슬"], "test": ["단추", "젤리"]}
    templates = {
        "train": {"T01": "한 상자에 {c}이(가) {a}개씩 들어 있어요. {b}상자에는 모두 몇 개일까요?",
                  "T02": "{c}을(를) 하루에 {a}개씩 {b}일 모았어요. 모두 몇 개일까요?",
                  "T03": "친구 {b}명에게 {c}을(를) {a}개씩 주려면 몇 개가 있어야 할까요?",
                  "T04": "{c} {a}개짜리 묶음이 {b}개 있어요. 모두 몇 개일까요?"},
        "test": {"T05": "{c}이(가) 한 봉지에 {a}개씩 {b}봉지 있어요. 모두 몇 개일까요?",
                 "T06": "한 줄에 {c}을(를) {a}개씩 {b}줄 놓았어요. 모두 몇 개일까요?"},
    }
    RX = re.compile(r"(?<![\d./])(\d{2})\s*[×xX\*]\s*(\d)(?![\d./])")

    def gen(self, split, rng):
        a, b = rint(rng, *self.R[split]), rint(rng, 2, 9)
        return (a, b) if (a % 10) * b >= 10 else None

    def expr(self, o):
        return f"{o[0]} × {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return str(o[0] * o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class DivExact(Op):  # [4수01-05]
    name = "div_exact"
    R = {"train": (2, 6), "test": (7, 9)}  # 나누는 수
    contexts = {"train": ["사탕", "쿠키", "연필", "풍선"], "test": ["귤", "젤리"]}
    templates = {
        "train": {"T01": "{c} {a}개를 {b}명에게 같게 나눠 주면 한 명에 몇 개씩일까요?",
                  "T02": "{c} {a}개를 {b}개씩 봉지에 담으면 몇 봉지가 될까요?",
                  "T03": "{c} {a}개를 접시 {b}개에 같게 놓으면 한 접시에 몇 개일까요?",
                  "T04": "{c} {a}개를 한 사람에게 {b}개씩 주면 몇 명에게 줄 수 있을까요?"},
        "test": {"T05": "{c} {a}개를 상자 {b}개에 같게 넣으면 한 상자에 몇 개일까요?",
                 "T06": "{c} {a}개를 {b}개씩 묶으면 몇 묶음일까요?"},
    }
    RX = re.compile(r"(?<![\d./])(\d+)\s*÷\s*(\d+)(?![\d./])")

    def gen(self, split, rng):
        b, q = rint(rng, *self.R[split]), rint(rng, 2, 9)
        return (b * q, b)

    def expr(self, o):
        return f"{o[0]} ÷ {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if 1 < b < 10 and a % b == 0 and a > b else None

    def correct(self, o):
        return str(o[0] // o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[1] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class Div2(Op):  # [4수01-07]
    name = "div2"
    R = {"train": (11, 29), "test": (31, 69)}  # 나누는 수
    contexts = {"train": ["사탕", "연필", "색종이", "쿠키"], "test": ["귤", "구슬"]}
    templates = {
        "train": {"T01": "{c} {a}개를 {b}개씩 상자에 담으면 몇 상자가 되고 몇 개가 남을까요?",
                  "T02": "{c} {a}개를 {b}명에게 같게 나누면 한 명에 몇 개씩이고 몇 개가 남을까요?",
                  "T03": "{c} {a}개를 {b}개씩 묶으면 몇 묶음이고 몇 개가 남을까요?",
                  "T04": "{c} {a}개를 한 봉지에 {b}개씩 넣으면 몇 봉지이고 몇 개가 남을까요?"},
        "test": {"T05": "{c} {a}개를 바구니 {b}개에 같게 나누면 한 바구니에 몇 개씩이고 몇 개가 남을까요?",
                 "T06": "{c} {a}개를 {b}개씩 담으면 몇 묶음이 되고 몇 개가 남을까요?"},
    }
    RX = re.compile(r"(?<![\d./])(\d{2,3})\s*÷\s*(\d{2})(?![\d./])")

    def gen(self, split, rng):
        b, q = rint(rng, *self.R[split]), rint(rng, 2, 9)
        r = rint(rng, 1, b - 1)
        a = b * q + r
        return (a, b) if 100 <= a <= 999 else None

    def expr(self, o):
        return f"{o[0]} ÷ {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        return (a, b) if a > b >= 10 else None

    def correct(self, o):
        q, r = divmod(*o)
        return f"{q}…{r}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[1] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


def round_h(n: int) -> int:
    return (n + 50) // 100 * 100


class Estimate(Op):  # [4수01-08]
    name = "estimate"
    R = {"train": (101, 499), "test": (501, 999)}
    contexts = {"train": ["사탕", "공책", "연필", "색종이"], "test": ["귤", "쿠키"]}
    templates = {
        "train": {"T01": "가게에 {c}이(가) {a}개, 학교에 {b}개 있어요. 모두 어림하면 몇백 개일까요?",
                  "T02": "{c}을(를) 어제 {a}개, 오늘 {b}개 팔았어요. 어림하면 모두 몇백 개일까요?",
                  "T03": "우리 학교 {c}은(는) {a}개, 옆 학교는 {b}개예요. 모두 어림하면 몇백 개일까요?",
                  "T04": "{c} {a}개와 {b}개를 한 상자에 담으면 어림하여 몇백 개일까요?"},
        "test": {"T05": "{c}을(를) 1반이 {a}개, 2반이 {b}개 모았어요. 어림하면 모두 몇백 개일까요?",
                 "T06": "{c}이(가) 버스 하나에 {a}개, 다른 버스에 {b}개 있어요. 어림하면 모두 몇백 개일까요?"},
    }
    RX = re.compile(r"(?<![\d.])(\d{3})\s*\+\s*(\d{3})\s*(?:을|를)?\s*몇\s*백")

    def gen(self, split, rng):
        a, b = rint(rng, *self.R[split]), rint(rng, *self.R[split])
        ra, rb = a % 100, b % 100
        if 0 in (ra, rb):
            return None
        if (ra >= 50) == (rb >= 50):
            return None
        return (a, b)

    def expr(self, o):
        return fix_josa(f"{o[0]} + {o[1]}을(를) 몇백으로 어림")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return str(round_h(o[0]) + round_h(o[1]))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= v <= hi for v in o)

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class FracPart(Op):  # [4수01-09]
    name = "frac_part"
    R = {"train": (3, 10), "test": (11, 16)}
    contexts = C_FOOD
    templates = {
        "train": {"T01": "{c}을(를) 같게 {d}조각으로 나눠서 {n}조각을 먹었어요. 먹은 것은 전체의 얼마일까요?",
                  "T02": "{c} 하나를 {d}조각으로 같게 잘랐어요. 그중 {n}조각을 친구에게 주면 전체의 얼마일까요?",
                  "T03": "{c}이(가) 같은 {d}조각으로 나뉘어 있어요. 내가 {n}조각을 받으면 전체의 얼마일까요?",
                  "T04": "{c}을(를) {d}조각으로 같게 나눴어요. {n}조각을 동생에게 주면 전체의 얼마일까요?"},
        "test": {"T05": "{c} 한 개를 {d}조각으로 같게 나눠 {n}조각을 접시에 담았어요. 전체의 얼마일까요?",
                 "T06": "{c}을(를) 같게 {d}조각 내서 {n}조각을 먹었어요. 전체의 얼마를 먹었을까요?"},
    }
    RX = re.compile(r"(\d+)\s*조각\s*중\s*(\d+)\s*조각")

    def gen(self, split, rng):
        d = rint(rng, *self.R[split])
        return (d, rint(rng, 1, d - 1))

    def expr(self, o):
        return f"{o[0]}조각 중 {o[1]}조각"

    def parse(self, text):
        # v5d: 질문 문장에서만 읽고, 분자·분모만 묻는 질문은 문제로 보지 않는다
        sents = [x for x in re.split(r"(?<=[.!?~])\s+", text.strip()) if x]
        qs = [x for x in sents if "?" in x]
        q = qs[-1] if qs else text
        if re.search(r"분자|분모|위에|아래에|위 숫자|아래 숫자", q):
            return None
        # v5f: "많을까요, 적을까요?" 같은 고르기 질문은 분수 문제로 보지 않는다
        if re.search(r"(많을까|적을까|클까|작을까|길까|짧을까)", q):
            return None
        m = last_match(self.RX, q, False)
        if not m:
            return None
        d, n = int(m.group(1)), int(m.group(2))
        return (d, n) if 0 < n < d else None

    def correct(self, o):
        return f"{o[1]}/{o[0]}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"d": o[0], "n": o[1]}


class ToMixed(Op):  # [4수01-10]
    name = "to_mixed"
    R = {"train": (2, 6), "test": (7, 10)}
    contexts = C_FOOD
    templates = {
        "train": {"T01": "{c} 한 판을 {d}조각으로 나눠요. {n}조각이 있으면 몇 판과 몇 조각일까요?",
                  "T02": "{c}이(가) 1/{d}조각씩 {n}개 있어요. 모두 몇과 몇 분의 몇일까요?",
                  "T03": "{c}이(가) 1/{d}만큼씩 있는 접시가 {n}개예요. 모으면 얼마일까요?",
                  "T04": "{c}을(를) 1/{d}씩 {n}번 먹었어요. 모두 얼마를 먹었을까요?"},
        "test": {"T05": "{c} 하나를 {d}조각으로 잘라요. {n}조각은 몇 개와 몇 조각일까요?",
                 "T06": "{c} 1/{d}조각이 {n}개 있어요. 대분수로 나타내면 얼마일까요?"},
    }
    RX = re.compile(r"(\d+)\s*/\s*(\d+)\s*(?:을|를)?\s*대분수로")

    def gen(self, split, rng):
        d = rint(rng, *self.R[split])
        n = rint(rng, d + 1, 4 * d - 1)
        return (n, d) if n % d else None

    def expr(self, o):
        return fix_josa(f"{o[0]}/{o[1]}을(를) 대분수로")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        n, d = int(m.group(1)), int(m.group(2))
        return (n, d) if n > d > 1 and n % d else None

    def correct(self, o):
        q, r = divmod(*o)
        return mixed(q, r, o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[1] <= hi

    def fields(self, o):
        return {"n": o[0], "d": o[1]}


_FR = r"\d+\s*/\s*\d+"


def _fr(s):
    a, b = s.replace(" ", "").split("/")
    return (int(a), int(b))


class FracCmp(Op):  # [4수01-11], [6수01-07]
    choice = True
    RX = re.compile(rf"({_FR})\s*(?:과|와|,|하고)\s*({_FR})\s*(?:중|가운데)")
    contexts = C_FOOD

    def expr(self, o):
        (a, b), (c, d) = o
        return fix_josa(f"{a}/{b}과(와) {c}/{d} 중 더 큰 수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        x, y = _fr(m.group(1)), _fr(m.group(2))
        if 0 in (x[1], y[1]) or Fraction(*x) == Fraction(*y):
            return None
        return (x, y)

    def correct(self, o):
        x, y = o
        return "{}/{}".format(*(x if Fraction(*x) > Fraction(*y) else y))

    def fields(self, o):
        return {"x": "{}/{}".format(*o[0]), "y": "{}/{}".format(*o[1])}


class FracCmpUnit(FracCmp):  # [4수01-11]
    name = "frac_cmp_unit"
    R = {"train": (2, 9), "test": (10, 20)}
    templates = {
        "train": {"T01": "{c}을(를) 나는 {x}, 동생은 {y}만큼 먹었어요. 누가 더 많이 먹었을까요?",
                  "T02": "{c} {x}과(와) {c} {y} 중 어느 쪽이 더 많을까요?",
                  "T03": "한 접시에 {c} {x}, 다른 접시에 {y}이(가) 있어요. 어느 접시가 더 많을까요?",
                  "T04": "{c}을(를) 아침에 {x}, 저녁에 {y}만큼 팔았어요. 언제 더 많이 팔았을까요?"},
        "test": {"T05": "{c}을(를) 언니는 {x}, 나는 {y}만큼 받았어요. 누가 더 많이 받았을까요?",
                 "T06": "{c} {x}과(와) {y} 중 더 큰 조각은 어느 것일까요?"},
    }

    def gen(self, split, rng):
        lo, hi = self.R[split]
        if rng.random() < 0.5:
            b, d = rint(rng, lo, hi), rint(rng, lo, hi)
            return ((1, b), (1, d)) if b != d else None
        d = rint(rng, max(lo, 3), hi)
        a, c = rint(rng, 1, d - 1), rint(rng, 1, d - 1)
        return ((a, d), (c, d)) if a != c and not (a == 1 and c == 1) else None

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= f[1] <= hi for f in o)


class Dec10(Op):  # [4수01-12]
    name = "dec10"
    R = {"train": (1, 5), "test": (6, 9)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}이(가) {a}L와 {n}/10L 있어요. 소수로 나타내면 몇 L일까요?",
                  "T02": "{c} {a}병과 {n}/10병이 있어요. 소수로 쓰면 얼마일까요?",
                  "T03": "{c}을(를) {a}컵과 {n}/10컵 마셨어요. 소수로 나타내 볼까요?",
                  "T04": "통에 든 {c}은(는) {a}L와 {n}/10L예요. 소수로 몇 L일까요?"},
        "test": {"T05": "{c}의 길이가 {a}m와 {n}/10m예요. 소수로 나타내면 몇 m일까요?",
                 "T06": "{c}을(를) {a}m와 {n}/10m 샀어요. 소수로 몇 m일까요?"},
    }
    RX = re.compile(r"(\d+)\s*[과와]\s*(\d)\s*/\s*10\s*(?:을|를)?\s*소수로")

    def gen(self, split, rng):
        return (rint(rng, *self.R[split]), rint(rng, 1, 9))

    def expr(self, o):
        return fix_josa(f"{o[0]}과(와) {o[1]}/10을(를) 소수로")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return f"{o[0]}.{o[1]}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "n": o[1]}


class DecPlace(Op):  # [4수01-13]
    name = "dec_place"
    R = {"train": (1, 4), "test": (5, 9)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}이(가) {x}L 있어요. 이 수에서 숫자 {d}은(는) 얼마를 나타낼까요?",
                  "T02": "컵에 든 {c}은(는) {x}L예요. 숫자 {d}은(는) 얼마만큼일까요?",
                  "T03": "{c} {x}L를 마셨어요. 여기서 {d}은(는) 얼마를 뜻할까요?",
                  "T04": "{c}을(를) {x}L 샀어요. 숫자 {d}이(가) 나타내는 값은 무엇일까요?"},
        "test": {"T05": "{c}의 길이가 {x}m예요. 숫자 {d}은(는) 얼마를 나타낼까요?",
                 "T06": "{c} {x}m에서 숫자 {d}이(가) 뜻하는 값은 얼마일까요?"},
    }
    RX = re.compile(r"(\d+\.\d+)\s*(?:[a-zA-Z]+)?\s*에서\s*(?:숫자\s*)?(\d)\s*(?:은|는|이|가)?\s*(?:나타내|얼마|뜻|무엇|몇)")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        ds = rng.sample([x for x in range(1, 10) if x != a], 3)
        pos = rng.choice([2, 3])
        return (f"{a}.{''.join(map(str, ds))}", pos)

    def _digit(self, o):
        return int(o[0].split(".")[1][o[1] - 1])

    def expr(self, o):
        return fix_josa(f"{o[0]}에서 숫자 {self._digit(o)}이(가) 나타내는 수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        x, d = m.group(1), m.group(2)
        frac = x.split(".")[1]
        if frac.count(d) != 1 or d in x.split(".")[0]:
            return None
        return (x, frac.index(d) + 1)

    def correct(self, o):
        return fmt_dec(Fraction(self._digit(o), 10 ** o[1]))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= int(o[0].split(".")[0]) <= hi

    def fields(self, o):
        return {"x": o[0], "d": self._digit(o)}


class DecCmp(Op):  # [4수01-14]
    name = "dec_cmp"
    choice = True
    R = {"train": (0, 4), "test": (5, 9)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}이(가) 한 병에 {x}L, 다른 병에 {y}L 있어요. 어느 병이 더 많을까요?",
                  "T02": "나는 {c}을(를) {x}L, 동생은 {y}L 마셨어요. 누가 더 많이 마셨을까요?",
                  "T03": "{c} 두 컵에 {x}L와 {y}L가 있어요. 어느 컵이 더 많을까요?",
                  "T04": "{c}을(를) 어제 {x}L, 오늘 {y}L 샀어요. 언제 더 많이 샀을까요?"},
        "test": {"T05": "{c} {x}m와 {y}m 중 어느 쪽이 더 길까요?",
                 "T06": "{c}이(가) 한 상자에 {x}m, 다른 상자에 {y}m 있어요. 어느 쪽이 더 길까요?"},
    }
    RX = re.compile(r"(\d+\.\d+)\s*(?:과|와|,|하고)\s*(\d+\.\d+)\s*(?:중|가운데)")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        x = f"{a}.{rint(rng, 1, 9)}"
        y = f"{a}.{rint(rng, 10, 99)}"
        if y.endswith("0") or Fraction(x) == Fraction(y):
            return None
        return (x, y) if rng.random() < 0.5 else (y, x)

    def expr(self, o):
        return fix_josa(f"{o[0]}과(와) {o[1]} 중 더 큰 수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m or Fraction(m.group(1)) == Fraction(m.group(2)):
            return None
        return (m.group(1), m.group(2))

    def correct(self, o):
        return max(o, key=Fraction)

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= int(v.split(".")[0]) <= hi for v in o)

    def fields(self, o):
        return {"x": o[0], "y": o[1]}


class MixedAdd(Op):  # [4수01-15]
    name = "mixed_add"
    R = {"train": (3, 8), "test": (9, 12)}
    W = {"train": (1, 4), "test": (5, 9)}
    contexts = {"train": ["피자", "케이크", "색종이", "초콜릿"], "test": ["수박", "김밥"]}
    templates = {
        "train": {"T01": "{c}을(를) 어제 {x}, 오늘 {y}만큼 먹었어요. 모두 얼마나 먹었을까요?",
                  "T02": "{c}이(가) 나에게 {x}, 동생에게 {y}만큼 있어요. 모두 얼마일까요?",
                  "T03": "{c} {x}에 {y}을(를) 더 샀어요. 모두 얼마일까요?",
                  "T04": "{c}을(를) 아침에 {x}, 저녁에 {y}만큼 썼어요. 모두 얼마나 썼을까요?"},
        "test": {"T05": "{c}을(를) {x}만큼 자르고 {y}만큼 더 잘랐어요. 모두 얼마일까요?",
                 "T06": "{c} {x}에 {y}을(를) 더하면 얼마일까요?"},
    }
    RX = re.compile(r"(\d+)\s*[과와]\s*(\d+)\s*/\s*(\d+)\s*\+\s*(\d+)\s*[과와]\s*(\d+)\s*/\s*(\d+)")

    def gen(self, split, rng):
        d = rint(rng, *self.R[split])
        a, c = rint(rng, *self.W[split]), rint(rng, *self.W[split])
        b, e = rint(rng, 1, d - 1), rint(rng, 1, d - 1)
        return (a, b, c, e, d) if b + e > d else None

    def expr(self, o):
        a, b, c, e, d = o
        return f"{mixed(a, b, d)} + {mixed(c, e, d)}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        a, b, d1, c, e, d2 = map(int, m.groups())
        return (a, b, c, e, d1) if d1 == d2 and b < d1 and e < d1 else None

    def correct(self, o):
        a, b, c, e, d = o
        w, n = divmod(a * d + b + c * d + e, d)
        return mixed(w, n, d)

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[4] <= hi

    def fields(self, o):
        a, b, c, e, d = o
        return {"x": mixed(a, b, d), "y": mixed(c, e, d)}


class DecAdd(Op):  # [4수01-16]
    name = "dec_add"
    R = {"train": (1, 4), "test": (5, 9)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}이(가) {x}L 있었는데 {y}L를 더 넣었어요. 모두 몇 L일까요?",
                  "T02": "나는 {c}을(를) {x}L, 동생은 {y}L 마셨어요. 모두 몇 L일까요?",
                  "T03": "{c} {x}L와 {y}L를 한 통에 담으면 몇 L일까요?",
                  "T04": "{c}을(를) 어제 {x}L, 오늘 {y}L 샀어요. 모두 몇 L일까요?"},
        "test": {"T05": "{c} {x}m에 {y}m를 더 붙이면 몇 m일까요?",
                 "T06": "{c}이(가) 두 통에 {x}m, {y}m 있어요. 모두 몇 m일까요?"},
    }
    RX = re.compile(r"(\d+\.\d+)\s*\+\s*(\d+\.\d+)")

    def gen(self, split, rng):
        x = f"{rint(rng, *self.R[split])}.{rint(rng, 1, 9)}"
        y = f"{rint(rng, *self.R[split])}.{rint(rng, 11, 99)}"
        if y.endswith("0"):
            return None
        return (x, y) if rng.random() < 0.5 else (y, x)

    def expr(self, o):
        return f"{o[0]} + {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return (m.group(1), m.group(2)) if m else None

    def correct(self, o):
        return fmt_dec(Fraction(o[0]) + Fraction(o[1]))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= int(v.split(".")[0]) <= hi for v in o)

    def fields(self, o):
        return {"x": o[0], "y": o[1]}


# ================================================================ 5~6학년
_TOK = re.compile(r"\d+|[+\-−–×÷()]")


def _tokens(s):
    out = []
    for t in _TOK.findall(s):
        out.append({"−": "-", "–": "-"}.get(t, t))
    return tuple(out)


def eval_tokens(toks, mode="normal"):
    """mode: normal(곱셈·나눗셈 먼저, 괄호 먼저) / ltr(괄호만 먼저, 나머지는 앞에서부터) / noparen(괄호 무시)."""
    toks = list(toks)
    if mode == "noparen":
        toks = [t for t in toks if t not in "()"]
        mode = "normal"
    pos = 0

    def atom():
        nonlocal pos
        t = toks[pos]
        if t == "(":
            pos += 1
            v = expr_()
            pos += 1  # ')'
            return v
        pos += 1
        return Fraction(int(t))

    def apply(v, op, w):
        if op == "+":
            return v + w
        if op == "-":
            return v - w
        if op == "×":
            return v * w
        if w == 0:
            raise ZeroDivisionError
        return v / w

    if mode == "ltr":
        def expr_():
            nonlocal pos
            v = atom()
            while pos < len(toks) and toks[pos] in "+-×÷":
                op = toks[pos]
                pos += 1
                v = apply(v, op, atom())
            return v
    else:
        def term():
            nonlocal pos
            v = atom()
            while pos < len(toks) and toks[pos] in "×÷":
                op = toks[pos]
                pos += 1
                v = apply(v, op, atom())
            return v

        def expr_():
            nonlocal pos
            v = term()
            while pos < len(toks) and toks[pos] in "+-":
                op = toks[pos]
                pos += 1
                v = apply(v, op, term())
            return v
    return expr_()


def tok_str(toks):
    s = ""
    for t in toks:
        if t in "+-×÷":
            s += f" {'−' if t == '-' else t} "
        else:
            s += t
    return s


class MixOrder(Op):  # [6수01-01]
    name = "mix_order"
    R = {"train": (10, 40), "test": (41, 80)}
    contexts = {"train": ["사탕", "공책", "연필", "쿠키"], "test": ["귤", "젤리"]}
    templates = {
        "train": {"T01": "{c}을(를) 계산하는 식 {e}을(를) 계산해 볼까요?",
                  "T02": "가게에서 {c}을(를) 사는 문제를 식으로 쓰면 {e}예요. 얼마일까요?",
                  "T03": "{c} 개수를 나타낸 식 {e}의 값은 얼마일까요?",
                  "T04": "친구가 {c} 문제를 식 {e}으로(로) 썼어요. 계산하면 얼마일까요?"},
        "test": {"T05": "{c} 개수를 세는 식 {e}을(를) 계산하면 얼마일까요?",
                 "T06": "{c} 상자 문제를 식으로 쓰면 {e}예요. 값은 얼마일까요?"},
    }
    FORMS = ["a+b×c", "a-b×c", "a+b÷c", "a-b÷c", "(a+b)×c", "(a-b)×c", "c×(a-b)", "(a+b)÷c"]
    RX = re.compile(r"[\d(][\d\s+\-−–×÷()]*\d\)?")

    def gen(self, split, rng):
        f = rng.choice(self.FORMS)
        a, b, c = rint(rng, *self.R[split]), rint(rng, 2, 9), rint(rng, 2, 9)
        if "÷" in f:
            if f == "(a+b)÷c":
                ds = [k for k in range(2, 10) if (a + b) % k == 0]
                if not ds:
                    return None
                c = rng.choice(ds)
            else:
                b = c * rint(rng, 2, 9)
        s = "".join(str({"a": a, "b": b, "c": c}.get(ch, ch)) for ch in f)
        toks = _tokens(s)
        try:
            vals = [eval_tokens(toks, m) for m in ("normal", "ltr", "noparen")]
        except ZeroDivisionError:
            return None
        if any(v < 0 or v.denominator != 1 for v in vals):
            return None
        return toks if self.in_split(toks, split) else None

    def expr(self, o):
        return tok_str(o)

    def parse(self, text):
        best = None
        for m in self.RX.finditer(text):
            if not unsolved(text, m):
                continue
            toks = _tokens(m.group(0))
            if sum(t in "+-×÷" for t in toks) >= 2 and toks.count("(") == toks.count(")"):
                try:
                    eval_tokens(toks)
                except (ZeroDivisionError, IndexError):
                    continue
                best = toks
        return best

    def correct(self, o):
        return str(int(eval_tokens(o)))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        nums = [int(t) for t in o if t.isdigit()]
        big = [n for n in nums if n >= 10]  # 두 자리 수는 모두 그 split 범위 안 (한 자리 수는 공통)
        return bool(big) and all(lo <= n <= hi for n in big)

    def fields(self, o):
        return {"e": tok_str(o)}


class RangeCount(Op):  # [6수01-02]
    name = "range_count"
    R = {"train": (1, 49), "test": (50, 99)}
    contexts = {"train": ["학생", "사과", "공책", "연필"], "test": ["귤", "버스"]}
    templates = {
        "train": {"T01": "{c}마다 수 카드를 붙였어요. {a} {lo} {b} {hi}인 카드만 골라요. 모두 몇 장일까요?",
                  "T02": "{c} 수 카드 중에서 {a} {lo} {b} {hi}인 카드를 모아요. 몇 장일까요?",
                  "T03": "{c} 수 카드가 1부터 100까지 있어요. {a} {lo} {b} {hi}인 카드는 몇 장일까요?",
                  "T04": "{c} 수 카드에서 {a} {lo} {b} {hi}인 수만 골라요. 몇 장일까요?"},
        "test": {"T05": "{c} 수 카드 중 {a} {lo} {b} {hi}인 것은 몇 장일까요?",
                 "T06": "{c} 수 카드에서 {a} {lo} {b} {hi}인 자연수는 몇 개일까요?"},
    }
    RX = re.compile(r"(\d+)\s*(이상|초과)\s*(\d+)\s*(이하|미만)")

    def gen(self, split, rng):
        a = rint(rng, *self.R[split])
        b = a + rint(rng, 3, 12)
        return (a, rng.choice(["이상", "초과"]), b, rng.choice(["이하", "미만"]))

    def expr(self, o):
        return f"{o[0]} {o[1]} {o[2]} {o[3]}인 자연수의 개수"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        a, lo, b, hi = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
        return (a, lo, b, hi) if b > a else None

    @staticmethod
    def count(a, lo, b, hi):
        return sum(1 for x in range(1, 200) if (x >= a if lo == "이상" else x > a) and (x <= b if hi == "이하" else x < b))

    def correct(self, o):
        return str(self.count(*o))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "lo": o[1], "b": o[2], "hi": o[3]}


PLACE_UNIT = {"십": 10, "백": 100, "천": 1000}


def round_mode(n, mode, place):
    u = PLACE_UNIT[place]
    if mode == "버림":
        return n // u * u
    if mode == "올림":
        return -(-n // u) * u
    return (n + u // 2) // u * u


class Rounding(Op):  # [6수01-03]
    name = "rounding"
    R = {"train": (1000, 4999), "test": (5000, 9999)}
    contexts = {"train": ["사람", "사과", "공책", "연필"], "test": ["귤", "버스"]}
    templates = {
        # v5h: 소재마다 세는 말(명·대·개)을 맞춘다 ("사람을 4400개 담으려고" 같은 어색한 꼴 없앰)
        "train": {"T01": "오늘 {c}을(를) {n}{u} 세었어요. {mode}하여 {place}의 자리까지 나타내면 얼마일까요?",
                  "T02": "{c}이(가) {n}{u} 왔어요. {mode}하여 {place}의 자리까지 나타내 볼까요?",
                  "T03": "{c}이(가) 모두 {n}{u} 있어요. {mode}하여 {place}의 자리까지 쓰면 얼마일까요?",
                  "T04": "{c} {n}{u}을(를) {mode}하여 {place}의 자리까지 나타내면 몇 {u}일까요?"},
        "test": {"T05": "{c}이(가) {n}{u} 있어요. {mode}하여 {place}의 자리까지 나타내면 얼마일까요?",
                 "T06": "{c} {n}{u}을(를) {place}의 자리까지 {mode}하면 얼마일까요?"},
    }
    RX = re.compile(r"(\d+)\s*(?:을|를)?\s*(반올림|올림|버림)하여\s*(십|백|천)의\s*자리까지")

    def gen(self, split, rng):
        n = rint(rng, *self.R[split])
        mode = rng.choice(["반올림", "반올림", "올림", "버림"])
        place = rng.choice(["십", "백"])
        if mode == "올림" and rng.random() < 0.6:
            u = PLACE_UNIT[place]
            n = n // u * u
        if mode == "반올림" and rng.random() < 0.6 and place == "백":
            n = n // 100 * 100 + 40 + rng.choice([5, 6, 7, 8, 9])
        lo, hi = self.R[split]
        return (n, mode, place) if lo <= n <= hi else None

    def expr(self, o):
        return fix_josa(f"{o[0]}을(를) {o[1]}하여 {o[2]}의 자리까지 나타낸 수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), m.group(2), m.group(3)) if m else None

    def correct(self, o):
        return str(round_mode(*o))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"n": o[0], "mode": o[1], "place": o[2]}

    UNIT = {"사람": "명", "버스": "대"}

    def word(self, template, context, o):
        return fix_josa(template.format(c=context, u=self.UNIT.get(context, "개"), **self.fields(o)))


class Gcd(Op):  # [6수01-04]
    name = "gcd"
    R = {"train": (4, 40), "test": (41, 99)}
    contexts = {"train": ["사탕", "연필", "공책", "쿠키"], "test": ["귤", "젤리"]}
    templates = {
        "train": {"T01": "{c} {a}개와 {b}개를 남지 않게 같게 나눠 주려고 해요. 가장 많은 사람에게 나눠 주면 몇 명일까요?",
                  "T02": "{c} {a}개와 {b}개를 가장 많은 봉지에 같게 나눠요. 봉지는 몇 개일까요?",
                  "T03": "{c} {a}개와 {b}개를 같게 나눠 담을 수 있는 가장 많은 상자 수는 몇일까요?",
                  "T04": "{c} {a}개와 {b}개를 남지 않게 같게 나누면 가장 많은 사람 수는 몇 명일까요?"},
        "test": {"T05": "{c} {a}개, {b}개를 같게 나눠 줄 수 있는 가장 많은 사람 수는 몇 명일까요?",
                 "T06": "{c} {a}개와 {b}개를 남지 않게 나눠 담을 가장 많은 바구니 수는 몇일까요?"},
    }
    RX = re.compile(r"(\d+)\s*(?:과|와|,)\s*(\d+)\s*(?:의)?\s*최대공약수")

    def gen(self, split, rng):
        a, b = rint(rng, *self.R[split]), rint(rng, *self.R[split])
        return (a, b) if a < b else None

    def expr(self, o):
        return fix_josa(f"{o[0]}과(와) {o[1]}의 최대공약수")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m else None

    def correct(self, o):
        return str(math.gcd(*o))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= v <= hi for v in o)

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class Lcm(Gcd):  # [6수01-05]
    name = "lcm"
    R = {"train": (4, 24), "test": (25, 48)}
    templates = {
        "train": {"T01": "{c}을(를) {a}개씩 묶어도, {b}개씩 묶어도 남지 않게 하려면 가장 적게 몇 개가 있어야 할까요?",
                  "T02": "{c}을(를) {a}개씩 놓은 줄과 {b}개씩 놓은 줄이 있어요. 두 줄의 개수가 처음 같아지는 수는 몇일까요?",
                  "T03": "{c} 상자를 {a}개씩, {b}개씩 쌓아 같은 높이를 처음 만들면 몇 개 높이일까요?",
                  "T04": "{a}개씩 또는 {b}개씩 남지 않게 나눌 수 있는 {c}의 가장 적은 개수는 몇일까요?"},
        "test": {"T05": "{c}을(를) {a}개씩도, {b}개씩도 남지 않게 묶으려면 가장 적게 몇 개일까요?",
                 "T06": "버스가 {a}분마다, {b}분마다 와요. 같이 온 뒤 다시 같이 오는 건 몇 분 뒤일까요?"},
    }
    RX = re.compile(r"(\d+)\s*(?:과|와|,)\s*(\d+)\s*(?:의)?\s*최소공배수")

    def gen(self, split, rng):
        a, b = rint(rng, *self.R[split]), rint(rng, *self.R[split])
        return (a, b) if a < b and b % a and math.gcd(a, b) > 1 else None

    def expr(self, o):
        return fix_josa(f"{o[0]}과(와) {o[1]}의 최소공배수")

    def correct(self, o):
        return str(math.lcm(*o))


class EquivFrac(Op):  # [6수01-06]
    name = "equiv_frac"
    R = {"train": (2, 6), "test": (7, 12)}
    contexts = C_FOOD
    templates = {
        "train": {"T01": "{c}의 {n}/{d}은(는) {D}조각으로 나누면 몇 조각과 같을까요?",
                  "T02": "{c}을(를) {d}조각 중 {n}조각 먹었어요. {D}조각으로 나눴다면 몇 조각일까요?",
                  "T03": "{c} {n}/{d}과(와) 크기가 같은 분수를 분모 {D}로 만들어 볼까요?",
                  "T04": "{c}의 {n}/{d}만큼을 {D}조각짜리로 바꾸면 몇 조각일까요?"},
        "test": {"T05": "{c} {n}/{d}의 분모를 {D}으로(로) 바꾸면 분자는 몇일까요?",
                 "T06": "{c}을(를) {d}조각 중 {n}조각 받았어요. {D}조각짜리로 바꾸면 몇 조각일까요?"},
    }
    RX = re.compile(r"(\d+)\s*/\s*(\d+)\s*=\s*[□☐ㅁ]\s*/\s*(\d+)")

    def gen(self, split, rng):
        d = rint(rng, *self.R[split])
        return (rint(rng, 1, d - 1), d, d * rint(rng, 2, 6))

    def expr(self, o):
        return f"{o[0]}/{o[1]} = □/{o[2]}"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        n, d, D = map(int, m.groups())
        return (n, d, D) if d and D % d == 0 and D > d else None

    def correct(self, o):
        n, d, D = o
        return str(n * D // d)

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[1] <= hi

    def fields(self, o):
        return {"n": o[0], "d": o[1], "D": o[2]}


class FracCmpDiff(FracCmp):  # [6수01-07]
    name = "frac_cmp_diff"
    R = {"train": (2, 9), "test": (10, 15)}
    templates = FracCmpUnit.templates

    def gen(self, split, rng):
        lo, hi = self.R[split]
        b, d = rint(rng, lo, hi), rint(rng, lo, hi)
        a, c = rint(rng, 1, b - 1), rint(rng, 1, d - 1)
        if b == d or a == c or Fraction(a, b) == Fraction(c, d):
            return None
        return ((a, b), (c, d))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= f[1] <= hi for f in o)


class WholeTimesFrac(Op):  # [6수01-09]
    name = "whole_x_frac"
    R = {"train": (3, 9), "test": (10, 15)}  # 분모
    A = {"train": (2, 5), "test": (6, 9)}
    contexts = C_FOOD
    templates = {
        "train": {"T01": "한 사람이 {c}을(를) {f}씩 먹어요. {a}명이 먹으면 모두 얼마일까요?",
                  "T02": "{c} {f}조각이 {a}개 있어요. 모두 얼마일까요?",
                  "T03": "하루에 {c}을(를) {f}만큼 먹어요. {a}일이면 모두 얼마를 먹을까요?",
                  "T04": "{c}을(를) {f}씩 {a}접시에 담았어요. 모두 얼마일까요?"},
        "test": {"T05": "{c} {f}만큼씩 {a}번 잘랐어요. 모두 얼마일까요?",
                 "T06": "{a}명이 {c}을(를) {f}씩 받았어요. 모두 얼마일까요?"},
    }
    RX = re.compile(r"(?<![\d/.])(\d+)\s*[×xX\*]\s*(\d+)\s*/\s*(\d+)")

    def gen(self, split, rng):
        d = rint(rng, *self.R[split])
        n = rint(rng, 1, d - 1)
        return (rint(rng, *self.A[split]), n, d) if math.gcd(n, d) == 1 else None

    def expr(self, o):
        return f"{o[0]} × {o[1]}/{o[2]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        a, n, d = map(int, m.groups())
        return (a, n, d) if d > 0 and a > 1 else None

    def correct(self, o):
        a, n, d = o
        return f"{a * n}/{d}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[2] <= hi

    def fields(self, o):
        return {"a": o[0], "f": f"{o[1]}/{o[2]}"}


class DivToFrac(Op):  # [6수01-10]
    name = "div_to_frac"
    R = {"train": (2, 9), "test": (10, 20)}  # 나누는 수
    contexts = {"train": ["피자", "케이크", "빵", "초콜릿"], "test": ["수박", "떡"]}
    templates = {
        "train": {"T01": "{c} {a}개를 {b}명이 같게 나눠 먹으면 한 명이 얼마를 먹을까요?",
                  "T02": "{c} {a}개를 {b}조각으로 같게 자르면 한 조각은 얼마일까요?",
                  "T03": "{c} {a}개를 {b}접시에 같게 나누면 한 접시에 얼마일까요?",
                  "T04": "{c} {a}판을 친구 {b}명이 같게 나누면 한 명이 얼마를 받을까요?"},
        "test": {"T05": "{c} {a}개를 {b}명이 같게 나누면 한 명은 얼마일까요?",
                 "T06": "{c} {a}개를 {b}명이 같게 나눠 받으면 한 명은 얼마일까요?"},
    }
    RX = re.compile(r"(\d+)\s*÷\s*(\d+)\s*(?:의)?\s*몫을\s*분수로")

    def gen(self, split, rng):
        b = rint(rng, *self.R[split])
        a = rint(rng, 2, b + 5)
        return (a, b) if a != b and a % b else None

    def expr(self, o):
        return f"{o[0]} ÷ {o[1]}의 몫을 분수로"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        return (int(m.group(1)), int(m.group(2))) if m and int(m.group(2)) else None

    def correct(self, o):
        return f"{o[0]}/{o[1]}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[1] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class FracDiv(Op):  # [6수01-11]
    name = "frac_div"
    R = {"train": (2, 6), "test": (7, 12)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c} {x}L를 {y}L씩 나누면 몇 번 나눌 수 있을까요?",
                  "T02": "{c} {x}L를 한 컵에 {y}L씩 담으면 몇 컵일까요?",
                  "T03": "{c} {x}L를 병에 {y}L씩 담으면 몇 병일까요?",
                  "T04": "{c} {x}L를 {y}L만큼씩 마시면 몇 번 마실까요?"},
        "test": {"T05": "{c} {x}m를 {y}m씩 자르면 몇 조각일까요?",
                 "T06": "{c} {x}m를 {y}m씩 나누면 몇 조각일까요?"},
    }
    RX = re.compile(rf"({_FR})\s*÷\s*({_FR})")

    def gen(self, split, rng):
        b, d = rint(rng, *self.R[split]), rint(rng, *self.R[split])
        a, c = rint(rng, 1, b - 1), rint(rng, 1, d - 1)
        if math.gcd(a, b) != 1 or math.gcd(c, d) != 1 or b == d:
            return None
        return ((a, b), (c, d))

    def expr(self, o):
        (a, b), (c, d) = o
        return f"{a}/{b} ÷ {c}/{d}"

    def parse(self, text):
        m = last_match(self.RX, text)
        if not m:
            return None
        x, y = _fr(m.group(1)), _fr(m.group(2))
        return (x, y) if x[1] and y[1] and y[0] else None

    def correct(self, o):
        (a, b), (c, d) = o
        return f"{a * d}/{b * c}"

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return all(lo <= f[1] <= hi for f in o)

    def fields(self, o):
        return {"x": "{}/{}".format(*o[0]), "y": "{}/{}".format(*o[1])}


class FracToDec(Op):  # [6수01-12]
    name = "frac_to_dec"
    D = {"train": [2, 4, 5, 20], "test": [8, 25, 40]}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}이(가) {f}L 있어요. 소수로 나타내면 몇 L일까요?",
                  "T02": "{c} {f}L를 소수로 쓰면 몇 L일까요?",
                  "T03": "{c}을(를) {f}L 마셨어요. 소수로 쓰면 얼마일까요?",
                  "T04": "컵에 든 {c}은(는) {f}L예요. 소수로 나타내 볼까요?"},
        "test": {"T05": "{c} {f}m를 소수로 나타내면 얼마일까요?",
                 "T06": "{c}이(가) {f}m 있어요. 소수로 몇 m일까요?"},
    }
    RX = re.compile(r"(\d+)\s*/\s*(\d+)\s*(?:을|를)?\s*소수로")

    def gen(self, split, rng):
        d = rng.choice(self.D[split])
        n = rint(rng, 1, 3 * d - 1 if d < 10 else d - 1)
        return (n, d) if n % d else None

    def expr(self, o):
        return fix_josa(f"{o[0]}/{o[1]}을(를) 소수로")

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        n, d = int(m.group(1)), int(m.group(2))
        if not d:
            return None
        k = d
        for p in (2, 5):
            while k % p == 0:
                k //= p
        return (n, d) if k == 1 else None

    def correct(self, o):
        return fmt_dec(Fraction(*o))

    def in_split(self, o, s):
        return o[1] in self.D[s]

    def fields(self, o):
        return {"f": f"{o[0]}/{o[1]}"}


class DecTimesWhole(Op):  # [6수01-13]
    name = "dec_x_whole"
    R = {"train": (1, 4), "test": (5, 9)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c}을(를) 하루에 {x}L씩 마셔요. {k}일이면 몇 L를 마실까요?",
                  "T02": "{c} {x}L짜리 병이 {k}개 있어요. 모두 몇 L일까요?",
                  "T03": "한 병에 {c}이(가) {x}L씩 {k}병 있어요. 모두 몇 L일까요?",
                  "T04": "{c}을(를) 컵에 {x}L씩 {k}번 담았어요. 모두 몇 L일까요?"},
        "test": {"T05": "{c} {x}m씩 {k}개를 이으면 몇 m일까요?",
                 "T06": "{c}이(가) {x}m씩 {k}묶음 있어요. 모두 몇 m일까요?"},
    }
    RX = re.compile(r"(\d+\.\d)\s*[×xX\*]\s*(\d+)(?![\d./])")

    def gen(self, split, rng):
        a, b, k = rint(rng, *self.R[split]), rint(rng, 2, 9), rint(rng, 2, 9)
        return (f"{a}.{b}", k) if b * k >= 10 else None

    def expr(self, o):
        return f"{o[0]} × {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return (m.group(1), int(m.group(2))) if m else None

    def correct(self, o):
        return fmt_dec(Fraction(o[0]) * o[1])

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= int(o[0].split(".")[0]) <= hi

    def fields(self, o):
        return {"x": o[0], "k": o[1]}


class DivToDec(Op):  # [6수01-14]
    name = "div_to_dec"
    R = {"train": (3, 30), "test": (31, 99)}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c} {a}L를 {b}명이 같게 나누면 한 명은 몇 L일까요?",
                  "T02": "{c} {a}L를 컵 {b}개에 같게 나눠 담으면 한 컵에 몇 L일까요?",
                  "T03": "{c} {a}L를 병 {b}개에 같게 담으면 한 병에 몇 L일까요?",
                  "T04": "{c} {a}L를 {b}명이 같게 나눠 받으면 한 명은 몇 L일까요?"},
        "test": {"T05": "{c} {a}m를 {b}조각으로 같게 나누면 한 조각은 몇 m일까요?",
                 "T06": "{c} {a}m를 {b}명에게 같게 나눠 주면 한 명은 몇 m일까요?"},
    }
    RX = re.compile(r"(\d+)\s*÷\s*(\d+)\s*(?:의)?\s*몫을\s*소수로")

    def gen(self, split, rng):
        b = rng.choice([2, 4, 5, 8])
        a = rint(rng, *self.R[split])
        return (a, b) if a % b and a > b else None

    def expr(self, o):
        return f"{o[0]} ÷ {o[1]}의 몫을 소수로"

    def parse(self, text):
        m = last_match(self.RX, text, False)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        if not b:
            return None
        k = b
        for p in (2, 5):
            while k % p == 0:
                k //= p
        return (a, b) if k == 1 else None

    def correct(self, o):
        return fmt_dec(Fraction(*o))

    def in_split(self, o, s):
        lo, hi = self.R[s]
        return lo <= o[0] <= hi

    def fields(self, o):
        return {"a": o[0], "b": o[1]}


class DecDiv(Op):  # [6수01-15]
    name = "dec_div"
    Y = {"train": [2, 3, 4, 5], "test": [6, 7, 8, 9]}
    contexts = C_LIQ
    templates = {
        "train": {"T01": "{c} {x}L를 {y}L씩 컵에 담으면 몇 컵일까요?",
                  "T02": "{c} {x}L를 {y}L씩 마시면 몇 번 마실까요?",
                  "T03": "{c} {x}L를 한 병에 {y}L씩 나누면 몇 병일까요?",
                  "T04": "{c} {x}L로 {y}L짜리 병을 몇 개 채울 수 있을까요?"},
        "test": {"T05": "{c} {x}m를 {y}m씩 나누면 몇 조각일까요?",
                 "T06": "{c} {x}m를 한 사람에게 {y}m씩 주면 몇 명에게 줄 수 있을까요?"},
    }
    RX = re.compile(r"(\d+\.\d+)\s*÷\s*(\d+\.\d+)")

    def gen(self, split, rng):
        y = Fraction(rng.choice([0, 1]) * 10 + rng.choice(self.Y[split]), 10)
        q = rint(rng, 2, 9)
        x = y * q
        if (x * 10).denominator != 1:
            return None
        return (fmt_dec(x) if "." in fmt_dec(x) else fmt_dec(x) + ".0", fmt_dec(y))

    def expr(self, o):
        return f"{o[0]} ÷ {o[1]}"

    def parse(self, text):
        m = last_match(self.RX, text)
        return (m.group(1), m.group(2)) if m and Fraction(m.group(2)) else None

    def correct(self, o):
        return fmt_dec(Fraction(o[0]) / Fraction(o[1]))

    def in_split(self, o, s):
        return int(o[1].split(".")[1][0]) in self.Y[s]

    def fields(self, o):
        return {"x": o[0], "y": o[1]}


OPS: dict[str, Op] = {o.name: o for o in [
    Groups10(), KorNum(), NextNum(), Compose(), CompareMore(), Add2(), AddSubRel(), ThreeNum(), BoxAdd(),
    GroupsMul(), Mul1(), BigCompose(), CmpBig(), Mul21(), DivExact(), Div2(), Estimate(), FracPart(),
    ToMixed(), FracCmpUnit(), Dec10(), DecPlace(), DecCmp(), MixedAdd(), DecAdd(), MixOrder(), RangeCount(),
    Rounding(), Gcd(), Lcm(), EquivFrac(), FracCmpDiff(), WholeTimesFrac(), DivToFrac(), FracDiv(),
    FracToDec(), DecTimesWhole(), DivToDec(), DecDiv(),
]}
