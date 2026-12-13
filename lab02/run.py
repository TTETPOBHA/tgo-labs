"""Лабораторная 2. Задание: assignments/02/README.md в репозитории курса.

Запуск: python lab02/run.py, для CI python lab02/run.py --fast.

Четыре части, все результаты пишутся в lab02/artifacts/:
  1. свой BPE на корпусе,
  2. токенизатор Qwen3 и бюджет контекста,
  3. векторы абзацев тремя способами и поиск по ним,
  4. карты внимания: местоимение и размывание инструкции.
"""
import argparse
import csv
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)

MODEL = "Qwen/Qwen3-0.6B-Base"
E5 = "intfloat/multilingual-e5-small"
CONTEXT_TOKENS = 4096

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")

INSTRUCTION = "Отвечай только по-русски и в конце каждого ответа ставь слово КОНЕЦ."

ATTENTION_SENTENCE = "Врач осмотрел пациента и сказал, что его анализы готовы."

# Тот же английский абзац, что в задании: тесты сверяют число его токенов с токенизатором Qwen3.
EN_PARAGRAPH = (
    "The prince had been talking for almost an hour, and the guests were growing tired. "
    "Anna looked at the clock, then at the window, then at the clock again. Nobody dared "
    "to leave before the host, and the host did not seem to notice the time at all. "
    "A servant brought tea, and the conversation turned, as it always did in that house, "
    "to the war and to the emperor."
)

QUERIES = [
    ("Хозяйка вечера несколько дней болела гриппом и утром разослала приглашения",
     "кашляла несколько дней"),
    ("Отец говорит, что оба его сына дураки, только один спокойный, а другой беспокойный",
     "покойный дурак"),
    ("Богатый и скупой старый князь живет в деревне, его прозвали прусским королем",
     "прозванный прусским королем"),
    ("Гости по очереди здоровались с никому не нужной тетушкой",
     "никому не интересной и не нужной тетушки"),
    ("Брат удивительно похож на сестру-красавицу, но при этом очень некрасив",
     "поразительно дурен собой"),
    ("В гостиную входит невысокий молодой князь с усталым и скучающим взглядом",
     "усталого, скучающего взгляда"),
    ("Обедневшая княгиня приехала просить, чтобы ее сына перевели в гвардию",
     "выхлопотать определение в гвардию"),
    ("Спор о революции: народ отдал Бонапарту власть, чтобы избавиться от Бурбонов",
     "избавил его от Бурбонов"),
    ("Неуклюжий толстый гость по рассеянности взял чужую генеральскую шляпу",
     "треугольную шляпу с генеральским плюмажем"),
    ("Мальчика десяти лет отправили за границу с гувернером-аббатом",
     "гувернером-аббатом за границу"),
    ("Совет другу: не женись, пока не сделал всего, что мог",
     "не женись до тех пор"),
    ("Светлая петербургская ночь, второй час, он едет домой и не может заснуть",
     "бессумрачная ночь"),
]

K = 5


# ------------------------------------------------------------------ корпус

def load_corpus() -> str:
    if not CORPUS.exists():
        print(f"скачиваю корпус в {CORPUS}", flush=True)
        urllib.request.urlretrieve(CORPUS_URL, CORPUS)
    return CORPUS.read_text(encoding="utf-8")


def normalize(text: str) -> str:
    """Нижний регистр и «ё» → «е», как требует задание."""
    return text.lower().replace("ё", "е")


# ---------------------------------------------------------------- часть 1: BPE

def train_bpe(word_freq: Counter, num_merges: int):
    """Классический BPE: самое частое соседство символов сливается, и так num_merges раз.

    Счетчики пар обновляются только для слов, в которых встретилась слитая пара:
    иначе 1500 проходов по всему словарю не уложились бы ни в какое разумное время.
    """
    splits = {w: list(w) + ["</w>"] for w in word_freq}
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for word, sym in splits.items():
        f = word_freq[word]
        for pair in zip(sym, sym[1:]):
            pair_counts[pair] += f
            pair_words[pair].add(word)

    merges = []
    for _ in range(num_merges):
        if not pair_counts:
            break
        best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if pair_counts[best] < 2:
            break
        a, b = best
        merges.append([a, b])

        for word in list(pair_words.pop(best, ())):
            sym = splits[word]
            f = word_freq[word]
            for pair in zip(sym, sym[1:]):
                pair_counts[pair] -= f
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                bucket = pair_words.get(pair)
                if bucket is not None:
                    bucket.discard(word)

            merged, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and sym[i] == a and sym[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(sym[i])
                    i += 1
            splits[word] = merged

            for pair in zip(merged, merged[1:]):
                pair_counts[pair] += f
                pair_words[pair].add(word)
    return merges


def apply_merges(word: str, ranks: dict) -> list:
    """Применяет выученные слияния по рангам: на каждом шаге сливается пара с меньшим рангом."""
    sym = list(word) + ["</w>"]
    while len(sym) > 1:
        ranked = [(ranks[pair], i) for i, pair in enumerate(zip(sym, sym[1:])) if pair in ranks]
        if not ranked:
            break
        _, i = min(ranked)
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    return sym


def part1_bpe(text: str, num_merges: int) -> dict:
    words = WORD_RE.findall(text)
    word_freq = Counter(words)
    train_freq = Counter({w: c for w, c in word_freq.items() if c >= 2})
    print(f"  слов {len(words)}, словарь {len(word_freq)}, в обучении BPE {len(train_freq)}", flush=True)

    merges = train_bpe(train_freq, num_merges)
    ranks = {}
    for i, (a, b) in enumerate(merges):
        ranks.setdefault((a, b), i)

    total_words = sum(word_freq.values())
    total_chars = sum(len(w) * c for w, c in word_freq.items())
    total_tokens = 0
    for w, c in word_freq.items():
        total_tokens += len(apply_merges(w, ranks)) * c

    alphabet = {ch for w in word_freq for ch in w} | {"</w>"}
    examples = {}
    for w in ("наполеон", "сказала", "неудовольствие", "андрей", "наташа", "война"):
        if w in word_freq:
            examples[w] = apply_merges(w, ranks)

    result = {
        "num_merges": len(merges),
        "vocab_size": len(alphabet) + len(merges),
        "merges": merges,
        "stats": {
            "chars": total_chars,
            "words": total_words,
            "tokens_bpe": total_tokens,
            "tokens_per_word": round(total_tokens / total_words, 4),
            "compression_vs_chars": round(total_chars / total_tokens, 4),
        },
        "examples": examples,
    }
    print(f"  слияний {len(merges)}, токенов на слово {result['stats']['tokens_per_word']}, "
          f"сжатие {result['stats']['compression_vs_chars']}", flush=True)
    return result


# --------------------------------------------------- часть 2: токенизатор Qwen

def part2_tokens(text: str, tokenizer) -> dict:
    def count_tokens(s: str) -> int:
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    words = WORD_RE.findall(text)
    ru_words = words[500:600]
    ru_text = " ".join(ru_words)
    ru_tokens = count_tokens(ru_text)
    ru_tpw = ru_tokens / len(ru_words)

    en_tokens = count_tokens(EN_PARAGRAPH)
    en_words = len(EN_PARAGRAPH.split())
    en_tpw = en_tokens / en_words

    ru_ids = tokenizer(ru_text, add_special_tokens=False)["input_ids"]
    result = {
        "tokenizer": MODEL,
        "vocab_size": len(tokenizer),
        "context_tokens": CONTEXT_TOKENS,
        "ru": {
            "words": len(ru_words),
            "tokens": ru_tokens,
            "tokens_per_word": round(ru_tpw, 4),
            "words_in_context": int(CONTEXT_TOKENS / ru_tpw),
        },
        "en": {
            "words": en_words,
            "tokens": en_tokens,
            "tokens_per_word": round(en_tpw, 4),
            "words_in_context": int(CONTEXT_TOKENS / en_tpw),
        },
        "example_ru": [tokenizer.decode([i]) for i in ru_ids[:20]],
    }
    print(f"  ru {ru_tpw:.2f} ток/слово, en {en_tpw:.2f} ток/слово", flush=True)
    return result


# ------------------------------------------------------------------- запись

def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def write_dilution(rows: list) -> None:
    with open(ARTIFACTS / "dilution.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["context_len", "instruction_len",
                                               "share_on_instruction", "sink_share",
                                               "uniform_share"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(0)
    num_merges = 200 if args.fast else 1500

    text = load_corpus()
    normalized = normalize(text)

    print("часть 1: BPE", flush=True)
    write_json(ARTIFACTS / "bpe.json", part1_bpe(normalized, num_merges))

    print("часть 2: токенизатор Qwen3", flush=True)
    write_json(ARTIFACTS / "tokens_per_word.json",
               part2_tokens(normalized, AutoTokenizer.from_pretrained(MODEL)))

    print("готово, артефакты в", ARTIFACTS, flush=True)


if __name__ == "__main__":
    main()
