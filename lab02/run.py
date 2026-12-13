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


# ------------------------------------------------ часть 3: векторы и поиск

def select_paragraphs(text: str, limit: int) -> list:
    """Абзацы по переводам строки, от 40 до 120 слов; слова считаем по тексту в нижнем регистре."""
    out = []
    for line in text.splitlines():
        para = line.strip()
        if not para:
            continue
        n_words = len(WORD_RE.findall(para.lower().replace("ё", "е")))
        if 40 <= n_words <= 120:
            out.append(para)
            if len(out) >= limit:
                break
    return out


def mean_pool(hidden, mask):
    import torch

    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


def encode_qwen(model, tokenizer, texts, device, batch_size=8):
    """Возвращает (static, contextual): среднее входных эмбеддингов и среднее последнего слоя."""
    import torch

    emb_layer = model.get_input_embeddings()
    static, contextual = [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
            out = model(**enc, output_hidden_states=True)
            inp = emb_layer(enc["input_ids"])
            static.append(mean_pool(inp, enc["attention_mask"]).cpu())
            contextual.append(mean_pool(out.hidden_states[-1], enc["attention_mask"]).cpu())
    return torch.cat(static), torch.cat(contextual)


def encode_e5(model, tokenizer, texts, device, prefix, batch_size=16):
    import torch

    prefixed = [prefix + t for t in texts]
    vectors = []
    with torch.no_grad():
        for i in range(0, len(prefixed), batch_size):
            enc = tokenizer(prefixed[i:i + batch_size], return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
            out = model(**enc)
            vectors.append(mean_pool(out.last_hidden_state, enc["attention_mask"]).cpu())
    return torch.cat(vectors)


def top_k_indices(query_vecs, doc_vecs, k: int):
    import torch

    q = torch.nn.functional.normalize(query_vecs, dim=1)
    d = torch.nn.functional.normalize(doc_vecs, dim=1)
    sims = q @ d.T
    values, indices = sims.topk(k, dim=1)
    return indices.tolist(), values.tolist()


def part3_search(text: str, n_paragraphs: int) -> dict:
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paragraphs = select_paragraphs(text, n_paragraphs)
    print(f"  абзацев {len(paragraphs)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
    static_doc, contextual_doc = encode_qwen(model, tokenizer, paragraphs, device)
    query_texts = [q for q, _ in QUERIES]
    static_q, contextual_q = encode_qwen(model, tokenizer, query_texts, device)
    del model

    e5_tokenizer = AutoTokenizer.from_pretrained(E5)
    e5_model = AutoModel.from_pretrained(E5).to(device).eval()
    e5_doc = encode_e5(e5_model, e5_tokenizer, paragraphs, device, "passage: ")
    e5_q = encode_e5(e5_model, e5_tokenizer, query_texts, device, "query: ")
    del e5_model

    tops = {}
    for name, qv, dv in (("static", static_q, static_doc),
                         ("contextual", contextual_q, contextual_doc),
                         ("e5", e5_q, e5_doc)):
        tops[name] = top_k_indices(qv, dv, K)[0]

    queries_out = []
    hits = Counter()
    for i, (query, phrase) in enumerate(QUERIES):
        ids = [j for j, p in enumerate(paragraphs) if phrase in p]
        answer_id = ids[0] if ids else None
        entry = {"query": query, "answer_phrase": phrase, "answer_id": answer_id, "top": {}}
        for name in ("static", "contextual", "e5"):
            entry["top"][name] = tops[name][i]
            if answer_id is not None and answer_id in tops[name][i]:
                hits[name] += 1
        queries_out.append(entry)

    n = len(QUERIES)
    recall = {name: round(hits[name] / n, 4) for name in ("static", "contextual", "e5")}
    print(f"  recall@5: {recall}", flush=True)
    return {
        "paragraphs": [{"id": i, "text": p} for i, p in enumerate(paragraphs)],
        "search": {"k": K, "n_paragraphs": len(paragraphs),
                   "queries": queries_out, "recall_at_k": recall},
    }


# ------------------------------------------------------- часть 4: внимание

def token_positions(tokenizer, sentence: str, word: str):
    """Позиции токенов, из которых собрано слово: по смещениям символов в предложении."""
    enc = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    start = sentence.lower().find(word.lower())
    if start < 0:
        return []
    end = start + len(word)
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]


def part4_attention(text: str, lengths: list, device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    ).to(device).eval()
    # 4а: строка внимания последнего токена местоимения «его» на «пациента»
    enc = tokenizer(ATTENTION_SENTENCE, return_tensors="pt", add_special_tokens=False).to(device)
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    pronoun_pos = token_positions(tokenizer, ATTENTION_SENTENCE, "его")
    antecedent_pos = token_positions(tokenizer, ATTENTION_SENTENCE, "пациента")
    with torch.no_grad():
        out = model(**enc, output_attentions=True)

    best = (-1.0, 0, 0, None)
    n_layers = len(out.attentions)
    n_heads = out.attentions[0].shape[1]
    for layer in range(n_layers):
        att = out.attentions[layer][0]           # (heads, seq, seq)
        for head in range(n_heads):
            row = att[head, pronoun_pos[-1]]
            share = float(row[antecedent_pos].sum())
            if share > best[0]:
                best = (share, layer, head, row)
    share, best_layer, best_head, row = best
    weights = [round(float(x), 8) for x in row]
    print(f"  4а: лучший слой {best_layer}, голова {best_head}, доля {share:.4f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(tokens)), weights, color="#4c72b0")
    for i in antecedent_pos:
        ax.patches[i].set_color("#c44e52")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels([t.replace(" ", "␣") for t in tokens], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("вес внимания")
    ax.set_title(f"Строка внимания «его», слой {best_layer}, голова {best_head}, "
                 f"доля на «пациента» {share:.3f}")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "attention_map.png", dpi=150)
    plt.close(fig)

    # 4б: размывание инструкции с ростом контекста
    # Наполнитель — связный кусок корпуса (слова 20000–30000), чтобы вход был текстом, а не обрывком.
    filler_words = WORD_RE.findall(normalize(text))[20000:30000]
    filler = " ".join(filler_words)
    prefix = tokenizer(INSTRUCTION + "\n", add_special_tokens=False)["input_ids"]
    filler_ids = tokenizer(filler, add_special_tokens=False)["input_ids"]
    rows = []
    for ctx_len in lengths:
        ids = prefix + filler_ids[: ctx_len - len(prefix)]
        assert len(ids) == ctx_len, (len(ids), ctx_len)
        inp = torch.tensor([ids], device=device)
        with torch.no_grad():
            o = model(inp, output_attentions=True)
        # строка последнего токена, среднее по слоям и головам
        att = torch.stack([a[0, :, -1, :] for a in o.attentions])   # (layers, heads, seq)
        row = att.mean(dim=(0, 1))
        sink = float(row[0])
        share_instr = float(row[1:len(prefix)].sum())
        uniform = (len(prefix) - 1) / len(ids)
        rows.append({
            "context_len": ctx_len,
            "instruction_len": len(prefix) - 1,
            "share_on_instruction": round(share_instr, 5),
            "sink_share": round(sink, 5),
            "uniform_share": round(uniform, 5),
        })
        print(f"  4б: {ctx_len} токенов, инструкция {share_instr:.4f}, сток {sink:.4f}", flush=True)

    return {
        "attention_map": {
            "sentence": ATTENTION_SENTENCE,
            "tokens": tokens,
            "pronoun_pos": pronoun_pos,
            "antecedent_pos": antecedent_pos,
            "best_layer": best_layer,
            "best_head": best_head,
            "weights": weights,
            "share_on_antecedent": round(share, 4),
        },
        "dilution": rows,
    }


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_merges = 200 if args.fast else 1500
    n_paragraphs = 60 if args.fast else 500
    lengths = [64, 256, 768] if args.fast else [128, 512, 1024]

    text = load_corpus()
    normalized = normalize(text)

    print("часть 1: BPE", flush=True)
    write_json(ARTIFACTS / "bpe.json", part1_bpe(normalized, num_merges))

    print("часть 2: токенизатор Qwen3", flush=True)
    write_json(ARTIFACTS / "tokens_per_word.json",
               part2_tokens(normalized, AutoTokenizer.from_pretrained(MODEL)))

    print("часть 3: векторы и поиск", flush=True)
    found = part3_search(text, n_paragraphs)
    write_json(ARTIFACTS / "paragraphs.json", found["paragraphs"])
    write_json(ARTIFACTS / "search.json", found["search"])

    print("часть 4: внимание", flush=True)
    attention = part4_attention(text, lengths, device)
    write_json(ARTIFACTS / "attention_map.json", attention["attention_map"])
    write_dilution(attention["dilution"])

    print("готово, артефакты в", ARTIFACTS, flush=True)


if __name__ == "__main__":
    main()
