"""
Build compact offline G2P dictionary assets for Android SimpleTTS.
Generates into D:\Android\GPT-SoVITS-android\app\src\main\assets\g2p\:
  - symbols_v2.json
  - opencpop_strict.tsv
  - zh_char_pinyin.tsv.gz
  - zh_phrase_pinyin.tsv.gz
  - ja_kanji_dict.tsv.gz
  - en_cmudict.tsv.gz
"""
import os
import sys
import re
import gzip
import json
import pickle
import shutil

GPT_SOVITS_ROOT = r"D:\GPT-SoVITS-v2pro-20250604"
ANDROID_ASSETS_G2P = r"D:\Android\GPT-SoVITS-android\app\src\main\assets\g2p"
KANWADICT_PATH = r"C:\Users\18136\AppData\Local\Programs\Python\Python312\Lib\site-packages\pykakasi\data\kanwadict4.db"

sys.path.insert(0, GPT_SOVITS_ROOT)
sys.path.insert(0, os.path.join(GPT_SOVITS_ROOT, "GPT_SoVITS"))

os.makedirs(ANDROID_ASSETS_G2P, exist_ok=True)


# 1. symbols_v2.json & opencpop_strict.tsv
def build_core_tables():
    from GPT_SoVITS import text as text_mod
    sym = text_mod._symbol_to_id_v2
    with open(os.path.join(ANDROID_ASSETS_G2P, "symbols_v2.json"), "w", encoding="utf-8") as f:
        json.dump(sym, f, ensure_ascii=False, separators=(",", ":"))
    shutil.copyfile(
        os.path.join(GPT_SOVITS_ROOT, "GPT_SoVITS", "text", "opencpop-strict.txt"),
        os.path.join(ANDROID_ASSETS_G2P, "opencpop_strict.tsv"),
    )
    print(f"[1/4] symbols_v2.json ({len(sym)} symbols) + opencpop_strict.tsv")
    return set(sym.keys())


# Convert accented pinyin (e.g. "nǐ", "lǜ", "ěr") to tone3 ASCII (e.g. "ni3", "lv4", "er3")
TONE_MAP = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
    "ü": ("v", 5),
    "ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4),
    "ḿ": ("m", 2), "m̀": ("m", 4),
}


def accented_to_tone3(py: str) -> str:
    tone = 5
    out = []
    for ch in py.strip().lower():
        if ch in TONE_MAP:
            base, t = TONE_MAP[ch]
            out.append(base)
            if t != 5:
                tone = t
        elif "a" <= ch <= "z":
            out.append(ch)
    s = "".join(out)
    # Normalize rare pypinyin quirks to opencpop-strict keys
    if s in ("m", "n", "ng", "hm", "hng"):
        s = "en"
    return f"{s}{tone}" if s else ""


# 2. Chinese char & phrase pinyin dicts from pypinyin
def build_zh_dicts():
    import pypinyin.pinyin_dict as pd
    import pypinyin.phrases_dict as phd

    # Load valid opencpop keys for validation
    opencpop_keys = set()
    with open(os.path.join(ANDROID_ASSETS_G2P, "opencpop_strict.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                opencpop_keys.add(parts[0])

    # Common char reading overrides (ensure most natural primary reading for single chars)
    char_overrides = {
        "的": "de5", "了": "le5", "着": "zhe5", "过": "guo4", "得": "de5", "地": "de5",
        "吗": "ma5", "呢": "ne5", "吧": "ba5", "啊": "a5", "呀": "ya5", "啦": "la5",
        "们": "men5", "个": "ge4", "和": "he2", "还": "hai2", "只": "zhi3", "好": "hao3",
        "会": "hui4", "要": "yao4", "看": "kan4", "说": "shuo1", "为": "wei4", "都": "dou1",
        "没": "mei2", "长": "chang2", "行": "xing2", "重": "zhong4", "觉": "jue2", "乐": "le4",
        "发": "fa1", "空": "kong1", "间": "jian1", "中": "zhong1", "分": "fen1", "种": "zhong3",
        "给": "gei3", "把": "ba3", "被": "bei4", "让": "rang4", "从": "cong2", "向": "xiang4",
        "对": "dui4", "于": "yu2", "与": "yu3", "以": "yi3", "而": "er2", "但": "dan4",
        "不": "bu4", "一": "yi1", "嗯": "en1", "呣": "mu3", "哪": "na3", "那": "na4",
        "这": "zhe4", "什": "shen2", "么": "me5", "谁": "shui2", "几": "ji3", "多": "duo1",
    }

    char_lines = []
    for cp, val in sorted(pd.pinyin_dict.items()):
        # Keep CJK Unified Ideographs + Extension A + Compatibility
        if not (0x3400 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF):
            continue
        ch = chr(cp)
        if ch in char_overrides:
            py3 = char_overrides[ch]
        else:
            first_py = val.split(",")[0]
            py3 = accented_to_tone3(first_py)
        if py3:
            base = py3[:-1]
            # Validate base exists in opencpop (with j/q/x/y + u/v normalization)
            if base not in opencpop_keys and base.replace("v", "u") in opencpop_keys:
                py3 = base.replace("v", "u") + py3[-1]
            char_lines.append(f"{ch}\t{py3}")

    char_path = os.path.join(ANDROID_ASSETS_G2P, "zh_char_pinyin.tsv")
    with open(char_path, "w", encoding="utf-8") as f:
        f.write("\n".join(char_lines) + "\n")

    # Multi-character phrases (2..6 chars) for accurate polyphone disambiguation
    phrase_lines = []
    extra_phrases = {
        "你好": ["ni3", "hao3"],
        "什么": ["shen2", "me5"],
        "怎么": ["zen3", "me5"],
        "这么": ["zhe4", "me5"],
        "那么": ["na4", "me5"],
        "我们": ["wo3", "men5"],
        "你们": ["ni3", "men5"],
        "他们": ["ta1", "men5"],
        "她们": ["ta1", "men5"],
        "觉得": ["jue2", "de5"],
        "知道": ["zhi1", "dao4"],
        "喜欢": ["xi3", "huan5"],
        "朋友": ["peng2", "you5"],
        "时候": ["shi2", "hou5"],
        "地方": ["di4", "fang5"],
        "东西": ["dong1", "xi5"],
        "明白": ["ming2", "bai5"],
        "漂亮": ["piao4", "liang5"],
        "高兴": ["gao1", "xing4"],
        "开心": ["kai1", "xin1"],
        "音乐": ["yin1", "yue4"],
        "快乐": ["kuai4", "le4"],
        "银行": ["yin2", "hang2"],
        "不行": ["bu4", "xing2"],
        "长大": ["zhang3", "da4"],
        "重要": ["zhong4", "yao4"],
        "重新": ["chong2", "xin1"],
        "头发": ["tou2", "fa5"],
        "发现": ["fa1", "xian4"],
        "睡觉": ["shui4", "jiao4"],
        "感觉": ["gan3", "jue2"],
        "看着": ["kan4", "zhe5"],
        "一起": ["yi1", "qi3"],
        "一定": ["yi1", "ding4"],
        "一般": ["yi1", "ban1"],
        "一点": ["yi1", "dian3"],
        "一下": ["yi1", "xia4"],
        "不错": ["bu4", "cuo4"],
        "不好": ["bu4", "hao3"],
        "不是": ["bu4", "shi4"],
        "不能": ["bu4", "neng2"],
        "不要": ["bu4", "yao4"],
        "因为": ["yin1", "wei4"],
        "为了": ["wei4", "le5"],
        "成为": ["cheng2", "wei2"],
        "作为": ["zuo4", "wei2"],
        "为什么": ["wei4", "shen2", "me5"],
        "还是": ["hai2", "shi4"],
        "还有": ["hai2", "you3"],
        "归还": ["gui1", "huan2"],
        "还钱": ["huan2", "qian2"],
        "天气": ["tian1", "qi4"],
        "今天": ["jin1", "tian1"],
        "明天": ["ming2", "tian1"],
        "昨天": ["zuo2", "tian1"],
        "谢谢": ["xie4", "xie5"],
        "大家": ["da4", "jia1"],
        "中国": ["zhong1", "guo2"],
        "手机": ["shou3", "ji1"],
        "语音": ["yu3", "yin1"],
        "测试": ["ce4", "shi4"],
        "真的": ["zhen1", "de5"],
        "好的": ["hao3", "de5"],
        "可以": ["ke3", "yi3"],
        "没有": ["mei2", "you3"],
        "所以": ["suo3", "yi3"],
        "但是": ["dan4", "shi4"],
        "如果": ["ru2", "guo3"],
        "现在": ["xian4", "zai4"],
        "时间": ["shi2", "jian1"],
        "问题": ["wen4", "ti2"],
        "工作": ["gong1", "zuo4"],
        "学习": ["xue2", "xi2"],
        "游戏": ["you2", "xi4"],
    }
    seen_phrases = set()
    for word, pys in extra_phrases.items():
        phrase_lines.append(f"{word}\t{' '.join(pys)}")
        seen_phrases.add(word)

    for word, py_lists in phd.phrases_dict.items():
        if word in seen_phrases or len(word) < 2 or len(word) > 6:
            continue
        if len(py_lists) != len(word):
            continue
        pys = [accented_to_tone3(lst[0]) for lst in py_lists]
        if all(pys):
            # Only store phrase if at least one char differs from default single-char reading
            # OR keep all 2-4 char common phrases for best quality
            phrase_lines.append(f"{word}\t{' '.join(pys)}")
            seen_phrases.add(word)

    phrase_path = os.path.join(ANDROID_ASSETS_G2P, "zh_phrase_pinyin.tsv")
    with open(phrase_path, "w", encoding="utf-8") as f:
        f.write("\n".join(phrase_lines) + "\n")

    print(
        f"[2/4] zh_char_pinyin.tsv ({len(char_lines)} chars, {os.path.getsize(char_path)/1024:.1f} KB) + "
        f"zh_phrase_pinyin.tsv ({len(phrase_lines)} phrases, {os.path.getsize(phrase_path)/1024:.1f} KB)"
    )


# 3. Japanese Kanji->Hiragana dictionary from kanwadict4.db + pyopenjtalk curated overrides
def build_ja_dict():
    import pyopenjtalk

    with open(KANWADICT_PATH, "rb") as f:
        kanwa = pickle.load(f)

    # Entries that cause mis-tokenization in longest-match (e.g., 今日は -> こんにちは instead of きょう+は)
    BLOCKLIST = {
        "今日は", "今晩は", "何は", "私は", "彼は", "彼女は", "これは", "それは", "あれは",
        "僕は", "俺は", "君は", "人は", "事は", "時は", "中は", "上は", "下は", "前は", "後は",
    }

    # High-frequency words & everyday expressions verified via pyopenjtalk!
    HIGH_FREQ_WORDS = [
        "今日", "明日", "昨日", "毎日", "今年", "来年", "去年", "今回", "今度", "今朝", "今夜", "今",
        "私", "僕", "俺", "君", "彼", "彼女", "私達", "私たち", "皆", "みんな", "皆さん", "自分", "相手",
        "人", "人間", "大人", "子供", "子ども", "一人", "二人", "三人", "友達", "家族", "両親", "父", "母",
        "先生", "学生", "学校", "大学", "会社", "仕事", "電話", "携帯電話", "携帯", "スマホ", "時間", "時刻",
        "天気", "晴れ", "雨", "雪", "風", "空", "海", "山", "川", "花", "木", "星", "月", "太陽", "世界",
        "日本", "日本語", "中国", "中国語", "英語", "東京", "大阪", "京都", "言葉", "意味", "理由", "問題",
        "本当", "本当に", "大丈夫", "一緒", "一緒に", "一番", "全部", "多分", "結構", "便利", "簡単", "難しい",
        "楽しい", "嬉しい", "悲しい", "面白い", "美味しい", "可愛い", "綺麗", "静か", "元気", "大好き", "好き", "嫌い",
        "大きい", "小さい", "高い", "低い", "長い", "短い", "新しい", "古い", "良い", "悪い", "早い", "遅い", "多い", "少ない",
        "行く", "来る", "帰る", "見る", "聞く", "話す", "言う", "思う", "考える", "知る", "分かる", "食べる", "飲む",
        "遊ぶ", "遊び", "遊ぼう", "寝る", "起きる", "作る", "使う", "買う", "売る", "読む", "書く", "待つ", "会う",
        "続ける", "続けて", "届く", "信じる", "信じて", "頑張る", "頑張って", "お願い", "迷惑", "我儘", "約束", "気持ち",
        "想い", "思い", "心", "体", "身体", "声", "音", "音楽", "歌", "歌う", "夢", "記憶", "名前", "場所",
        "宮子", "幽霊", "お菓子屋", "お菓子", "お礼", "お手柄", "ご主人様", "お兄ちゃん", "旦那様", "急用", "大変", "一大事", "大事件",
        "朝", "昼", "夜", "午前", "午後", "春", "夏", "秋", "冬", "月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日",
        "一日", "二日", "三日", "四日", "五日", "六日", "七日", "八日", "九日", "十日", "二十日",
        "一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "十一月", "十二月",
        "何", "何か", "何も", "何で", "何処", "誰", "誰か", "方", "中", "外", "上", "下", "前", "後", "左", "右",
        "事", "物", "所", "為", "様", "度", "回", "番", "円", "個", "本", "枚", "冊", "台", "匹", "人前",
        "上手", "下手", "親切", "丁寧", "必要", "大切", "大事", "特別", "普通", "自然", "自由", "安心", "心配",
        "成功", "失敗", "開始", "終了", "確認", "設定", "保存", "変更", "削除", "追加", "選択", "接続", "送信", "受信",
        "通知", "音量", "再生", "停止", "音声", "合成", "変換", "読込", "読み込み", "起動", "完了", "準備", "状態",
        "ありがとう", "おはよう", "こんにちは", "こんばんは", "さようなら", "すみません", "ごめんなさい",
    ]

    def kata_to_hira(s: str) -> str:
        out = []
        for c in s:
            cp = ord(c)
            if 0x30A1 <= cp <= 0x30F6:
                out.append(chr(cp - 0x60))
            else:
                out.append(c)
        return "".join(out)

    entries = {}

    # Load from kanwadict4.db first (keeping primary reading; skip entries with trailing particle or weird chars)
    kanji_re = re.compile(r"[\u4e00-\u9fff\u3005]")
    valid_hira_re = re.compile(r"^[\u3041-\u3096\u30fc]+$")

    for _, subdict in kanwa.items():
        for surface, readings in subdict.items():
            if surface in BLOCKLIST or not readings:
                continue
            if len(surface) > 8 or not kanji_re.search(surface):
                continue
            # kanwadict4 stores (hira, tail_hint) tuples; tail_hint is None for exact word match,
            # or a romaji consonant hint for okurigana stem matching.
            # Prefer exact match (tail is None); fallback to first entry.
            chosen = None
            for hira, tail in readings:
                if tail is None and valid_hira_re.match(hira):
                    chosen = hira
                    break
            if chosen is None:
                h0 = readings[0][0]
                if valid_hira_re.match(h0):
                    chosen = h0
            if chosen:
                entries[surface] = chosen

    # Override high-frequency words using REAL pyopenjtalk (MeCab NAIST-JDIC) readings!
    for w in HIGH_FREQ_WORDS:
        if not kanji_re.search(w):
            continue
        try:
            kana = pyopenjtalk.g2p(w, kana=True)
            hira = kata_to_hira(kana)
            if hira and valid_hira_re.match(hira):
                entries[w] = hira
        except Exception:
            pass

    # Explicit hand-verified overrides for ambiguous single-kanji/short readings
    entries.update({
        "今日": "きょう",
        "明日": "あした",
        "昨日": "きのう",
        "私": "わたし",
        "何": "なに",
        "人": "ひと",
        "中": "なか",
        "方": "かた",
        "時": "とき",
        "事": "こと",
        "物": "もの",
        "所": "ところ",
        "今": "いま",
        "前": "まえ",
        "後": "あと",
        "上": "うえ",
        "下": "した",
        "日本": "にほん",
        "宮子": "みやこ",
        "一緒": "いっしょ",
        "天気": "てんき",
        "大変": "たいへん",
        "本当": "ほんとう",
        "今回": "こんかい",
        "我儘": "わがまま",
        "迷惑": "めいわく",
        "想い": "おもい",
        "思い": "おもい",
        "続けれ": "つづけれ",
        "続けて": "つづけて",
        "続ける": "つづける",
        "お菓子屋": "おかしや",
        "お菓子": "おかし",
        "遊び": "あそび",
        "遊ぼう": "あそぼう",
        "遊ぶ": "あそぶ",
    })

    # Write sorted by surface (plain TSV; APK ZIP compresses it automatically without AAPT2 .gz stripping)
    ja_path = os.path.join(ANDROID_ASSETS_G2P, "ja_kanji_dict.tsv")
    with open(ja_path, "w", encoding="utf-8") as f:
        for k in sorted(entries.keys()):
            f.write(f"{k}\t{entries[k]}\n")

    print(f"[3/4] ja_kanji_dict.tsv ({len(entries)} entries, {os.path.getsize(ja_path)/1024:.1f} KB)")


# 4. English CMU dict from GPT_SoVITS/text/cmudict.rep
def build_en_dict(valid_symbols):
    cmu_path = os.path.join(GPT_SOVITS_ROOT, "GPT_SoVITS", "text", "cmudict.rep")
    entries = {}
    with open(cmu_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";;;"):
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                continue
            word = parts[0].strip().lower()
            # Skip alternate pronunciation entries like "read(1)"
            if "(" in word or not re.match(r"^[a-z']+$", word):
                continue
            if word in entries:
                continue
            # Remove syllable dashes " - "
            phones = [p for p in parts[1].replace(" - ", " ").split() if p in valid_symbols]
            if phones:
                entries[word] = " ".join(phones)

    en_path = os.path.join(ANDROID_ASSETS_G2P, "en_cmudict.tsv")
    with open(en_path, "w", encoding="utf-8") as f:
        for k in sorted(entries.keys()):
            f.write(f"{k}\t{entries[k]}\n")

    print(f"[4/4] en_cmudict.tsv ({len(entries)} words, {os.path.getsize(en_path)/1024:.1f} KB)")


if __name__ == "__main__":
    valid_syms = build_core_tables()
    build_zh_dicts()
    build_ja_dict()
    build_en_dict(valid_syms)
    total = sum(
        os.path.getsize(os.path.join(ANDROID_ASSETS_G2P, f))
        for f in os.listdir(ANDROID_ASSETS_G2P)
    )
    print(f"\nAll G2P assets built in {ANDROID_ASSETS_G2P} (total {total/1024:.1f} KB)")
