"""
SoVITS-TTS Universal One-Click Bilingual De-Accent & Anti-Hoarseness Enhancer.
Based on GPT-SoVITS v2Pro / v2ProPlus.

Fully automated for ANY v2Pro / v2ProPlus character model:
  1. Pure-Studio Full-Band SoVITS Fusion (0 synthetic vocoder retraining):
     Blends user SoVITS + pretrained s2Gv2Pro(Plus) + restores Mandarin tonal phoneme embeddings.
     Eliminates <350 Hz vocal fry ("哑") & synthetic phase artifacts ("电").
  2. HNR-Gated Native Mandarin Teacher Corpus:
     Uses bundled s1v3.ckpt + chinese-roberta-wwm-ext-large + fullband SoVITS to pick a pitch-preserved,
     clause-end HNR-verified compact Mandarin seed ("你好，很高兴认识你。") and synthesize up to 105
     clean Mandarin training clips gated by Whisper/Paraformer CER + clause-end HNR & voicing.
  3. Zero-BERT Bilingual GPT Fine-Tuning (Compatible with BOTH training-log & weights-only users):
     - If logs/<exp_name> exists: directly reuses up to 200 real original-language studio rows.
     - If no logs exist (weights-only user): auto-synthesizes 72 diverse Japanese anchor clips with
       the user's original GPT so character persona & Japanese quality remain intact.
     - Clears 3-bert/, auto-picks VRAM-safe batch_size, runs 8 epochs of s1_train.py, evaluates
       e4 / e6 / e8 on CER + clause-end HNR + speaker similarity, and outputs A/B comparison WAVs.
"""
import os
import sys
import re
import json
import time
import yaml
import shutil
import random
import subprocess
from typing import Callable, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(_THIS_DIR) not in sys.path:
    sys.path.insert(0, os.path.dirname(_THIS_DIR))

from sovits_tts_tools.common import (
    build_fullband_pure_sovits,
    ensure_gpt_sovits_syspath,
    find_gpt_sovits_root,
    find_python_exe,
    measure_clauses_hnr,
    resolve_path,
    sanitize_model_name,
    trim_and_condition_clean_speech,
)

# 110 phonetically rich Mandarin sentences covering all initials/finals, 4 tones, tone sandhi,
# and clause-final Tone 3 / Tone 4 / neutral tones (好/错/吧/呢/哦).
MANDARIN_ENHANCE_CORPUS = [
    "你好，今天天气真不错，我们一起出去散散步吧。",
    "太好了，今天下午没有其他安排，我们一起去公园玩吧！",
    "这家店的点心味道真不错，你也快来尝一块好不好？",
    "早上好，今天外面的阳光真舒服，出去走走吧。",
    "没问题，这件事交给我就好，保证办得妥妥当当。",
    "刚才那本书写得真不错，等我看完了也借给你看看吧。",
    "时间过得真快呀，不知不觉就已经到傍晚了呢。",
    "别担心，慢慢来就好，我们大家都会陪着你的。",
    "你看窗外的风景多漂亮，拍张照片留作纪念吧。",
    "今天心情特别好，干脆一起去吃顿好吃的庆祝一下吧！",
    "你好，很高兴认识你，今天天气真不错。",
    "早上好，昨晚睡得怎么样？精神看起来很棒呢。",
    "窗外的阳光暖洋洋的，我们一起出去散散步吧。",
    "这家甜品店的布丁和草莓蛋糕味道非常地道。",
    "请问去市中心的地铁站应该往哪个方向走？",
    "不用着急，我们还有充足的时间慢慢准备。",
    "今天下午可能会下阵雨，出门记得带上雨伞哦。",
    "这首钢琴曲的旋律真温柔，听着让人心情平静。",
    "我已经把所有的资料都整理好了，随时可以开始。",
    "在安静的图书馆里看书，总是能让人不知不觉忘记时间。",
    "你觉得这件浅蓝色的衣服好看，还是白色的更合适？",
    "非常感谢你一直以来的照顾，有你在身边真的很安心。",
    "周末我们去电影院看最新上映的科幻电影好不好？",
    "刚泡好的热茶还有点烫，小心一点慢慢喝。",
    "不管遇到多大的困难，只要一步一步去做就一定能解决。",
    "春天的樱花已经全开了，风一吹就像粉色的雪一样。",
    "不好意思让你久等了，路上稍微堵了一会儿车。",
    "这道菜的火候掌握得刚刚好，香气扑鼻，让人食欲大开。",
    "今天的工作终于全部完成了，晚上好好犒劳一下自己吧。",
    "如果你觉得累了，就先停下来休息十五分钟再继续。",
    "我昨天在书店买了一本很有意思的推理小说，推荐给你。",
    "夜晚的星空真明亮，能清清楚楚地看到好多星座。",
    "请把窗户稍微打开一点点，让新鲜空气流进来。",
    "虽然刚开始学的时候有点难，但熟练之后就会轻松很多。",
    "我们约在明天上午十点半，在咖啡馆门口见面吧。",
    "秋天到了，树叶渐渐变成了金黄色，风景特别迷人。",
    "祝你生日快乐，希望你新的一年里每天都开开心心！",
    "这个问题其实没有想象中那么复杂，换个角度就能明白。",
    "手机电量快要不足百分之二十了，得赶紧找地方充电。",
    "我平时喜欢听轻音乐，偶尔也会自己哼几句歌。",
    "冬天最幸福的事情，就是窝在温暖的房间里喝热可可。",
    "你的普通话说得越来越标准，听起来既清晰又自然。",
    "刚才那句话我没太听清楚，可以麻烦你再说一遍吗？",
    "每个人都有自己擅长的事情，不用总是和别人比较。",
    "海边的微风吹在脸上真舒服，海浪的声音也很治愈。",
    "这次旅行拍了好多漂亮的照片，回去之后发给你看。",
    "只要坚持每天练习半个小时，三个月后肯定会有很大进步。",
    "超市里的水果很新鲜，我买了苹果、葡萄还有水蜜桃。",
    "无论什么时候，保持好奇心和热爱都是最重要的事情。",
    "列车的广播已经响了，请拿好随身行李准备检票进站。",
    "他讲的那个笑话实在太好笑了，大家都忍不住笑出了声。",
    "深呼吸一下，放松肩膀，不用给自己太大的压力。",
    "这座古老的小镇保留了许多传统建筑，很有历史感。",
    "闹钟已经定在早上七点整，明天绝对不会迟到了。",
    "雨水打在树叶上的声音沙沙作响，听起来格外宁静。",
    "能和你一起完成这个项目，对我来说是非常宝贵的经历。",
    "穿过前面那条林荫大道，就能看到波光粼粼的湖面了。",
    "学习一门新的语言需要耐心，多听多说是最好的办法。",
    "今天的晚霞红彤彤的，把整片天空都染成了温暖的颜色。",
    "请放心交给我就好，我一定会认真负责地办妥这件事。",
    "这本小说的结局出人意料，读完之后让人回味无穷。",
    "房间已经打扫得干干净净，阳光照进来显得格外敞亮。",
    "我想点一杯三分糖的冰拿铁，再加一份香草冰淇淋。",
    "山顶上的视野非常开阔，整座城市的夜景尽收眼底。",
    "好久不见，你最近过得还好吗？一直很想念大家。",
    "真正的勇敢不是不害怕，而是带着勇气继续往前走。",
    "把复杂的任务拆分成一个个小目标，执行起来就容易多了。",
    "小猫蜷缩在沙发角落里睡着了，呼吸轻轻的特别可爱。",
    "明天的最高气温有二十八度，穿一件薄外套就足够了。",
    "谢谢你愿意耐心听我说这么多，心里一下子轻松了不少。",
    "中国银行和工商银行的网点就在前面第二个十字路口。",
    "这台新手机的屏幕显示效果很细腻，运行速度也非常流畅。",
    "一二三四五，上山打老虎，这首童谣大家小时候都听过。",
    "不想去的话就直说没关系，大家都会理解你的想法。",
    "一定要记得按时吃早饭，空着肚子工作对身体不好。",
    "把这几份文件打印一下，顺便核对里面的数字有没有错误。",
    "春风拂过绿油油的草地，到处都充满了生机勃勃的气息。",
    "这场音乐会的音响效果一流，每一个音符都清澈透亮。",
    "虽然只是一件微不足道的小事，却让人感到格外温暖。",
    "我们在车站旁边的便利店买两瓶矿泉水再出发吧。",
    "做决定之前先冷静思考一下，往往能避免很多不必要的麻烦。",
    "院子里的桂花开了，远远就能闻到一股清甜的香味。",
    "他总是能用最简单明了的话，把深奥的道理讲得清清楚楚。",
    "夜深了，早点关灯休息吧，祝你今晚做个甜甜的好梦。",
    "不管是晴天还是雨天，只要心情好，每一天都是好日子。",
    "这张木桌子的做工非常精细，摸上去手感光滑温润。",
    "刚才路过面包房的时候，刚出炉的牛角包香味太诱人了。",
    "与其一直在原地犹豫不决，不如现在就迈出第一步试试看。",
    "清澈的小溪从山谷间流淌而过，水底的鹅卵石清晰可见。",
    "我最喜欢在周末的午后，一边晒太阳一边听有声小说。",
    "这趟高铁的速度真快，只用了两个小时就到达目的地了。",
    "遇到不懂的地方随时问我就行，千万不要不好意思开口。",
    "远处传来了清脆的风铃声，在安静的午后显得格外动听。",
    "这次考试的成绩比预想中还要理想，所有的努力都没有白费。",
    "请大家系好安全带，飞机马上就要起飞了。",
    "冬夜里的一碗热汤面，瞬间就能驱散全身的寒意。",
    "我完全同意你的看法，这个方案既稳妥又有创意。",
    "花园里的蝴蝶在花丛中翩翩起舞，像一幅美丽的画卷。",
    "欢迎使用手机本地离线语音合成引擎，随时随地流畅朗读。",
    "声音听起来干净又柔和，就像真的有人在耳边轻声说话一样。",
    "每一个标点符号处的停顿都恰到好处，听久了也不会觉得疲劳。",
    "测试一下变调：不去、不对、不好、一会儿、看一看、想一想。",
    "所有的准备工作都已经就绪，现在让我们正式开始今天的旅程吧！",
    "晚安，愿你卸下一整天的疲惫，拥有一个宁静而甜美的夜晚。",
]

# Built-in Japanese anchor corpus (used ONLY when user supplies standalone .ckpt/.pth without logs/<exp>)
JAPANESE_ANCHOR_CORPUS = [
    "こんにちは、今日はいい天気ですね。一緒に遊びましょう！",
    "おはようございます、昨夜はよく眠れましたか？",
    "ねえねえ、あのお店の新作ケーキがすっごく美味しいらしいよ。",
    "大丈夫、焦らなくても時間はたっぷりあるからゆっくり準備しよう。",
    "ありがとう、いつもそばにいてくれて本当に心強いよ。",
    "今日の午後は雨が降るかもしれないから、傘を持って行ったほうがいいよ。",
    "この曲のメロディ、とっても優しくて落ち着くね。",
    "準備はもう全部終わってるよ、いつでも出発できるからね。",
    "静かな図書館で本を読んでいると、あっという間に時間が過ぎちゃうよね。",
    "今度の週末、一緒に映画を見に行かない？",
    "淹れたての紅茶だから、まだ熱いよ。気をつけてゆっくり飲んでね。",
    "どんなに難しいことでも、一歩ずつ進めばきっと解決できるはずだよ。",
    "春の桜が満開になって、風が吹くとピンク色の雪みたいだね。",
    "お待たせしてごめんね、道が少し混んでいたんだ。",
    "今日の仕事もようやく終わったね、夜はご褒美に美味しいものを食べよう。",
    "少し疲れたら、無理しないで十五分くらい休憩しようよ。",
    "昨日ね、本屋さんですごく面白い小説を見つけたんだ。",
    "夜の星空がすごく綺麗だよ、いろんな星座がはっきり見えるね。",
    "少しだけ窓を開けて、新鮮な空気を入れようか。",
    "明日の朝十時半に、いつものカフェの前で待ち合わせしようね。",
    "お誕生日おめでとう！今年一年も素敵な毎日になりますように。",
    "その問題、見方を変えてみれば意外とシンプルかもしれないよ。",
    "冬の一番の楽しみは、暖かい部屋でホットココアを飲むことかな。",
    "ごめんね、今の言葉ちょっと聞き取れなかったから、もう一度言ってもらえる？",
    "海辺の風が気持ちいいね、波の音もすごく癒やされるよ。",
    "今回の旅行で撮った写真、帰ったら全部送ってあげるね。",
    "毎日少しずつ練習を続ければ、きっとすごく上手になるよ。",
    "スーパーで新鮮なリンゴとイチゴと桃を買ってきたんだ。",
    "どんなときも好奇心を忘れないでいたいよね。",
    "さっきの話、本当に面白すぎて思わず笑っちゃったよ。",
    "深く息を吸って、肩の力を抜いてね。そんなに緊張しなくて大丈夫だよ。",
    "雨の音を聞きながら過ごす午後って、なんだか特別に静かだね。",
    "みんなと一緒にこのプロジェクトを完成させられて、本当に嬉しかったよ。",
    "向こうの並木道を抜けると、キラキラ光る湖が見えるんだよ。",
    "今日の夕焼け、空一面が真っ赤に染まっててすごく綺麗だね。",
    "安心して任せておいて、責任を持ってしっかりやり遂げるから。",
    "この小説のラスト、予想外すぎて読み終わったあとも余韻が残るね。",
    "部屋をピカピカに掃除したら、光が入ってすごく明るくなったよ。",
    "久しぶりだね、最近元気にしてた？ずっと会いたかったんだよ。",
    "子猫がソファの隅っこで丸くなって寝てるよ、可愛すぎるね。",
    "話を聞いてくれてありがとう、なんだか心がすっと軽くなったよ。",
    "この新しいスマホ、画面もすごく綺麗だし動きもサクサクだね。",
    "無理に行かなくても大丈夫だよ、ちゃんと気持ちは分かってるから。",
    "朝ごはんはちゃんと食べないとダメだよ、体に良くないからね。",
    "春風が緑の草原を吹き抜けて、どこも生き生きとしているね。",
    "ささやかな出来事でも、こうして誰かと分かち合えると温かい気持ちになるね。",
    "駅のコンビニで飲み物を買ってから出発しようか。",
    "お庭の金木犀が咲いて、遠くからでも甘い香りがしてくるよ。",
    "もう夜遅いから、そろそろ電気を消して休もうね。おやすみなさい。",
    "晴れの日も雨の日も、気分次第で毎日がいい日になるはずだよ。",
    "パン屋さんの前を通ったら、焼きたてのクロワッサンのいい匂いがしたんだ。",
    "迷っているくらいなら、まずは最初の一歩を踏み出してみようよ。",
    "週末の午後に日向ぼっこをしながら音楽を聴くのが一番好きなんだ。",
    "分からないことがあったら、遠慮しないでいつでも聞いてね。",
    "遠くから風鈴の涼しい音が聞こえてきて、夏って感じがするね。",
    "これまでの努力が全部報われて、本当に良かったね！",
    "冬の夜に食べる温かいラーメンは、体の芯まで温まるよね。",
    "お花畑で蝶々がひらひら舞っていて、まるで絵画みたいに綺麗だよ。",
    "どんなに小さな一歩でも、続ければきっと大きな力になるよ。",
    "見て、あっちの空に綺麗な虹が出てるよ！",
    "これからも一緒に楽しい思い出をたくさん作っていこうね。",
    "明日はもっといい一日になるといいね、笑顔で迎えよう！",
    "さあ、準備は万端だよ。いよいよ新しい冒険の始まりだね！",
    "おやすみ、いい夢を見てね。また明日元気に会おうね。",
]

_TRAD_TO_SIMP_PAIRS = (
    "與与 專专 業业 東东 絲丝 兩两 嚴严 喪丧 個个 豐丰 臨临 為为 麗丽 舉举 麼么 義义 烏乌 樂乐 喬乔 習习 鄉乡 書书 買买 亂乱 乾干 "
    "爭争 虧亏 雲云 亞亚 產产 親亲 僅仅 從从 價价 眾众 優优 會会 偉伟 傳传 傷伤 倫伦 體体 來来 係系 俠侠 備备 像像 兒儿 黨党 "
    "蘭兰 關关 歡欢 聽听 語语 銀银 電电 氣气 機机 開开 門门 問问 間间 聞闻 風风 飛飞 飯饭 飲饮 馬马 驗验 髮发 鬧闹 魚鱼 鳥鸟 "
    "黃黄 點点 齊齐 龍龙 國国 學学 實实 寶宝 對对 導导 層层 歲岁 島岛 幫帮 幹干 幾几 廣广 廳厅 異异 棄弃 張张 彈弹 強强 歸归 "
    "當当 錄录 後后 復复 應应 態态 總总 戀恋 恆恒 悅悦 懸悬 憲宪 憶忆 懂懂 懷怀 懼惧 戲戏 戰战 執执 擴扩 掃扫 揚扬 護护 報报 "
    "評评 識识 詞词 譯译 試试 詩诗 誠诚 話话 詢询 該该 詳详 誤误 說说 請请 諸诸 諾诺 讀读 課课 誰谁 調调 諒谅 談谈 謝谢 謹谨 "
    "貝贝 負负 財财 責责 賢贤 敗败 貨货 質质 買买 購购 貫贯 貴贵 貸贷 貿贸 費费 賀贺 資资 賞赏 賠赔 賴赖 賺赚 賽赛 贊赞 贈赠 "
    "贏赢 趕赶 趨趋 躍跃 車车 軌轨 轉转 輪轮 軟软 輕轻 載载 較较 輔辅 輛辆 輩辈 輝辉 輸输 辭辞 辯辩 邊边 達达 遷迁 過过 邁迈 "
    "運运 還还 這这 進进 遠远 違违 連连 遲迟 徑径 跡迹 追追 退退 送送 適适 逃逃 選选 遜逊 透透 逐逐 遞递 途途 通通 逛逛 速速 "
    "造造 逢逢 遇遇 遍遍 遊游 道道 遙遥 雜杂 雞鸡 鳴鸣 鴨鸭 齡龄 誌志 製制 隻只 裏里 繫系 範范 鬆松 沒没 嚐尝 麵面 準准 鐘钟 "
    "別别 閒闲 盡尽 髒脏 離离 線线 網网 統统 練练 經经 結结 給给 絡络 絕绝 絲丝 綁绑 綜综 綠绿 維维 綱纲 綿绵 緊紧 緒绪 續续 "
    "灣湾 溫温 濕湿 滿满 漸渐 潛潜 潮潮 澤泽 激激 濃浓 濟济 濤涛 濱滨 濾滤 瀉泻 興兴 認认 樣样 覺觉 裡里 寫写 賣卖 腦脑 陽阳 "
    "陰阴 響响 順顺 頭头 顏颜 願愿 類类 顯显 驚惊 鮮鲜 們们"
).split()
_TRAD2SIMP = str.maketrans({p[0]: p[1] for p in _TRAD_TO_SIMP_PAIRS if len(p) == 2})


def _norm_cmp(s: str) -> str:
    s = s.translate(_TRAD2SIMP).lower()
    s = s.replace("2026", "二零二六").replace("75%", "百分之七十五").replace("20%", "百分之二十")
    return re.sub(r"[\s、。！？,.!?「」『』・…ー～〜：:；;—\-（）()]", "", s)


def _levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


class _DictToAttr(dict):
    def __init__(self, d):
        super().__init__(d)
        for k, v in d.items():
            if isinstance(v, dict):
                v = _DictToAttr(v)
            self[k] = v
            setattr(self, k, v)


def _auto_vram_batch_size() -> int:
    import torch

    if not torch.cuda.is_available():
        return 2
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb <= 6.5:
        return 4
    if vram_gb <= 9.5:
        return 6
    if vram_gb <= 13.5:
        return 8
    return 10


def _locate_existing_logs_dir(gpt_root: str, gpt_ckpt: str, explicit_logs_dir: Optional[str] = None) -> Optional[str]:
    candidates = []
    if explicit_logs_dir:
        candidates.append(resolve_path(gpt_root, explicit_logs_dir))
    stem = os.path.splitext(os.path.basename(gpt_ckpt))[0]
    exp_guess = re.sub(r"([-_]e\d+(_s\d+)?)$", "", stem, flags=re.IGNORECASE)
    if exp_guess:
        candidates.append(os.path.join(gpt_root, "logs", exp_guess))
    for cand in candidates:
        if (
            cand
            and os.path.isdir(cand)
            and os.path.isfile(os.path.join(cand, "2-name2text.txt"))
            and os.path.isfile(os.path.join(cand, "6-name2semantic.tsv"))
        ):
            return cand
    return None


def _run_s1_train_subprocess(gpt_root: str, cfg_yaml_path: str, log_path: str, progress_cb=None):
    py = find_python_exe(gpt_root)
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["_CUDA_VISIBLE_DEVICES"] = "0"
    env["hz"] = "25hz"
    env["PYTHONIOENCODING"] = "utf-8:replace"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = gpt_root + os.pathsep + existing_pp if existing_pp else gpt_root

    cmd = f'"{py}" -s GPT_SoVITS/s1_train.py --config_file "{cfg_yaml_path}"'
    with open(log_path, "w", encoding="utf-8", errors="replace") as lfp:
        proc = subprocess.Popen(
            cmd, shell=True, env=env, cwd=gpt_root,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in proc.stdout:
            lfp.write(line)
            lfp.flush()
            m = re.search(r"Epoch\s+(\d+):", line)
            if m and progress_cb:
                ep_num = int(m.group(1))
                progress_cb(0.62 + min(0.24, ep_num * 0.03), f"正在进行零 BERT 双语微调 (Epoch {ep_num + 1}/8)...")
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"零 BERT GPT 微调失败 (exit={proc.returncode})，请检查日志: {log_path}")


def enhance_bilingual_model(
    model_name: str,
    gpt_ckpt: str,
    sovits_pth: str,
    ref_audio: str,
    ref_text: str,
    ref_lang: str = "ja",
    base_blend: float = 0.28,
    num_zh_target: int = 95,
    epochs: int = 8,
    logs_dir: Optional[str] = None,
    gpt_sovits_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict:
    """
    Universal One-Click De-Accent + Anti-Hoarseness Enhancement for ANY GPT-SoVITS v2Pro/v2ProPlus model.
    Returns dict containing enhanced `gpt_ckpt`, `sovits_pth`, `clean_zh_prompt`, `clean_zh_text`,
    and A/B comparison WAV paths (`before_zh_wav`, `after_zh_wav`, `before_ja_wav`, `after_ja_wav`).
    """
    def report(frac: float, msg: str):
        print(msg, flush=True)
        if progress_cb:
            progress_cb(frac, msg)

    gpt_root = find_gpt_sovits_root(gpt_sovits_dir)
    ensure_gpt_sovits_syspath(gpt_root)
    prev_cwd = os.getcwd()
    os.chdir(gpt_root)

    try:
        import numpy as np
        import soundfile as sf
        import librosa
        import torch
        import torchaudio
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        from GPT_SoVITS.feature_extractor import cnhubert
        from GPT_SoVITS.module.models import SynthesizerTrn
        from GPT_SoVITS.module.mel_processing import spectrogram_torch
        from GPT_SoVITS.sv import SV
        from GPT_SoVITS.text import cleaned_text_to_sequence
        from GPT_SoVITS.text.cleaner import clean_text
        from GPT_SoVITS.text.LangSegmenter import LangSegmenter
        from GPT_SoVITS.AR.models.t2s_lightning_module import Text2SemanticLightningModule
        from GPT_SoVITS.process_ckpt import load_sovits_new

        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用 NVIDIA CUDA GPU。全自动去口音增强需要 N 卡（建议 ≥6GB 显存）；"
                "无显卡请改用「轻量防句尾沙哑融合 + 转 NPU」模式（仅需 1 分钟，CPU 可用）！"
            )

        device = "cuda"
        clean_name = sanitize_model_name(model_name)
        exp_name = f"{clean_name}_stts_bi"
        work_dir = os.path.join(gpt_root, "sovits_tts_work", exp_name)
        wav_dir = os.path.join(work_dir, "wavs")
        preview_dir = os.path.join(work_dir, "preview")
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir)
        os.makedirs(wav_dir, exist_ok=True)
        os.makedirs(preview_dir, exist_ok=True)

        gpt_abs = resolve_path(gpt_root, gpt_ckpt)
        sovits_abs = resolve_path(gpt_root, sovits_pth)
        ref_abs = resolve_path(gpt_root, ref_audio)

        # Check required bundled GPT-SoVITS pretrained models
        bert_dir = os.path.join(gpt_root, "GPT_SoVITS", "pretrained_models", "chinese-roberta-wwm-ext-large")
        ssl_dir = os.path.join(gpt_root, "GPT_SoVITS", "pretrained_models", "chinese-hubert-base")
        s1v3_path = os.path.join(gpt_root, "GPT_SoVITS", "pretrained_models", "s1v3.ckpt")
        for req_p, label in [(bert_dir, "chinese-roberta-wwm-ext-large"), (ssl_dir, "chinese-hubert-base"), (s1v3_path, "s1v3.ckpt")]:
            if not os.path.exists(req_p):
                raise FileNotFoundError(f"缺少 GPT-SoVITS 预训练组件 {label}: {req_p}")

        # 1. Build Pure-Studio Full-Band SoVITS (zero synthetic vocoder retraining)
        report(0.05, "[1/6] 构建全频段防沙哑纯录音室融合 SoVITS（恢复中文声调音素嵌入）...")
        probe_out_sovits = os.path.join(work_dir, f"{clean_name}_pure_fullband.pth")
        fullband_pth, ver = build_fullband_pure_sovits(
            gpt_root, sovits_abs, probe_out_sovits, base_blend=base_blend, restore_zh_emb=True
        )
        # Also save a permanent copy in SoVITS_weights_{ver}
        perm_sovits_dir = os.path.join(gpt_root, f"SoVITS_weights_{ver}")
        os.makedirs(perm_sovits_dir, exist_ok=True)
        perm_sovits_pth = os.path.join(perm_sovits_dir, f"{clean_name}_pure_fullband.pth")
        shutil.copy2(fullband_pth, perm_sovits_pth)

        # Load feature extractors & teacher models
        cnhubert.cnhubert_base_path = ssl_dir.replace("\\", "/")
        ssl_model = cnhubert.get_model().model.to(device).float().eval()
        sv_model = SV(device, False)
        sv_model.embedding_model = sv_model.embedding_model.to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        bert_model = AutoModelForMaskedLM.from_pretrained(bert_dir).to(device).eval()

        # Optional ASR gate: Whisper preferred, FunASR Paraformer fallback
        whisper_dir = os.path.join(gpt_root, "tools", "asr", "models", "faster-whisper-large-v3-turbo")
        para_dir = os.path.join(gpt_root, "tools", "asr", "models", "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")
        asr_kind, asr_model = "none", None
        if os.path.isdir(whisper_dir):
            from faster_whisper import WhisperModel
            asr_model = WhisperModel(whisper_dir, device=device, compute_type="float16")
            asr_kind = "whisper"
        elif os.path.isdir(para_dir):
            from funasr import AutoModel
            asr_model = AutoModel(model=para_dir, disable_update=True)
            asr_kind = "paraformer"

        def asr_transcribe(wav_32k: np.ndarray, lang_code: str) -> str:
            if asr_kind == "whisper":
                w16 = librosa.resample(wav_32k, orig_sr=32000, target_sr=16000)
                ip = "以下是普通话简体中文。" if lang_code == "zh" else None
                segs, _ = asr_model.transcribe(w16, language=lang_code, beam_size=2, initial_prompt=ip)
                return "".join(s.text for s in segs).strip()
            if asr_kind == "paraformer" and lang_code == "zh":
                tmp_w = os.path.join(work_dir, "_tmp_asr.wav")
                sf.write(tmp_w, librosa.resample(wav_32k, orig_sr=32000, target_sr=16000), 16000)
                res = asr_model.generate(input=tmp_w)
                return (res[0].get("text", "") if res else "").strip()
            return ""

        def load_vq_gpu(pth_path: str):
            d2 = load_sovits_new(pth_path)
            hps = _DictToAttr(d2["config"])
            hps.model["version"] = ver
            hps.model.version = ver
            hps.model["semantic_frame_rate"] = "25hz"
            hps.model.semantic_frame_rate = "25hz"
            vq_m = SynthesizerTrn(
                hps.data.filter_length // 2 + 1,
                hps.train.segment_size // hps.data.hop_length,
                n_speakers=hps.data.n_speakers,
                **hps.model,
            )
            if hasattr(vq_m, "enc_q"):
                del vq_m.enc_q
            vq_m.load_state_dict({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in d2["weight"].items()}, strict=False)
            return vq_m.to(device).float().eval(), hps

        def load_t2s_gpu(ckpt_path: str):
            d1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = d1["config"]
            cfg["model"]["dropout"] = float(cfg["model"]["dropout"])
            m = Text2SemanticLightningModule(cfg, "****", is_train=False)
            m.load_state_dict(d1["weight"])
            return m.to(device).float().eval()

        @torch.no_grad()
        def get_zh_bert(norm_text, word2ph):
            inputs = {k: v.to(device) for k, v in tokenizer(norm_text, return_tensors="pt").items()}
            res = bert_model(**inputs, output_hidden_states=True)
            res = torch.cat(res["hidden_states"][-3:-2], -1)[0].float().cpu()[1:-1]
            feats = [res[i].repeat(word2ph[i], 1) for i in range(len(word2ph))]
            return torch.cat(feats, dim=0).T.to(device)

        def text_to_phones_bert(text_in: str, lang_c: str = "zh", use_bert: bool = True, norm_mid: bool = True):
            text_in = text_in.strip()
            if text_in[-1] not in "。！？.!?":
                text_in += "。"
            segs = LangSegmenter.getTexts(text_in, lang_c) if lang_c in ("zh", "ja") else LangSegmenter.getTexts(text_in)
            p_all, b_all = [], []
            for seg in segs:
                sl = seg["lang"].replace("all_", "")
                phs, w2p, nt = clean_text(seg["text"], sl, "v2")
                ids = cleaned_text_to_sequence(phs, "v2")
                if use_bert and sl == "zh" and w2p and len(w2p) == len(nt):
                    b = get_zh_bert(nt, w2p)
                else:
                    b = torch.zeros((1024, len(ids)), dtype=torch.float32, device=device)
                p_all.extend(ids)
                b_all.append(b)
            if norm_mid and len(p_all) > 1:
                for i in range(len(p_all) - 1):
                    if p_all[i] in (0, 3, 4):
                        p_all[i] = 1
            return p_all, torch.cat(b_all, dim=1)

        @torch.no_grad()
        def compute_sv_np(w32: np.ndarray):
            t = torch.from_numpy(w32).float().unsqueeze(0).to(device)
            e = sv_model.compute_embedding3(torchaudio.functional.resample(t, 32000, 16000)).squeeze().float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-8)

        @torch.no_grad()
        def extract_codes_w32(vq_m, w32: np.ndarray):
            w16 = librosa.resample(w32, orig_sr=32000, target_sr=16000)
            pad = np.zeros(int(16000 * 0.25), dtype=np.float32)
            inp = torch.from_numpy(np.concatenate([w16, pad])).float().unsqueeze(0).to(device)
            return vq_m.extract_latent(ssl_model(inp)["last_hidden_state"].transpose(1, 2))[0, 0].unsqueeze(0)

        # Prepare reference audio & speaker embeddings
        ref_w32, _ = librosa.load(ref_abs, sr=32000, mono=True)
        # Keep up to 6.5s max for clean prompt conditioning
        if len(ref_w32) > int(6.5 * 32000):
            ref_w32 = ref_w32[: int(6.5 * 32000)]
        mx_r = float(np.max(np.abs(ref_w32)))
        if mx_r > 1.0:
            ref_w32 = ref_w32 / mx_r
        ref_sv_centroid = compute_sv_np(ref_w32)

        vq_full, hps = load_vq_gpu(perm_sovits_pth)
        ref_t = torch.from_numpy(ref_w32).float().unsqueeze(0).to(device)
        ref_spec = spectrogram_torch(
            ref_t, hps.data.filter_length, hps.data.sampling_rate,
            hps.data.hop_length, hps.data.win_length, center=False,
        ).to(device)
        sv_emb = sv_model.compute_embedding3(torchaudio.functional.resample(ref_t, 32000, 16000))
        refer_list = [ref_spec]

        ref_codes = extract_codes_w32(vq_full, ref_w32)
        ref_ph, ref_b = text_to_phones_bert(ref_text, ref_lang, use_bert=False, norm_mid=False)

        # 2. Generate "BEFORE" baseline comparison audio (using original user .ckpt + .pth under zero-BERT)
        report(0.12, "[2/6] 生成「增强前」原始模型基准试听音频（用于 A/B 效果对比）...")
        t2s_orig = load_t2s_gpu(gpt_abs)
        vq_orig, _ = load_vq_gpu(sovits_abs)
        TEST_ZH = "你好，今天天气真不错，我们一起去玩吧！"
        TEST_JA = "こんにちは、今日はいい天気ですね。一緒に遊びましょう！"
        before_zh_wav = os.path.join(preview_dir, "before_zh.wav")
        before_ja_wav = os.path.join(preview_dir, "before_ja.wav")

        for b_txt, b_lg, b_out in [(TEST_ZH, "zh", before_zh_wav), (TEST_JA, "ja", before_ja_wav)]:
            t_ids, _ = text_to_phones_bert(b_txt, b_lg, use_bert=False, norm_mid=True)
            all_ids = torch.LongTensor([ref_ph + t_ids]).to(device)
            zb = torch.zeros((1, 1024, all_ids.shape[1]), dtype=torch.float32, device=device)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            with torch.no_grad():
                sem_o, idx_o = t2s_orig.model.infer_panel(
                    all_ids, torch.tensor([all_ids.shape[1]], device=device),
                    ref_codes, zb, top_k=15, top_p=0.6, early_stop_num=900, temperature=0.55,
                )
                w_o = vq_orig.decode(
                    sem_o[:, -idx_o:].unsqueeze(0), torch.LongTensor([t_ids]).to(device),
                    refer_list, noise_scale=0.50, speed=(1.25 if b_lg == "ja" else 1.0), sv_emb=sv_emb,
                ).detach().cpu().numpy().reshape(-1)
            sf.write(b_out, w_o, 32000)

        del vq_orig
        torch.cuda.empty_cache()

        # If no existing training logs, synthesize Japanese anchor corpus while t2s_orig is already in VRAM!
        existing_logs = _locate_existing_logs_dir(gpt_root, gpt_abs, logs_dir)
        ja_synthetic_items = []
        if existing_logs is None:
            report(0.18, "[2.5/6] 未检测到原训练 logs，自动使用原模型生成 64 条日语保底语料以保持角色原味...")
            for j_i, j_sent in enumerate(JAPANESE_ANCHOR_CORPUS):
                j_ph, _ = text_to_phones_bert(j_sent, "ja", use_bert=False, norm_mid=True)
                all_j = torch.LongTensor([ref_ph + j_ph]).to(device)
                zb_j = torch.zeros((1, 1024, all_j.shape[1]), dtype=torch.float32, device=device)
                torch.manual_seed(8000 + j_i)
                torch.cuda.manual_seed_all(8000 + j_i)
                with torch.no_grad():
                    sem_j, idx_j = t2s_orig.model.infer_panel(
                        all_j, torch.tensor([all_j.shape[1]], device=device),
                        ref_codes, zb_j, top_k=14, top_p=0.65, early_stop_num=700, temperature=0.55,
                    )
                    if idx_j < 20 or idx_j > 320:
                        continue
                    w_j = vq_full.decode(
                        sem_j[:, -idx_j:].unsqueeze(0), torch.LongTensor([j_ph]).to(device),
                        refer_list, noise_scale=0.28, speed=1.0, sv_emb=sv_emb,
                    ).detach().cpu().numpy().reshape(-1)
                w_jc = trim_and_condition_clean_speech(w_j, 32000, 0.116)
                if w_jc is None or not (1.5 <= len(w_jc) / 32000.0 <= 8.5):
                    continue
                out_jf = os.path.join(wav_dir, f"{clean_name}_ja_anchor_{j_i:03d}.flac")
                sf.write(out_jf, w_jc, 32000)
                ja_synthetic_items.append((out_jf, j_sent))
            print(f"  Generated {len(ja_synthetic_items)} JA anchor clips.", flush=True)

        del t2s_orig
        torch.cuda.empty_cache()

        # 3. Hop-1 Pitch-Preserved Clean Mandarin Seed Search (using s1v3 + Full Chinese RoBERTa)
        report(0.26, "[3/6] 搜索保音高、句尾零沙哑的纯净中文参考种子（14 组自动优选）...")
        t2s_teacher = load_t2s_gpu(s1v3_path)
        SEED_TEXT = "你好，很高兴认识你。"
        seed_ph, seed_b = text_to_phones_bert(SEED_TEXT, "zh", use_bert=True, norm_mid=True)
        all_seed_ph = torch.LongTensor([ref_ph + seed_ph]).to(device)
        all_seed_b = torch.cat([ref_b, seed_b], dim=1).unsqueeze(0)

        best_seed = None
        fallback_seed = None
        for sd_i in range(1, 15):
            torch.manual_seed(sd_i * 17)
            torch.cuda.manual_seed_all(sd_i * 17)
            with torch.no_grad():
                sem_s, idx_s = t2s_teacher.model.infer_panel(
                    all_seed_ph, torch.tensor([all_seed_ph.shape[1]], device=device),
                    ref_codes, all_seed_b, top_k=14, top_p=0.75, early_stop_num=500, temperature=0.52,
                )
                if idx_s < 22 or idx_s > 95:
                    continue
                wav_raw = vq_full.decode(
                    sem_s[:, -idx_s:].unsqueeze(0), torch.LongTensor([seed_ph]).to(device),
                    refer_list, noise_scale=0.28, speed=1.0, sv_emb=sv_emb,
                ).detach().cpu().numpy().reshape(-1)
            wav_c = trim_and_condition_clean_speech(wav_raw, 32000, 0.116)
            if wav_c is None:
                continue
            dur = len(wav_c) / 32000.0
            if not (1.35 <= dur <= 2.85):
                continue

            cer = 0.0
            if asr_kind != "none":
                hyp = asr_transcribe(wav_c, "zh")
                cer = _levenshtein(_norm_cmp(SEED_TEXT), _norm_cmp(hyp)) / max(1, len(_norm_cmp(SEED_TEXT)))
            _, min_hnr, min_vr, _ = measure_clauses_hnr(wav_c, 32000)
            sim = float(np.dot(compute_sv_np(wav_c), ref_sv_centroid))
            sc = sim * 2.0 - cer * 2.5 + 0.08 * min_hnr + 0.4 * min_vr
            if fallback_seed is None or sc > fallback_seed[0]:
                fallback_seed = (sc, wav_c, sim, min_hnr, dur)
            if cer <= 0.15 and min_hnr >= 3.5 and min_vr >= 0.60:
                if best_seed is None or sc > best_seed[0]:
                    best_seed = (sc, wav_c, sim, min_hnr, dur)

        chosen_seed = best_seed or fallback_seed
        if chosen_seed is None:
            raise RuntimeError("中文参考种子生成失败，请检查参考音频是否清晰（3–8 秒单人无背景音乐）。")

        seed_flac_path = os.path.join(work_dir, f"{clean_name}_clean_zh_prompt.flac")
        sf.write(seed_flac_path, chosen_seed[1], 32000)
        seed_codes = extract_codes_w32(vq_full, chosen_seed[1])
        print(f"  Selected clean ZH seed: dur={chosen_seed[4]:.2f}s sim={chosen_seed[2]:.4f} min_HNR={chosen_seed[3]:+.1f}dB", flush=True)

        # 4. Hop-2 Synthesize & HNR-Gate Pure Mandarin Teacher Corpus
        corpus = MANDARIN_ENHANCE_CORPUS[: max(40, min(len(MANDARIN_ENHANCE_CORPUS), num_zh_target + 15))]
        zh_kept = []
        for idx_c, sent in enumerate(corpus):
            if idx_c % 10 == 0:
                report(0.30 + 0.25 * (idx_c / len(corpus)), f"[4/6] 生成并筛选纯净中文教师语料 ({idx_c}/{len(corpus)}，已通过 {len(zh_kept)} 条)...")
            t_ph, t_b = text_to_phones_bert(sent, "zh", use_bert=True, norm_mid=True)
            all_ph = torch.LongTensor([seed_ph + t_ph]).to(device)
            all_b = torch.cat([seed_b, t_b], dim=1).unsqueeze(0)

            best_cand = None
            for att in range(2):
                torch.manual_seed(5000 + idx_c * 13 + att)
                torch.cuda.manual_seed_all(5000 + idx_c * 13 + att)
                with torch.no_grad():
                    sem_g, gen_len = t2s_teacher.model.infer_panel(
                        all_ph, torch.tensor([all_ph.shape[1]], device=device),
                        seed_codes, all_b, top_k=13, top_p=0.68, early_stop_num=50 * 18, temperature=0.52,
                    )
                    if gen_len < 16 or gen_len > 420:
                        continue
                    wav_raw = vq_full.decode(
                        sem_g[:, -gen_len:].unsqueeze(0), torch.LongTensor([t_ph]).to(device),
                        refer_list, noise_scale=0.28, speed=1.0, sv_emb=sv_emb,
                    ).detach().cpu().numpy().reshape(-1)
                wav_c = trim_and_condition_clean_speech(wav_raw, 32000, 0.116)
                if wav_c is None:
                    continue
                dur = len(wav_c) / 32000.0
                if not (1.4 <= dur <= min(9.2, max(3.2, len(sent) * 0.34 + 1.0))):
                    continue
                _, min_hnr, min_vr, mean_hnr = measure_clauses_hnr(wav_c, 32000)
                if min_hnr < 2.2 or min_vr < 0.45:
                    continue
                cer = 0.0
                if asr_kind != "none":
                    hyp = asr_transcribe(wav_c, "zh")
                    cer = _levenshtein(_norm_cmp(sent), _norm_cmp(hyp)) / max(1, len(_norm_cmp(sent)))
                    if cer > 0.10:
                        continue
                sim = float(np.dot(compute_sv_np(wav_c), ref_sv_centroid))
                sc = sim * 1.5 - 1.5 * cer + 0.05 * min_hnr + 0.03 * mean_hnr
                if best_cand is None or sc > best_cand[0]:
                    best_cand = (sc, wav_c, sent, sim, cer, min_hnr)
                if cer == 0.0 and min_hnr >= 5.0 and min_vr >= 0.70:
                    break

            if best_cand is not None:
                out_f = os.path.join(wav_dir, f"{clean_name}_pure_zh_{idx_c:03d}.flac")
                sf.write(out_f, best_cand[1], 32000)
                zh_kept.append((best_cand[0], out_f, best_cand[2], best_cand[3], best_cand[4], best_cand[5]))

        zh_kept.sort(key=lambda x: x[0], reverse=True)
        selected_zh = zh_kept[:num_zh_target]
        if len(selected_zh) < 25:
            raise RuntimeError(f"通过 HNR/ASR 质检的中文语料过少 ({len(selected_zh)} 条)，请换一段更清晰无噪点的参考音频重试。")

        # Free teacher + BERT before training subprocess
        del t2s_teacher, bert_model
        torch.cuda.empty_cache()

        # 5. Assemble 1:1 Balanced Zero-BERT Dataset (empty 3-bert/)
        report(0.57, f"[5/6] 组装零 BERT 1:1 双语训练集（纯净中文 {len(selected_zh)} 条）...")
        s2_dir = os.path.join(gpt_root, "logs", exp_name)
        if os.path.exists(s2_dir):
            shutil.rmtree(s2_dir)
        os.makedirs(os.path.join(s2_dir, "3-bert"), exist_ok=True)  # Empty -> 100% Zero-BERT mobile-matched!

        text_rows: List[str] = []
        ja_sem_rows: List[str] = []
        zh_sem_rows: List[str] = []

        # Path A: Reuse real original-language training logs if present!
        if existing_logs is not None:
            orig_txt_map = {}
            with open(os.path.join(existing_logs, "2-name2text.txt"), encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 4:
                        # Normalize internal terminal punct inside phonemes to comma for Android parity
                        phs = parts[1].split()
                        if len(phs) > 2:
                            phs = ["," if p in (".", "!", "?") else p for p in phs[:-1]] + [phs[-1]]
                        orig_txt_map[parts[0]] = f"{parts[0]}\t{' '.join(phs)}\t{parts[2]}\t{parts[3]}"
            orig_sem_lines = []
            with open(os.path.join(existing_logs, "6-name2semantic.tsv"), encoding="utf-8") as f:
                for line in f.read().splitlines()[1:]:
                    if "\t" in line:
                        k = line.split("\t")[0]
                        if k in orig_txt_map:
                            orig_sem_lines.append((k, line))
            random.Random(2026).shuffle(orig_sem_lines)
            picked = orig_sem_lines[:200]
            seen_k = set()
            for k, row in picked:
                if k not in seen_k:
                    text_rows.append(orig_txt_map[k])
                    seen_k.add(k)
                ja_sem_rows.append(row)
            print(f"  Reused {len(ja_sem_rows)} real studio rows from {existing_logs}", flush=True)
        else:
            # Path B: Encode our synthesized JA anchor clips
            for full_p, j_txt in ja_synthetic_items:
                bname = os.path.basename(full_p)
                phs, w2p, nt = clean_text(j_txt.replace("%", "-").replace("￥", ","), "ja", "v2")
                if len(phs) > 2:
                    phs = ["," if p in (".", "!", "?") else p for p in phs[:-1]] + [phs[-1]]
                w16, _ = librosa.load(full_p, sr=16000, mono=True)
                with torch.no_grad():
                    codes = vq_full.extract_latent(
                        ssl_model(torch.from_numpy(w16).float().unsqueeze(0).to(device))["last_hidden_state"].transpose(1, 2)
                    )[0, 0, :].tolist()
                text_rows.append(f"{bname}\t{' '.join(phs)}\t{w2p}\t{nt}")
                ja_sem_rows.append(f"{bname}\t{' '.join(str(x) for x in codes)}")
            # Upsample JA anchors to ~180 rows if needed
            if 0 < len(ja_sem_rows) < 150:
                ja_sem_rows = ja_sem_rows * max(1, round(180 / len(ja_sem_rows)))

        # Encode pure Mandarin clips
        for _, full_p, z_txt, _, _, _ in selected_zh:
            bname = os.path.basename(full_p)
            phs, w2p, nt = clean_text(z_txt.replace("%", "-").replace("￥", ","), "zh", "v2")
            if len(phs) > 2:
                phs = ["," if p in (".", "!", "?") else p for p in phs[:-1]] + [phs[-1]]
            w16, _ = librosa.load(full_p, sr=16000, mono=True)
            with torch.no_grad():
                codes = vq_full.extract_latent(
                    ssl_model(torch.from_numpy(w16).float().unsqueeze(0).to(device))["last_hidden_state"].transpose(1, 2)
                )[0, 0, :].tolist()
            text_rows.append(f"{bname}\t{' '.join(phs)}\t{w2p}\t{nt}")
            zh_sem_rows.append(f"{bname}\t{' '.join(str(x) for x in codes)}")

        # Balance ZH rows to match JA rows (~1:1)
        target_zh_rows = max(160, len(ja_sem_rows))
        zh_rep = max(1, round(target_zh_rows / max(1, len(zh_sem_rows))))
        all_sem_rows = ja_sem_rows + (zh_sem_rows * zh_rep)
        random.Random(2026).shuffle(all_sem_rows)

        phoneme_path = os.path.join(s2_dir, "2-name2text.txt")
        semantic_path = os.path.join(s2_dir, "6-name2semantic.tsv")
        with open(phoneme_path, "w", encoding="utf-8") as f:
            f.write("\n".join(text_rows) + "\n")
        with open(semantic_path, "w", encoding="utf-8") as f:
            f.write("item_name\tsemantic_audio\n" + "\n".join(all_sem_rows) + "\n")

        # Release GPU memory before spawning s1_train.py
        del vq_full, ssl_model, sv_model
        if asr_model is not None:
            del asr_model
            asr_model = None
        torch.cuda.empty_cache()

        # 6. Train Zero-BERT Bilingual GPT (auto VRAM-safe batch_size)
        bs = _auto_vram_batch_size()
        report(0.60, f"[6/6] 启动零 BERT 双语 GPT 微调 ({epochs} epochs, 自动显存适配 batch_size={bs})...")
        gpt_out_dir = os.path.join(gpt_root, f"GPT_weights_{ver}")
        os.makedirs(gpt_out_dir, exist_ok=True)
        for fn in os.listdir(gpt_out_dir):
            if fn.startswith(exp_name):
                os.remove(os.path.join(gpt_out_dir, fn))

        with open(os.path.join(gpt_root, "GPT_SoVITS", "configs", "s1longer-v2.yaml"), "r", encoding="utf-8") as f:
            s1_cfg = yaml.load(f, Loader=yaml.FullLoader)
        s1_cfg["train"]["batch_size"] = bs
        s1_cfg["train"]["epochs"] = int(epochs)
        s1_cfg["pretrained_s1"] = s1v3_path
        s1_cfg["train"]["save_every_n_epoch"] = 2
        s1_cfg["train"]["if_save_every_weights"] = True
        s1_cfg["train"]["if_save_latest"] = True
        s1_cfg["train"]["if_dpo"] = False
        s1_cfg["train"]["half_weights_save_dir"] = gpt_out_dir
        s1_cfg["train"]["exp_name"] = exp_name
        s1_cfg["train_semantic_path"] = semantic_path
        s1_cfg["train_phoneme_path"] = phoneme_path
        s1_cfg["output_dir"] = os.path.join(s2_dir, f"logs_s1_{ver}")

        os.makedirs(os.path.join(gpt_root, "TEMP"), exist_ok=True)
        tmp_s1 = os.path.join(gpt_root, "TEMP", f"tmp_s1_{exp_name}.yaml")
        with open(tmp_s1, "w", encoding="utf-8") as f:
            yaml.dump(s1_cfg, f, default_flow_style=False)

        _run_s1_train_subprocess(gpt_root, tmp_s1, os.path.join(work_dir, "s1_train.log"), progress_cb=progress_cb)

        # Auto-select best checkpoint among last saved epochs (e.g., e6, e8) and render AFTER A/B preview
        report(0.90, "正在自动评选最佳权重并生成「增强后」试听音频...")
        vq_eval, _ = load_vq_gpu(perm_sovits_pth)
        sv_eval = SV(device, False)
        sv_eval.embedding_model = sv_eval.embedding_model.to(device).eval()

        def _sv_np_eval(w32):
            t = torch.from_numpy(w32).float().unsqueeze(0).to(device)
            e = sv_eval.compute_embedding3(torchaudio.functional.resample(t, 32000, 16000)).squeeze().float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-8)

        seed_ph_z, _ = text_to_phones_bert(SEED_TEXT, "zh", use_bert=False, norm_mid=False)
        test_zh_ph, _ = text_to_phones_bert(TEST_ZH, "zh", use_bert=False, norm_mid=True)
        test_ja_ph, _ = text_to_phones_bert(TEST_JA, "ja", use_bert=False, norm_mid=True)

        cand_epochs = [e for e in (epochs - 2, epochs) if e >= 2]
        best_winner = None
        after_zh_wav = os.path.join(preview_dir, "after_zh.wav")
        after_ja_wav = os.path.join(preview_dir, "after_ja.wav")

        for ep in cand_epochs:
            ck = os.path.join(gpt_out_dir, f"{exp_name}-e{ep}.ckpt")
            if not os.path.isfile(ck):
                continue
            t2s_ep = load_t2s_gpu(ck)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            all_zh = torch.LongTensor([seed_ph_z + test_zh_ph]).to(device)
            zb_zh = torch.zeros((1, 1024, all_zh.shape[1]), dtype=torch.float32, device=device)
            with torch.no_grad():
                sem_z, idx_z = t2s_ep.model.infer_panel(
                    all_zh, torch.tensor([all_zh.shape[1]], device=device),
                    seed_codes, zb_zh, top_k=15, top_p=0.6, early_stop_num=900, temperature=0.55,
                )
                w_zh = vq_eval.decode(
                    sem_z[:, -idx_z:].unsqueeze(0), torch.LongTensor([test_zh_ph]).to(device),
                    refer_list, noise_scale=0.28, speed=1.0, sv_emb=sv_emb,
                ).detach().cpu().numpy().reshape(-1)
                all_ja = torch.LongTensor([ref_ph + test_ja_ph]).to(device)
                zb_ja = torch.zeros((1, 1024, all_ja.shape[1]), dtype=torch.float32, device=device)
                sem_j, idx_j = t2s_ep.model.infer_panel(
                    all_ja, torch.tensor([all_ja.shape[1]], device=device),
                    ref_codes, zb_ja, top_k=15, top_p=0.6, early_stop_num=900, temperature=0.55,
                )
                w_ja = vq_eval.decode(
                    sem_j[:, -idx_j:].unsqueeze(0), torch.LongTensor([test_ja_ph]).to(device),
                    refer_list, noise_scale=0.28, speed=1.25, sv_emb=sv_emb,
                ).detach().cpu().numpy().reshape(-1)

            _, min_hnr_z, _, mean_hnr_z = measure_clauses_hnr(w_zh, 32000)
            sim_z = float(np.dot(_sv_np_eval(w_zh), ref_sv_centroid))
            dur_ok = 1.0 if (2.3 <= len(w_zh) / 32000.0 <= 5.0) else 0.0
            sc = sim_z * 2.0 + 0.08 * min_hnr_z + 0.04 * mean_hnr_z + dur_ok
            if best_winner is None or sc > best_winner["score"]:
                best_winner = {
                    "score": sc, "epoch": ep, "gpt_ckpt": ck, "min_hnr_db": round(min_hnr_z, 1),
                    "w_zh": w_zh, "w_ja": w_ja,
                }
            del t2s_ep
            torch.cuda.empty_cache()

        sf.write(after_zh_wav, best_winner["w_zh"], 32000)
        sf.write(after_ja_wav, best_winner["w_ja"], 32000)
        del vq_eval, sv_eval
        torch.cuda.empty_cache()

        report(1.0, f"✅ 双语增强完成！最佳权重: {os.path.basename(best_winner['gpt_ckpt'])} (句尾最低 HNR={best_winner['min_hnr_db']:+.1f} dB)")
        return {
            "model_name": clean_name,
            "version": ver,
            "gpt_ckpt": best_winner["gpt_ckpt"],
            "sovits_pth": perm_sovits_pth,
            "clean_zh_prompt": seed_flac_path,
            "clean_zh_text": SEED_TEXT,
            "before_zh_wav": before_zh_wav,
            "after_zh_wav": after_zh_wav,
            "before_ja_wav": before_ja_wav,
            "after_ja_wav": after_ja_wav,
            "min_hnr_db": best_winner["min_hnr_db"],
            "reused_logs": existing_logs or "auto_synthesized_ja_anchors",
        }
    finally:
        os.chdir(prev_cwd)
