# # -*- coding: utf-8 -*-
# """
# 从古籍语料自动生成 SFT 训练数据
# 用法:
#     python build_sft.py --corpus /path/pretrain_body_clean.txt --out sft_2000.json --target 2000
#     python build_sft.py --corpus ... --audit-only          # 只做质量审计
# """
# import re
# import os
# import json
# import random
# import argparse
# from collections import defaultdict, Counter

# random.seed(42)

# # ===================== 配置 =====================
# BOOKS = [
#     "三国演义", "西游记", "水浒传", "红楼梦", "聊斋志异",
#     "喻世明言", "警世明言", "警世通言", "醒世恒言",
#     "初刻拍案惊奇", "二刻拍案惊奇",
#     "儒林外史", "封神演义", "镜花缘", "东周列国志", "隋唐演义",
#     "说岳全传", "三侠五义", "儿女英雄传", "老残游记", "官场现形记",
#     "二十年目睹之怪现状", "孽海花", "浮生六记", "阅微草堂笔记",
# ]

# CH_PAT = re.compile(
#     r"第[一二三四五六七八九十百零〇两\d]{1,6}[回卷则篇折]\s*([^\n\r]{4,60})"
# )
# POEM_PAT = re.compile(
#     r"(?:诗曰|词曰|有诗为证|正是|但见)[：:\s]*\n?([^。]{6,200}。[^。]{0,200}。)"
# )

# ALIAS = {
#     "水浒传": [
#         ("宋江", "及时雨"), ("卢俊义", "玉麒麟"), ("吴用", "智多星"),
#         ("公孙胜", "入云龙"), ("关胜", "大刀"), ("林冲", "豹子头"),
#         ("秦明", "霹雳火"), ("呼延灼", "双鞭"), ("花荣", "小李广"),
#         ("柴进", "小旋风"), ("李应", "扑天雕"), ("朱仝", "美髯公"),
#         ("鲁智深", "花和尚"), ("武松", "行者"), ("董平", "双枪将"),
#         ("张清", "没羽箭"), ("杨志", "青面兽"), ("徐宁", "金枪手"),
#         ("索超", "急先锋"), ("戴宗", "神行太保"), ("刘唐", "赤发鬼"),
#         ("李逵", "黑旋风"), ("史进", "九纹龙"), ("穆弘", "没遮拦"),
#         ("雷横", "插翅虎"), ("李俊", "混江龙"), ("阮小二", "立地太岁"),
#         ("张横", "船火儿"), ("阮小五", "短命二郎"), ("张顺", "浪里白条"),
#         ("阮小七", "活阎罗"), ("杨雄", "病关索"), ("石秀", "拼命三郎"),
#         ("解珍", "两头蛇"), ("解宝", "双尾蝎"), ("燕青", "浪子"),
#         ("朱武", "神机军师"), ("黄信", "镇三山"), ("孙立", "病尉迟"),
#         ("宣赞", "丑郡马"), ("郝思文", "井木犴"), ("韩滔", "百胜将"),
#         ("彭玘", "天目将"), ("单廷珪", "圣水将"), ("魏定国", "神火将"),
#         ("萧让", "圣手书生"), ("裴宣", "铁面孔目"), ("欧鹏", "摩云金翅"),
#         ("邓飞", "火眼狻猊"), ("燕顺", "锦毛虎"), ("杨林", "锦豹子"),
#         ("凌振", "轰天雷"), ("蒋敬", "神算子"), ("吕方", "小温侯"),
#         ("郭盛", "赛仁贵"), ("安道全", "神医"), ("皇甫端", "紫髯伯"),
#         ("王英", "矮脚虎"), ("扈三娘", "一丈青"), ("鲍旭", "丧门神"),
#         ("樊瑞", "混世魔王"), ("孔明", "毛头星"), ("孔亮", "独火星"),
#         ("项充", "八臂哪吒"), ("李衮", "飞天大圣"), ("金大坚", "玉臂匠"),
#         ("马麟", "铁笛仙"), ("童威", "出洞蛟"), ("童猛", "翻江蜃"),
#         ("孟康", "玉幡竿"), ("侯健", "通臂猿"), ("陈达", "跳涧虎"),
#         ("杨春", "白花蛇"), ("郑天寿", "白面郎君"), ("陶宗旺", "九尾龟"),
#         ("宋清", "铁扇子"), ("乐和", "铁叫子"), ("龚旺", "花项虎"),
#         ("丁得孙", "中箭虎"), ("穆春", "小遮拦"), ("曹正", "操刀鬼"),
#         ("宋万", "云里金刚"), ("杜迁", "摸着天"), ("薛永", "病大虫"),
#         ("施恩", "金眼彪"), ("李忠", "打虎将"), ("周通", "小霸王"),
#         ("汤隆", "金钱豹子"), ("杜兴", "鬼脸儿"), ("邹渊", "出林龙"),
#         ("邹润", "独角龙"), ("朱贵", "旱地忽律"), ("朱富", "笑面虎"),
#         ("蔡福", "铁臂膊"), ("蔡庆", "一枝花"), ("李立", "催命判官"),
#         ("李云", "青眼虎"), ("焦挺", "没面目"), ("石勇", "石将军"),
#         ("孙新", "小尉迟"), ("顾大嫂", "母大虫"), ("张青", "菜园子"),
#         ("孙二娘", "母夜叉"), ("王定六", "活闪婆"), ("郁保四", "险道神"),
#         ("白胜", "白日鼠"), ("时迁", "鼓上蚤"), ("段景住", "金毛犬"),
#     ],
#     "三国演义": [
#         ("诸葛亮", "孔明"), ("刘备", "玄德"), ("关羽", "云长"),
#         ("张飞", "翼德"), ("赵云", "子龙"), ("曹操", "孟德"),
#         ("孙权", "仲谋"), ("周瑜", "公瑾"), ("吕布", "奉先"),
#         ("司马懿", "仲达"), ("马超", "孟起"), ("黄忠", "汉升"),
#         ("姜维", "伯约"), ("陆逊", "伯言"), ("鲁肃", "子敬"),
#         ("吕蒙", "子明"), ("庞统", "士元"), ("徐庶", "元直"),
#         ("荀彧", "文若"), ("郭嘉", "奉孝"), ("魏延", "文长"),
#         ("法正", "孝直"), ("张辽", "文远"), ("徐晃", "公明"),
#         ("张郃", "儁乂"), ("于禁", "文则"), ("乐进", "文谦"),
#         ("夏侯惇", "元让"), ("夏侯渊", "妙才"), ("曹仁", "子孝"),
#         ("甘宁", "兴霸"), ("太史慈", "子义"), ("黄盖", "公覆"),
#         ("程普", "德谋"), ("韩当", "义公"), ("周泰", "幼平"),
#         ("凌统", "公绩"), ("丁奉", "承渊"), ("徐盛", "文向"),
#     ],
#     "西游记": [
#         ("孙悟空", "齐天大圣"), ("猪八戒", "猪悟能"),
#         ("沙僧", "沙悟净"), ("唐僧", "玄奘"),
#         ("牛魔王", "平天大圣"), ("红孩儿", "圣婴大王"),
#         ("孙悟空", "美猴王"), ("孙悟空", "行者"),
#     ],
#     "红楼梦": [
#         ("贾宝玉", "怡红公子"), ("林黛玉", "潇湘妃子"),
#         ("薛宝钗", "蘅芜君"), ("贾探春", "蕉下客"),
#         ("史湘云", "枕霞旧友"), ("李纨", "稻香老农"),
#         ("贾迎春", "菱洲"), ("贾惜春", "藕榭"),
#         ("王熙凤", "凤辣子"), ("贾政", "存周"),
#     ],
# }

# REWRITE = {
#     "是谁": ["是什么人", "何许人也"],
#     "讲什么": ["梗概是什么", "主要情节是什么"],
#     "结局": ["最终下场", "最后如何"],
#     "特点": ["性格如何", "为人怎样"],
#     "什么故事": ["怎样的故事", "故事梗概"],
# }


# # ===================== 1. 切分书籍 =====================
# def split_books(txt, verbose=True):
#     """多策略切分：显式标记 → 裸书名行 → 均分兜底"""
#     parts = {}
#     names = "|".join(sorted(BOOKS, key=len, reverse=True))

#     # 策略1: 《书名》 / ===书名=== / 【书名】
#     pat1 = re.compile(r"[《=【\[]{1,3}\s*(" + names + r")\s*[》=】\]]{1,3}")
#     hits = [(m.start(), m.group(1)) for m in pat1.finditer(txt)]

#     # 策略2: 行首裸书名（独占一行）
#     if len(hits) < 3:
#         pat2 = re.compile(r"^\s*(" + names + r")\s*$", re.M)
#         hits = [(m.start(), m.group(1)) for m in pat2.finditer(txt)]

#     # 策略3: 文中首次出现书名（宽松）
#     if len(hits) < 3:
#         seen = set()
#         tmp = []
#         for m in re.finditer(names, txt):
#             n = m.group(1)
#             if n not in seen:
#                 seen.add(n)
#                 tmp.append((m.start(), n))
#         hits = sorted(tmp)

#     if len(hits) >= 2:
#         # 合并同名重复命中，保留首次
#         uniq, seen = [], set()
#         for pos, name in sorted(hits):
#             if name not in seen:
#                 seen.add(name)
#                 uniq.append((pos, name))
#         for i, (pos, name) in enumerate(uniq):
#             end = uniq[i + 1][0] if i + 1 < len(uniq) else len(txt)
#             if end - pos > 500:
#                 parts[name] = txt[pos:end]

#     if verbose:
#         print(f"[split] 切分出 {len(parts)} 本:")
#         for b, t in parts.items():
#             print(f"   {b:<16} {len(t):>9,} 字")
#     if not parts:
#         print("[split] ⚠️ 未能切分，请检查语料格式（打印前 300 字）:")
#         print(repr(txt[:300]))
#     return parts


# # ===================== 2. 回目提取 =====================
# def extract_chapters(book, text):
#     out, seen = [], set()
#     for m in CH_PAT.finditer(text):
#         title = re.sub(r"\s+", " ", m.group(1).strip())
#         title = title.strip(" ：:　")
#         if not (4 <= len(title) <= 50):
#             continue
#         if title in seen:
#             continue
#         seen.add(title)
#         body = text[m.end(): m.end() + 400].strip()
#         out.append({"book": book, "title": title, "body": body})
#     return out


# # ===================== 3. 各类生成器 =====================
# def gen_from_chapters(chapters, per_book=90):
#     """A类：回目问答（原文即答案，零幻觉）"""
#     tpl = [
#         "《{b}》中「{t}」这一回讲的是什么？",
#         "简述《{b}》「{t}」的情节。",
#         "《{b}》里「{t}」说的是什么事？",
#         "《{b}》「{t}」这一回的主要内容是什么？",
#     ]
#     data = []
#     for book, chs in chapters.items():
#         pool = list(chs)
#         random.shuffle(pool)
#         for c in pool[:per_book]:
#             t = c["title"]
#             segs = [s for s in re.split(r"[。！？]", c["body"]) if 6 < len(s) < 60]
#             lead = "。".join(segs[:2])
#             a = f"此回目为「{t}」。" + (lead + "。" if lead else "")
#             data.append({
#                 "book": book,
#                 "instruction": random.choice(tpl).format(b=book, t=t),
#                 "output": a.strip(),
#             })
#     return data


# def gen_poems(parts, limit=120):
#     """B类：诗词背诵"""
#     data, seen = [], set()
#     for book, txt in parts.items():
#         for m in POEM_PAT.finditer(txt):
#             poem = m.group(1).strip().replace("\n", "").replace(" ", "")
#             if not (20 < len(poem) < 160):
#                 continue
#             if poem in seen:
#                 continue
#             seen.add(poem)
#             data.append({
#                 "book": book,
#                 "instruction": f"《{book}》中以「{poem[:8]}」开头的诗句，全文是什么？",
#                 "output": poem,
#             })
#             if len(data) >= limit:
#                 return data
#     return data


# def gen_alias(parts):
#     """C类：人物绰号/字号（双向问答，需原文验证）"""
#     data = []
#     for book, pairs in ALIAS.items():
#         if book not in parts:
#             continue
#         txt = parts[book]
#         for name, alias in pairs:
#             if name not in txt or alias not in txt:
#                 continue
#             data.append({
#                 "book": book,
#                 "instruction": f"《{book}》中{name}的别称是什么？",
#                 "output": f"{name}的别称是「{alias}」。",
#             })
#             data.append({
#                 "book": book,
#                 "instruction": f"《{book}》里「{alias}」指的是谁？",
#                 "output": f"「{alias}」指的是{name}。",
#             })
#     return data


# def gen_plot_split(chapters, limit=500):
#     """D类：对偶回目拆上下句"""
#     data = []
#     for book, chs in chapters.items():
#         for c in chs:
#             halves = [h for h in re.split(r"[\s，,]+", c["title"]) if 4 <= len(h) <= 20]
#             if len(halves) != 2:
#                 continue
#             first = re.split(r"[。！？]", c["body"])[0] if c["body"] else ""
#             tail = first[:60] + "。" if 6 < len(first) else ""
#             for h in halves:
#                 data.append({
#                     "book": book,
#                     "instruction": f"《{book}》中「{h}」是怎么回事？",
#                     "output": f"此事见于「{c['title']}」一回。{tail}",
#                 })
#             if len(data) >= limit:
#                 return data
#     return data


# def augment_seed(seed, k=3):
#     """E类：种子数据同义改写扩增"""
#     out = list(seed)
#     for item in seed:
#         q = item.get("instruction", "")
#         if not q:
#             continue
#         for a, bs in REWRITE.items():
#             if a in q:
#                 for b in bs[: k - 1]:
#                     out.append({**item, "instruction": q.replace(a, b)})
#                 break
#     return out


# # ===================== 4. 清洗与均衡 =====================
# def clean_pool(pool):
#     clean, seen = [], set()
#     for d in pool:
#         q = d.get("instruction", "").strip()
#         a = d.get("output", "").strip()
#         if not (6 < len(q) < 80 and 8 < len(a) < 300):
#             continue
#         if q in seen:
#             continue
#         if "\ufffd" in a or a.count("。") > 8:
#             continue
#         if re.search(r"[a-zA-Z]{6,}", a):     # 混入英文噪声
#             continue
#         seen.add(q)
#         clean.append({"book": d.get("book", "未知"), "instruction": q, "output": a})
#     return clean


# def balance(clean, target):
#     by_book = defaultdict(list)
#     for d in clean:
#         by_book[d["book"]].append(d)
#     if not by_book:
#         return []
#     per = max(1, target // len(by_book))
#     final = []
#     for b, lst in sorted(by_book.items()):
#         random.shuffle(lst)
#         final += lst[:per]
#     # 不足则从剩余补齐
#     if len(final) < target:
#         used = {d["instruction"] for d in final}
#         rest = [d for d in clean if d["instruction"] not in used]
#         random.shuffle(rest)
#         final += rest[: target - len(final)]
#     random.shuffle(final)
#     return final[:target]


# # ===================== 5. 质量审计 =====================
# def audit(path, corpus_path=None):
#     data = json.load(open(path, encoding="utf-8"))
#     n = len(data)
#     print(f"\n{'='*50}\n审计报告: {path}\n{'='*50}")
#     print(f"总条数: {n}")
#     if n == 0:
#         return
#     print(f"平均问长: {sum(len(d['instruction']) for d in data)/n:.1f}")
#     print(f"平均答长: {sum(len(d['output']) for d in data)/n:.1f}")
#     dup = n - len({d["instruction"] for d in data})
#     print(f"重复问题: {dup}  {'✅' if dup == 0 else '❌'}")
#     print("书籍分布:", dict(Counter(d["book"] for d in data)))

#     if corpus_path and os.path.exists(corpus_path):
#         txt = open(corpus_path, encoding="utf-8").read()
#         bad = 0
#         for d in data:
#             core = re.sub(r"[「」《》。，、？：]", "", d["output"])[:20]
#             if core and core not in txt:
#                 bad += 1
#         rate = bad / n
#         print(f"疑似不在原文: {bad} ({rate:.1%})  {'✅' if rate < 0.15 else '⚠️'}")

#     print("\n随机样例 8 条:")
#     for d in random.sample(data, min(8, n)):
#         print(json.dumps(d, ensure_ascii=False))


# # ===================== 6. 主流程 =====================
# def build(corpus_path, out_path, target=2000, seed_path=None, per_book=90):
#     if not os.path.exists(corpus_path):
#         raise FileNotFoundError(corpus_path)
#     txt = open(corpus_path, encoding="utf-8").read()
#     print(f"[corpus] {len(txt):,} 字, 不同字符 {len(set(txt)):,}")

#     parts = split_books(txt)
#     if not parts:
#         raise RuntimeError("书籍切分失败，请检查语料格式或手动切分")

#     chapters = {b: extract_chapters(b, t) for b, t in parts.items()}
#     total_ch = sum(len(v) for v in chapters.values())
#     print(f"[chapters] 共提取 {total_ch} 个回目")
#     for b, c in chapters.items():
#         print(f"   {b:<16} {len(c):>4}")

#     pool = []
#     a = gen_from_chapters(chapters, per_book=per_book); pool += a
#     b = gen_poems(parts, limit=150);                    pool += b
#     c = gen_alias(parts);                               pool += c
#     d = gen_plot_split(chapters, limit=600);            pool += d
#     print(f"[gen] A回目={len(a)} B诗词={len(b)} C别名={len(c)} D拆句={len(d)}")

#     if seed_path and os.path.exists(seed_path):
#         seed = json.load(open(seed_path, encoding="utf-8"))
#         e = augment_seed(seed, k=3); pool += e
#         print(f"[gen] E种子扩增={len(e)} (原 {len(seed)})")

#     print(f"[pool] 原始 {len(pool)}")
#     clean = clean_pool(pool)
#     print(f"[clean] 清洗后 {len(clean)}")
#     final = balance(clean, target)

#     os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
#     json.dump(final, open(out_path, "w", encoding="utf-8"),
#               ensure_ascii=False, indent=2)
#     print(f"\n✅ 已保存 {len(final)} 条 → {out_path}")
#     if len(final) < target:
#         print(f"⚠️ 不足 {target}，可提高 --per-book 或补充种子数据")
#     audit(out_path, corpus_path)
#     return final


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--corpus", default="pretrain_body_clean.txt")
#     ap.add_argument("--out", default="0sft_2000.json")
#     ap.add_argument("--seed", default="0sft_data.json")
#     ap.add_argument("--target", type=int, default=2000)
#     ap.add_argument("--per-book", type=int, default=90)
#     ap.add_argument("--audit-only", action="store_true")
#     args = ap.parse_args()

#     if args.audit_only:
#         audit(args.out, args.corpus)
#     else:
#         build(args.corpus, args.out, args.target, args.seed, args.per_book)


# if __name__ == "__main__":
#     main()


################truck 数据集 ##########################
import json
import re, json

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WS   = re.compile(r"[ \t\u3000\xa0]+")
NL   = re.compile(r"\n\s*\n+")

def clean(s):
    if not s: return ""
    s = CTRL.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = WS.sub(" ", s)          # 全角空格/制表符 → 单空格
    s = NL.sub("\n", s)         # ✅ 内部连续空行压成一个换行
    return s.strip()

def baike_to_txt(src, dst, limit=2_000_000,
                 min_ans=20, max_ans=2000, sep="\n", eos=None):
    n_in = n_out = skip = 0
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip(): continue
            n_in += 1
            if n_in > limit: break
            d = json.loads(line)
            q = clean(d.get("title", "") + d.get("desc", ""))
            a = clean(d.get("answer", ""))
            if not (min_ans <= len(a) <= max_ans) or not q:
                skip += 1; continue
            fo.write(q + "\n" + a + (eos or "") + sep)   # ✅ 默认单换行
            n_out += 1
    print(f"读入 {n_in:,} → 写出 {n_out:,} | 过滤 {skip:,}")

baike_to_txt("baike/baike_qa_train.json", "baike/baike_pretrain.txt")


#                "D:/Project/AI/ZeroToTransformer/baike/baike_qa_trainPartial.json")

