import re
import os

def clean_novel_file(filepath, output_path):
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()

    raw = re.sub(r'（原文）', '', raw)
    raw = re.sub(r'^首页.*?\n', '', raw, flags=re.MULTILINE)
    raw = re.sub(r'开源在此\s*。?', '', raw)

    book_list_pattern = r'(?:红楼梦|西游记|水浒传|三国演义|聊斋志异|喻世明言|警世通言|醒世恒言|初刻拍案惊奇|二刻拍案惊奇)\s*(?:（原文）)?\s*\n?'
    raw = re.sub(book_list_pattern, '', raw)

    lines = raw.split('\n')
    content_lines = []
    toc_count = 0
    for line in lines:
        stripped = line.strip()
        if re.match(r'^第[一二三四五六七八九十百千零\d]+[回章节卷]\s+\S+', stripped):
            if len(stripped) < 30:
                toc_count += 1
                continue
        content_lines.append(line)
    print(f"  去掉了 {toc_count} 行目录")
    raw = '\n'.join(content_lines)

    chapter_pattern = r'(第[一二三四五六七八九十百千零\d]+[回章节卷][^\n]*)'
    parts = re.split(chapter_pattern, raw)
    chapters = []
    current = ""
    for part in parts:
        if re.match(chapter_pattern, part):
            if current.strip():
                chapters.append(current.strip())
            current = part + "\n"
        else:
            current += part
    if current.strip():
        chapters.append(current.strip())

    def chapter_number(title):
        m = re.search(r'第([一二三四五六七八九十百千零\d]+)[回章节卷]', title)
        if not m:
            return 99999
        num_str = m.group(1)
        cn_nums = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
                   '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
                   '百': 100, '千': 1000, '零': 0}
        if num_str.isdigit():
            return int(num_str)
        result = 0
        temp = 0
        for ch in num_str:
            if ch in cn_nums:
                val = cn_nums[ch]
                if val in (10, 100, 1000):
                    if temp == 0:
                        temp = 1
                    result += temp * val
                    temp = 0
                else:
                    temp = val
            else:
                return 99999
        result += temp
        return result

    chapters.sort(key=lambda c: chapter_number(c.split('\n')[0]))

    cleaned = []
    for ch in chapters:
        ch = ch.strip()
        if len(ch) < 100:
            continue
        ch = ch.replace('<|endoftext|>', '')
        cleaned.append(ch + "\n<|endoftext|>")

    with open(output_path, "w", encoding="utf-8") as f:
        for ch in cleaned:
            f.write(ch + "\n\n")

    total_chars = sum(len(ch) for ch in cleaned)
    print(f"  共 {len(cleaned)} 章，总字数 {total_chars:,}")
    print(f"  保存到: {output_path}")
    return cleaned


# ===== ✅ 修改：同时支持单文件和目录 =====
input_path = "all_merged.txt"          # 你的输入路径（可以是文件或目录）
output_dir = "cleaned_novels"
os.makedirs(output_dir, exist_ok=True)

if os.path.isfile(input_path):
    # 单个文件
    print(f"处理文件: {input_path}")
    out_name = os.path.splitext(os.path.basename(input_path))[0] + "_cleaned.txt"
    clean_novel_file(input_path, os.path.join(output_dir, out_name))

elif os.path.isdir(input_path):
    # 目录下所有 txt 文件
    for fname in os.listdir(input_path):
        if fname.endswith(".txt"):
            print(f"\n处理: {fname}")
            clean_novel_file(
                os.path.join(input_path, fname),
                os.path.join(output_dir, fname)
            )

else:
    print(f"路径不存在: {input_path}")