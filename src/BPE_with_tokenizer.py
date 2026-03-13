# -*- coding: utf-8 -*-
from collections import defaultdict, Counter
import re


class BPEWithTokenizer:
    """
    结合 NLP 分词的 BPE 实现
    先进行词级别的分词，然后在每个词内部应用 BPE
    """
    def __init__(self, num_merges):
        """
        num_merges: 合并操作的次数
        """
        self.num_merges = num_merges
        self.vocab = {}  # 词表
        self.merges = {}  # 合并规则，按顺序存储
        self.word_freqs = {}  # 词频统计

    def get_words_from_corpus(self, corpus):
        """
        从语料中提取词并统计词频
        使用简单的正则表达式进行分词
        """
        word_freqs = defaultdict(int)

        for text in corpus:
            # 简单分词：按空格和标点符号分割
            # 中文按字符分，英文按单词分
            words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+|\d+', text)

            for word in words:
                # 在词尾添加特殊标记 </w> 表示词边界
                word_with_boundary = ' '.join(list(word)) + ' </w>'
                word_freqs[word_with_boundary] += 1

        return word_freqs

    def get_pairs(self, word):
        """
        获取词中所有相邻的字符对
        word: 字符列表，如 ['h', 'e', 'l', 'l', 'o', '</w>']
        """
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs

    def train(self, corpus):
        """
        训练 BPE 模型
        corpus: 字符串列表
        """
        print("=" * 70)
        print("开始训练 BPE 模型（结合 NLP 分词）")
        print("=" * 70)
        print(f"训练语料: {corpus}")
        print(f"合并次数: {self.num_merges}\n")

        # 第一步：分词并统计词频
        print("【步骤 1】分词并统计词频")
        print("-" * 70)
        self.word_freqs = self.get_words_from_corpus(corpus)

        print(f"提取到 {len(self.word_freqs)} 个不同的词:")
        for word, freq in sorted(self.word_freqs.items(), key=lambda x: x[1], reverse=True):
            print(f"  '{word}' -> 出现 {freq} 次")

        # 构建初始词表（所有字符 + </w>）
        vocab = set()
        for word in self.word_freqs.keys():
            vocab.update(word.split())

        self.vocab = {char: idx for idx, char in enumerate(sorted(vocab))}

        print(f"\n初始词表大小: {len(self.vocab)}")
        print(f"初始词表: {sorted(self.vocab.keys())}\n")

        # 第二步：迭代合并
        print("=" * 70)
        print("【步骤 2】开始迭代合并")
        print("=" * 70)

        for merge_i in range(self.num_merges):
            print(f"\n【第 {merge_i + 1} 轮合并】")

            # 统计所有词中的字符对频率
            pair_freqs = defaultdict(int)

            for word, freq in self.word_freqs.items():
                symbols = word.split()
                for i in range(len(symbols) - 1):
                    pair_freqs[(symbols[i], symbols[i + 1])] += freq

            if not pair_freqs:
                print("  没有可合并的对，提前结束训练")
                break

            # 打印前 5 个高频对
            print(f"  当前字符对频率统计（前5个）:")
            sorted_pairs = sorted(pair_freqs.items(), key=lambda x: x[1], reverse=True)
            for pair, freq in sorted_pairs[:5]:
                print(f"    {pair} -> 出现 {freq} 次")

            # 找出频率最高的对
            best_pair = max(pair_freqs, key=pair_freqs.get)
            best_pair_merged = ''.join(best_pair)

            print(f"\n  ✓ 选择最高频对: {best_pair} (出现 {pair_freqs[best_pair]} 次)")
            print(f"  ✓ 合并为新词元: '{best_pair_merged}'")

            # 记录合并规则（保持顺序）
            self.merges[best_pair] = best_pair_merged

            # 更新词表
            if best_pair_merged not in self.vocab:
                self.vocab[best_pair_merged] = len(self.vocab)
                print(f"  ✓ 新词元 '{best_pair_merged}' 加入词表，ID: {self.vocab[best_pair_merged]}")

            # 更新所有词，应用合并规则
            new_word_freqs = {}
            for word, freq in self.word_freqs.items():
                # 将 best_pair 合并
                new_word = word.replace(' '.join(best_pair), best_pair_merged)
                new_word_freqs[new_word] = freq

            self.word_freqs = new_word_freqs

            # 显示更新后的词
            print(f"\n  更新后的词（前5个）:")
            for i, (word, freq) in enumerate(sorted(self.word_freqs.items(), key=lambda x: x[1], reverse=True)[:5]):
                print(f"    '{word}' -> {freq} 次")

            print(f"  当前词表大小: {len(self.vocab)}")

        print("\n" + "=" * 70)
        print("训练完成!")
        print("=" * 70)
        print(f"最终词表大小: {len(self.vocab)}")
        print(f"合并规则数量: {len(self.merges)}\n")

    def encode(self, text):
        """
        对文本进行 BPE 编码
        """
        print(f"\n{'='*70}")
        print(f"编码文本: '{text}'")
        print(f"{'='*70}")

        # 先分词
        words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+|\d+', text)
        print(f"分词结果: {words}")

        encoded_words = []

        for word in words:
            print(f"\n处理词: '{word}'")

            # 将词转换为字符序列并添加词边界标记
            word_chars = ' '.join(list(word)) + ' </w>'
            print(f"  初始: {word_chars}")

            # 应用所有合并规则
            for pair, merged in self.merges.items():
                if ' '.join(pair) in word_chars:
                    old_word = word_chars
                    word_chars = word_chars.replace(' '.join(pair), merged)
                    if old_word != word_chars:
                        print(f"  应用规则 {pair} -> '{merged}': {word_chars}")

            # 分割成词元列表
            tokens = word_chars.split()
            print(f"  最终词元: {tokens}")
            encoded_words.extend(tokens)

        print(f"\n完整编码结果: {encoded_words}")
        print(f"词元总数: {len(encoded_words)}")
        print(f"{'='*70}\n")

        return encoded_words

    def decode(self, tokens):
        """
        将 BPE 词元解码为文本
        """
        print(f"\n{'='*70}")
        print(f"解码词元: {tokens}")
        print(f"{'='*70}")

        # 拼接所有词元，移除空格和词边界标记
        text = ''.join(tokens).replace('</w>', ' ').strip()

        print(f"解码结果: '{text}'")
        print(f"{'='*70}\n")

        return text


# 示例使用
if __name__ == "__main__":
    # 训练语料（中英文混合）
    corpus = [
        "我喜欢自然语言处理",
        "自然语言处理很有趣",
        "我每天都学习自然语言处理",
        "natural language processing is interesting",
        "I love natural language processing",
        "processing text with algorithms",
    ]

    print("\n" + "🚀 " * 25)
    print("BPE (Byte Pair Encoding) 算法演示 - 结合 NLP 分词")
    print("🚀 " * 25 + "\n")

    bpe = BPEWithTokenizer(num_merges=130)
    bpe.train(corpus)

    print("\n" + "📊 " * 25)
    print("训练结果总结")
    print("📊 " * 25)
    print(f"\n最终词表 (共 {len(bpe.vocab)} 个词元):")
    for token, idx in sorted(bpe.vocab.items(), key=lambda x: x[1])[:30]:
        print(f"  [{idx:2d}] '{token}'")
    if len(bpe.vocab) > 30:
        print(f"  ... 还有 {len(bpe.vocab) - 30} 个词元")

    print(f"\n合并规则 (共 {len(bpe.merges)} 条):")
    for i, (pair, merged) in enumerate(bpe.merges.items(), 1):
        print(f"  规则 {i}: {pair} -> '{merged}'")

    print("\n" + "🔍 " * 25)
    print("编码测试")
    print("🔍 " * 25)

    # 测试中文
    test_text1 = "我喜欢自然语言处理"
    tokens1 = bpe.encode(test_text1)
    decoded1 = bpe.decode(tokens1)

    # 测试英文
    test_text2 = "natural language processing"
    tokens2 = bpe.encode(test_text2)
    decoded2 = bpe.decode(tokens2)

    # 测试新句子
    test_text3 = "我学习processing算法"
    tokens3 = bpe.encode(test_text3)
    decoded3 = bpe.decode(tokens3)

    print("\n" + "✅ " * 25)
    print("演示完成!")
    print("✅ " * 25 + "\n")
