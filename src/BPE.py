# -*- coding: utf-8 -*-
from collections import defaultdict, Counter
import re


class BPE:
    def __init__(self, num_merges):
        """
        num_merges: 合并操作的次数，即最终词表大小 = 初始字符数 + num_merges
        """
        self.num_merges = num_merges
        self.vocab = {}  # 词表，key为词元，value为索引（可选）
        self.merges = {}  # 合并规则，key为(pair)，value为合并后的词元
        self.char_to_id = {}  # 字符到ID的映射（用于编码）
        self.id_to_char = {}  # ID到字符的映射（用于解码）

    def train(self, corpus):
        """
        训练BPE模型
        corpus: 字符串列表，每个字符串是一个句子或文档
        """
        print("=" * 60)
        print("开始训练 BPE 模型")
        print("=" * 60)
        print(f"训练语料: {corpus}")
        print(f"合并次数: {self.num_merges}\n")

        # 第一步：将文本拆分为字符列表，并在每个单词后添加特殊的结束符（这里用空格表示词边界，简单起见不添加特殊符号）
        # 更常见的做法是在单词内部进行BPE，我们这里简化，直接对整个句子做字符拆分
        words = [list(sentence) for sentence in corpus]  # 每个句子变成字符列表

        # 统计初始词频（这里统计所有相邻对，BPE通常是在单词内部进行，为简单起见，我们在整个句子字符序列上统计）
        # 注意：真正的BPE是在单词内部进行，并添加单词边界标记（如</w>），这里简化处理。
        # 为更好演示，我们将每个句子视为一个词，不引入边界标记。

        # 为了方便，我们先将所有句子连接成一个大的字符列表（保留句子间的分隔，但合并时不跨句子）
        # 但合并规则应该基于整个语料的统计，我们将在每次合并时重新统计所有相邻对。

        # 初始化：将每个句子转换为字符列表的列表
        sequences = [list(sent) for sent in corpus]
        print("初始化序列（字符级别）:")
        for i, seq in enumerate(sequences):
            print(f"  句子 {i+1}: {seq}")

        # 构建初始词表（所有出现的字符）
        chars = set()
        for seq in sequences:
            chars.update(seq)
        self.vocab = {ch: i for i, ch in enumerate(chars)}  # 给每个字符一个ID
        self.char_to_id = self.vocab.copy()
        self.id_to_char = {i: ch for ch, i in self.vocab.items()}

        print(f"\n初始词表大小: {len(self.vocab)}")
        print(f"初始词表: {list(self.vocab.keys())}\n")

        # 开始合并循环
        print("-" * 60)
        print("开始迭代合并")
        print("-" * 60)

        for merge_i in range(self.num_merges):
            print(f"\n【第 {merge_i + 1} 轮合并】")

            # 统计所有相邻对的频率
            pair_counts = defaultdict(int)
            for seq in sequences:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_counts[pair] += 1

            if not pair_counts:
                print("  没有可合并的对，提前结束训练")
                break  # 没有可合并的对

            # 打印前5个高频对
            print(f"  当前所有相邻对的频率统计（前5个）:")
            sorted_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
            for pair, count in sorted_pairs[:5]:
                print(f"    {pair} -> 出现 {count} 次")

            # 找出频率最高的对
            best_pair = max(pair_counts, key=pair_counts.get)
            best_pair_str = ''.join(best_pair)

            print(f"\n  ✓ 选择最高频对: {best_pair} (出现 {pair_counts[best_pair]} 次)")
            print(f"  ✓ 合并为新词元: '{best_pair_str}'")

            # 记录合并规则
            self.merges[best_pair] = best_pair_str

            # 将新词元加入词表
            if best_pair_str not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[best_pair_str] = new_id
                # 注意：char_to_id 和 id_to_char 也更新，但新词元可能不是字符，我们仍保留映射方便解码
                self.char_to_id[best_pair_str] = new_id
                self.id_to_char[new_id] = best_pair_str
                print(f"  ✓ 新词元 '{best_pair_str}' 加入词表，ID: {new_id}")

            # 更新所有序列，将best_pair合并为best_pair_str
            new_sequences = []
            for seq in sequences:
                new_seq = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best_pair:
                        new_seq.append(best_pair_str)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                new_sequences.append(new_seq)
            sequences = new_sequences

            print(f"\n  更新后的序列:")
            for i, seq in enumerate(sequences):
                print(f"    句子 {i+1}: {seq}")

            print(f"  当前词表大小: {len(self.vocab)}")

        print("\n" + "=" * 60)
        print("训练完成!")
        print("=" * 60)
        print(f"最终词表大小: {len(self.vocab)}")
        print(f"合并规则数量: {len(self.merges)}\n")

    def encode(self, text):
        """
        将文本分词为BPE子词列表
        """
        print(f"\n{'='*60}")
        print(f"编码文本: '{text}'")
        print(f"{'='*60}")

        # 先将文本拆分为字符列表
        chars = list(text)
        print(f"初始字符序列: {chars}")

        # 应用合并规则（按照训练时的顺序依次合并）
        # 注意：需要按照训练时的合并顺序应用，因为后来的合并可能依赖于前面的合并
        # 我们将合并规则按照训练顺序存储，并依次应用
        merge_step = 0
        for pair, merged in self.merges.items():
            merge_step += 1
            original_chars = chars.copy()
            i = 0
            merge_count = 0
            while i < len(chars) - 1:
                if (chars[i], chars[i + 1]) == pair:
                    chars[i:i + 2] = [merged]
                    merge_count += 1
                else:
                    i += 1

            if merge_count > 0:
                print(f"\n应用合并规则 {merge_step}: {pair} -> '{merged}'")
                print(f"  合并前: {original_chars}")
                print(f"  合并后: {chars}")
                print(f"  合并次数: {merge_count}")

        print(f"\n最终分词结果: {chars}")
        print(f"词元数量: {len(chars)}")
        print(f"{'='*60}\n")

        return chars

    def decode(self, tokens):
        """
        将BPE子词列表还原为字符串（直接拼接）
        """
        print(f"\n{'='*60}")
        print(f"解码词元: {tokens}")
        print(f"{'='*60}")

        result = ''.join(tokens)
        print(f"解码结果: '{result}'")
        print(f"{'='*60}\n")

        return result


# 示例使用
if __name__ == "__main__":
    # 训练语料
    corpus = [
        "我喜欢自然语言处理",
        "自然语言处理很有趣",
        "我每天都学习自然语言处理",
        "人工智能是数学的产物，数学很重要",
        "小学都需要学习人工智能是很重要的",
        "概率在人工智能中有很大的重要作用"
    ]

    print("\n" + "🚀 " * 20)
    print("BPE (Byte Pair Encoding) 算法演示")
    print("🚀 " * 20 + "\n")

    bpe = BPE(num_merges=9)  # 进行5次合并
    bpe.train(corpus)

    print("\n" + "📊 " * 20)
    print("训练结果总结")
    print("📊 " * 20)
    print(f"\n最终词表 (共 {len(bpe.vocab)} 个词元):")
    for token, idx in sorted(bpe.vocab.items(), key=lambda x: x[1]):
        print(f"  [{idx:2d}] '{token}'")

    print(f"\n合并规则 (共 {len(bpe.merges)} 条):")
    for i, (pair, merged) in enumerate(bpe.merges.items(), 1):
        print(f"  规则 {i}: {pair} -> '{merged}'")

    print("\n" + "🔍 " * 20)
    print("编码测试")
    print("🔍 " * 20)

    # 测试分词
    test_text = "我喜欢自然语言处理"
    tokens = bpe.encode(test_text)

    # 测试解码
    decoded = bpe.decode(tokens)

    # 测试新句子
    print("\n" + "-" * 60)
    test_text2 = "自然语言处理是人工智能的重要分支"
    tokens2 = bpe.encode(test_text2)

    decoded2 = bpe.decode(tokens2)

    print("\n" + "✅ " * 20)
    print("演示完成!")
    print("✅ " * 20 + "\n")