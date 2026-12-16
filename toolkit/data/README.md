# 实验数据

| 语料 | 文件 | 来源 |
| --- | --- | --- |
| 凤尾鱼观测集 | `fugu_corpus.jsonl` | 96 条合成水产观测记录。生成脚本为 `toolkit/scripts/make_synthetic_corpus.py`，语料种子为 20260801 |
| 《三国演义》 | `datasets/bundled-e79409f17763ea3a/protected.jsonl` | Project Gutenberg，编号 23950 |
| 《西游记》 | `datasets/bundled-1c996fe8be7e39fc/protected.jsonl` | Project Gutenberg，编号 23962 |
| *Pride and Prejudice* | `datasets/bundled-f51bc8e8dd62c938/protected.jsonl` | Project Gutenberg，编号 1342 |

文学语料的相邻自然段组成一个条目，来源、条数与 SHA-256 记录在相应目录的 `dataset.json` 中。`fictitious_knowledge/` 保存语义知识型方法的虚构实体和属性材料。

五种实时方法均从选定的受保护 JSONL 读取训练原文。`fugu_public_mix.jsonl` 是早期示例随附的 50 条合成通用文本。[自定义语料格式](../../DATASET_FORMAT.md) · [来源与许可](../../NOTICE)

## 准备文学语料

在 Project Gutenberg 下载对应的 UTF-8 纯文本，保存为下表中的文件名。从 DataMark 根目录执行所需书目的命令，重新打开实验台即可选择该书。

| 书目 | 原文 | 准备命令 | 条目数 |
| --- | --- | --- | --- |
| 三国演义 | [23950-0.txt](https://mirror.csclub.uwaterloo.ca/gutenberg/2/3/9/5/23950/23950-0.txt) | `python toolkit/scripts/prepare_book.py 23950 23950-0.txt` | 678 |
| 西游记 | [23962-0.txt](https://mirror.csclub.uwaterloo.ca/gutenberg/2/3/9/6/23962/23962-0.txt) | `python toolkit/scripts/prepare_book.py 23962 23962-0.txt` | 554 |
| Pride and Prejudice | [1342-0.txt](https://mirror.csclub.uwaterloo.ca/gutenberg/1/3/4/1342/1342-0.txt) | `python toolkit/scripts/prepare_book.py 1342 1342-0.txt` | 407 |

两部中文小说按回切分，每连续四个自然段合为一条，沿用原实验每五条保留前四条的划分。英文小说在章内合并相邻自然段，每条约 295 个英文单词。脚本核对生成数据的 SHA-256 后再保存。
