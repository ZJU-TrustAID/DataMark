# 实验数据

| 语料 | 文件 | 来源 |
| --- | --- | --- |
| 凤尾鱼观测集 | `fugu_corpus.jsonl` | 96 条合成水产观测记录。生成脚本为 `toolkit/scripts/make_synthetic_corpus.py`，语料种子为 20260801 |
| 《三国演义》 | `datasets/bundled-e79409f17763ea3a/protected.jsonl` | Project Gutenberg，编号 23950 |
| 《西游记》 | `datasets/bundled-1c996fe8be7e39fc/protected.jsonl` | Project Gutenberg，编号 23962 |
| *Pride and Prejudice* | `datasets/bundled-f51bc8e8dd62c938/protected.jsonl` | Project Gutenberg，编号 1342 |

文学语料的相邻自然段组成一个条目，来源、条数与 SHA-256 记录在相应目录的 `dataset.json` 中。`fictitious_knowledge/` 保存语义知识型方法的虚构实体和属性材料。

五种实时方法均从选定的受保护 JSONL 读取训练原文。`fugu_public_mix.jsonl` 是早期示例随附的 50 条合成通用文本。[自定义语料格式](../../DATASET_FORMAT.md) · [来源与许可](../../NOTICE)
