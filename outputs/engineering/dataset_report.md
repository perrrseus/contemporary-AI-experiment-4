# Multi30k 数据准备与核验报告

审计时间：2026-12-03T21:59:15.963590+08:00。本报告仅进行数据读取、重分词和统计，没有模型训练或生成评价。

## 数据版本与完整性

- 数据源：`bentrevett/multi30k`，German → English。
- 固定 commit SHA：`4589883f3d09d4ef6361784e03f0ead219836469`。
- 预处理指纹：`e80b8576db014ecfa21dd501d600050ab73fadff7defea2016964fb99ce2d0c7`。
- train-only词表重建、全部样本重分词、Token ID与BOS/EOS边界核验通过。
- 没有空文本/缺失文本；原始split和样本编号顺序保留。

全部原始德英文本对与下载文件逐行一致，配对和顺序未改变。此项证明结构保真，不等于自动确认每句翻译的语义质量。

| Split | 样本数 | 德语内容Token | 英语内容Token | 德语OOV | 英语OOV |
|---|---:|---:|---:|---:|---:|
| train | 29,000 | 360,771 | 377,531 | 3.1042% | 1.3321% |
| validation | 1,014 | 12,810 | 13,308 | 4.6370% | 2.1716% |
| test | 1,000 | 12,102 | 12,968 | 3.9167% | 1.9818% |

OOV分母是对应split/语言的全部内容Token数，不含BOS/EOS/PAD；百分比显示至4位小数，JSON保留原始计数与数值。

## 词表与预处理

德语词表 **8,025**，英语词表 **6,225**，均含4个特殊标记。仅使用训练集、最低词频2；NFC与空白规范化、Moses分词、保留大小写和标点。

`PAD=0, UNK=1, BOS=2, EOS=3`。原始英文reference保持原文，不经UNK映射后再用作评价参考。

## 长度分布

长度按内容Token计（含标点，不含BOS/EOS/PAD）；分位数采用nearest-rank。完整逐长度直方图见结构化JSON。

| Split | 语言 | Min | Mean | P50 | P90 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | de | 2 | 12.440 | 12 | 18 | 20 | 25 | 44 |
| train | en | 4 | 13.018 | 12 | 18 | 20 | 25 | 40 |
| validation | de | 3 | 12.633 | 12 | 18 | 21 | 26 | 33 |
| validation | en | 4 | 13.124 | 13 | 18 | 20 | 26 | 30 |
| test | de | 5 | 12.102 | 11 | 17 | 19 | 25 | 31 |
| test | en | 5 | 12.968 | 12 | 18 | 21 | 27 | 33 |

长度分组仅从train德语长度确定：短句≤10，中句>10且≤14，长句>14。
最大生成步数固定为80（包括生成EOS，不含初始BOS）。

## 特殊标记与重复数据

| Split | 语言 | PAD | UNK | BOS | EOS |
|---|---|---:|---:|---:|---:|
| train | de | 0 | 11199 | 29000 | 29000 |
| train | en | 0 | 5029 | 29000 | 29000 |
| validation | de | 0 | 594 | 1014 | 1014 |
| validation | en | 0 | 289 | 1014 | 1014 |
| test | de | 0 | 474 | 1000 | 1000 |
| test | en | 0 | 257 | 1000 | 1000 |

此表针对存储时未Padding的序列，PAD应为0；批内动态Padding在加载时执行。

| Split | 原始重复文本对组数 | 原始重复额外行数 | 规范化后重复额外行数 |
|---|---:|---:|---:|
| train | 3 | 3 | 3 |
| validation | 0 | 0 | 0 |
| test | 0 | 0 | 0 |

跨split完全相同文本对的唯一交集数量：`{"train__validation": 0, "train__test": 0, "validation__test": 0}`。
所有原始重复样本均保留，未去重、删除、补齐或重新划分；重复统计不是处理流水线重复追加样本。
含替换字符的记录数：0；含非空白控制字符的记录数：0。

## 原始文本与处理样例

每个split固定展示第1、中间和最后一条。这里只检查文本/编码，不判断模型生成质量。

### train:0

德语原文：Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.

英语参考原文：Two young, White males are outside near many bushes.

德语规范化：Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.

德语Tokens：`["Zwei", "junge", "weiße", "Männer", "sind", "im", "Freien", "in", "der", "Nähe", "vieler", "Büsche", "."]`

德语IDs：`[2, 21, 85, 257, 31, 87, 22, 94, 7, 16, 112, 7920, 3211, 4, 3]`

德语原Token反分词：Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.

德语词表ID反解：Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.

英语规范化：Two young, White males are outside near many bushes.

英语Tokens：`["Two", "young", ",", "White", "males", "are", "outside", "near", "many", "bushes", "."]`

英语IDs：`[2, 19, 25, 15, 1165, 806, 17, 56, 83, 332, 1335, 5, 3]`

英语原Token反分词：Two young, White males are outside near many bushes.

英语词表ID反解：Two young, White males are outside near many bushes.

### train:14500

德语原文：Eine Frau in einem schwarz und weißen Pullover steht auf einem Bürgersteig.

英语参考原文：A woman with a black and white sweater standing on a walkway.

德语规范化：Eine Frau in einem schwarz und weißen Pullover steht auf einem Bürgersteig.

德语Tokens：`["Eine", "Frau", "in", "einem", "schwarz", "und", "weißen", "Pullover", "steht", "auf", "einem", "Bürgersteig", "."]`

德语IDs：`[2, 14, 17, 7, 6, 262, 9, 52, 249, 30, 11, 6, 181, 4, 3]`

德语原Token反分词：Eine Frau in einem schwarz und weißen Pullover steht auf einem Bürgersteig.

德语词表ID反解：Eine Frau in einem schwarz und weißen Pullover steht auf einem Bürgersteig.

英语规范化：A woman with a black and white sweater standing on a walkway.

英语Tokens：`["A", "woman", "with", "a", "black", "and", "white", "sweater", "standing", "on", "a", "walkway", "."]`

英语IDs：`[2, 6, 16, 14, 4, 26, 11, 23, 321, 37, 9, 4, 692, 5, 3]`

英语原Token反分词：A woman with a black and white sweater standing on a walkway.

英语词表ID反解：A woman with a black and white sweater standing on a walkway.

### train:28999

德语原文：Ein Mann in Shorts und Hawaiihemd lehnt sich über das Geländer eines Lotsenboots, mit Nebel und Bergen im Hintergrund.

英语参考原文：A man in shorts and a Hawaiian shirt leans over the rail of a pilot boat, with fog and mountains in the background.

德语规范化：Ein Mann in Shorts und Hawaiihemd lehnt sich über das Geländer eines Lotsenboots, mit Nebel und Bergen im Hintergrund.

德语Tokens：`["Ein", "Mann", "in", "Shorts", "und", "Hawaiihemd", "lehnt", "sich", "über", "das", "Geländer", "eines", "Lotsenboots", ",", "mit", "Nebel", "und", "Bergen", "im", "Hintergrund", "."]`

德语IDs：`[2, 5, 12, 7, 221, 9, 6070, 290, 25, 43, 44, 387, 45, 1, 8, 10, 1747, 9, 638, 22, 89, 4, 3]`

德语原Token反分词：Ein Mann in Shorts und Hawaiihemd lehnt sich über das Geländer eines Lotsenboots, mit Nebel und Bergen im Hintergrund.

德语词表ID反解：Ein Mann in Shorts und Hawaiihemd lehnt sich über das Geländer eines <unk>, mit Nebel und Bergen im Hintergrund.

英语规范化：A man in shorts and a Hawaiian shirt leans over the rail of a pilot boat, with fog and mountains in the background.

英语Tokens：`["A", "man", "in", "shorts", "and", "a", "Hawaiian", "shirt", "leans", "over", "the", "rail", "of", "a", "pilot", "boat", ",", "with", "fog", "and", "mountains", "in", "the", "background", "."]`

英语IDs：`[2, 6, 12, 7, 150, 11, 4, 2288, 24, 726, 78, 8, 675, 13, 4, 2233, 179, 15, 14, 2568, 11, 494, 7, 8, 100, 5, 3]`

英语原Token反分词：A man in shorts and a Hawaiian shirt leans over the rail of a pilot boat, with fog and mountains in the background.

英语词表ID反解：A man in shorts and a Hawaiian shirt leans over the rail of a pilot boat, with fog and mountains in the background.

### validation:0

德语原文：Eine Gruppe von Männern lädt Baumwolle auf einen Lastwagen

英语参考原文：A group of men are loading cotton onto a truck

德语规范化：Eine Gruppe von Männern lädt Baumwolle auf einen Lastwagen

德语Tokens：`["Eine", "Gruppe", "von", "Männern", "lädt", "Baumwolle", "auf", "einen", "Lastwagen"]`

德语IDs：`[2, 14, 38, 24, 243, 2746, 1, 11, 20, 891, 3]`

德语原Token反分词：Eine Gruppe von Männern lädt Baumwolle auf einen Lastwagen

德语词表ID反解：Eine Gruppe von Männern lädt <unk> auf einen Lastwagen

英语规范化：A group of men are loading cotton onto a truck

英语Tokens：`["A", "group", "of", "men", "are", "loading", "cotton", "onto", "a", "truck"]`

英语IDs：`[2, 6, 39, 13, 36, 17, 1662, 2532, 337, 4, 285, 3]`

英语原Token反分词：A group of men are loading cotton onto a truck

英语词表ID反解：A group of men are loading cotton onto a truck

### validation:507

德语原文：Ein Mann nimmt ein Foto von einem anderen Mann und seinen beiden Hunden auf ein paar grasbewachsenen Hügeln auf

英语参考原文：A man is taking a photo of another man and his two dogs on some grassy hills

德语规范化：Ein Mann nimmt ein Foto von einem anderen Mann und seinen beiden Hunden auf ein paar grasbewachsenen Hügeln auf

德语Tokens：`["Ein", "Mann", "nimmt", "ein", "Foto", "von", "einem", "anderen", "Mann", "und", "seinen", "beiden", "Hunden", "auf", "ein", "paar", "grasbewachsenen", "Hügeln", "auf"]`

德语IDs：`[2, 5, 12, 352, 15, 148, 24, 6, 99, 12, 9, 151, 534, 824, 11, 15, 307, 800, 6139, 11, 3]`

德语原Token反分词：Ein Mann nimmt ein Foto von einem anderen Mann und seinen beiden Hunden auf ein paar grasbewachsenen Hügeln auf

德语词表ID反解：Ein Mann nimmt ein Foto von einem anderen Mann und seinen beiden Hunden auf ein paar grasbewachsenen Hügeln auf

英语规范化：A man is taking a photo of another man and his two dogs on some grassy hills

英语Tokens：`["A", "man", "is", "taking", "a", "photo", "of", "another", "man", "and", "his", "two", "dogs", "on", "some", "grassy", "hills"]`

英语IDs：`[2, 6, 12, 10, 165, 4, 353, 13, 85, 12, 11, 27, 64, 114, 9, 87, 294, 2201, 3]`

英语原Token反分词：A man is taking a photo of another man and his two dogs on some grassy hills

英语词表ID反解：A man is taking a photo of another man and his two dogs on some grassy hills

### validation:1013

德语原文：Zwei Frauen in Rot und ein Mann, der aus einer transportablen Toilette kommt.

英语参考原文：Two women wearing red and a man coming out of a port-a-potty.

德语规范化：Zwei Frauen in Rot und ein Mann, der aus einer transportablen Toilette kommt.

德语Tokens：`["Zwei", "Frauen", "in", "Rot", "und", "ein", "Mann", ",", "der", "aus", "einer", "transportablen", "Toilette", "kommt", "."]`

德语IDs：`[2, 21, 46, 7, 702, 9, 15, 12, 8, 16, 55, 13, 1, 4939, 575, 4, 3]`

德语原Token反分词：Zwei Frauen in Rot und ein Mann, der aus einer transportablen Toilette kommt.

德语词表ID反解：Zwei Frauen in Rot und ein Mann, der aus einer <unk> Toilette kommt.

英语规范化：Two women wearing red and a man coming out of a port-a-potty.

英语Tokens：`["Two", "women", "wearing", "red", "and", "a", "man", "coming", "out", "of", "a", "port-a-potty", "."]`

英语IDs：`[2, 19, 50, 21, 32, 11, 4, 12, 649, 77, 13, 4, 1, 5, 3]`

英语原Token反分词：Two women wearing red and a man coming out of a port-a-potty.

英语词表ID反解：Two women wearing red and a man coming out of a <unk>.

### test:0

德语原文：Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt.

英语参考原文：A man in an orange hat starring at something.

德语规范化：Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt.

德语Tokens：`["Ein", "Mann", "mit", "einem", "orangefarbenen", "Hut", ",", "der", "etwas", "anstarrt", "."]`

德语IDs：`[2, 5, 12, 10, 6, 178, 108, 8, 16, 78, 1, 4, 3]`

德语原Token反分词：Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt.

德语词表ID反解：Ein Mann mit einem orangefarbenen Hut, der etwas <unk>.

英语规范化：A man in an orange hat starring at something.

英语Tokens：`["A", "man", "in", "an", "orange", "hat", "starring", "at", "something", "."]`

英语IDs：`[2, 6, 12, 7, 28, 91, 69, 2658, 20, 120, 5, 3]`

英语原Token反分词：A man in an orange hat starring at something.

英语词表ID反解：A man in an orange hat starring at something.

### test:500

德语原文：Ein Tisch voller gerahmter Bilder, ein Freiluftmarkt.

英语参考原文：A table full of pictures in frames, at an outdoor market.

德语规范化：Ein Tisch voller gerahmter Bilder, ein Freiluftmarkt.

德语Tokens：`["Ein", "Tisch", "voller", "gerahmter", "Bilder", ",", "ein", "Freiluftmarkt", "."]`

德语IDs：`[2, 5, 109, 267, 1, 928, 8, 15, 3753, 4, 3]`

德语原Token反分词：Ein Tisch voller gerahmter Bilder, ein Freiluftmarkt.

德语词表ID反解：Ein Tisch voller <unk> Bilder, ein Freiluftmarkt.

英语规范化：A table full of pictures in frames, at an outdoor market.

英语Tokens：`["A", "table", "full", "of", "pictures", "in", "frames", ",", "at", "an", "outdoor", "market", "."]`

英语IDs：`[2, 6, 98, 305, 13, 439, 7, 3567, 15, 20, 28, 251, 289, 5, 3]`

英语原Token反分词：A table full of pictures in frames, at an outdoor market.

英语词表ID反解：A table full of pictures in frames, at an outdoor market.

### test:999

德语原文：Ein Mädchen an einer Küste mit einem Berg im Hintergrund.

英语参考原文：A girl at the shore of a beach with a mountain in the distance.

德语规范化：Ein Mädchen an einer Küste mit einem Berg im Hintergrund.

德语Tokens：`["Ein", "Mädchen", "an", "einer", "Küste", "mit", "einem", "Berg", "im", "Hintergrund", "."]`

德语IDs：`[2, 5, 27, 23, 13, 825, 10, 6, 282, 22, 89, 4, 3]`

德语原Token反分词：Ein Mädchen an einer Küste mit einem Berg im Hintergrund.

德语词表ID反解：Ein Mädchen an einer Küste mit einem Berg im Hintergrund.

英语规范化：A girl at the shore of a beach with a mountain in the distance.

英语Tokens：`["A", "girl", "at", "the", "shore", "of", "a", "beach", "with", "a", "mountain", "in", "the", "distance", "."]`

英语IDs：`[2, 6, 33, 20, 8, 519, 13, 4, 90, 14, 4, 220, 7, 8, 469, 5, 3]`

英语原Token反分词：A girl at the shore of a beach with a mountain in the distance.

英语词表ID反解：A girl at the shore of a beach with a mountain in the distance.

## 可追溯文件

原始下载清单、下载时间及文件SHA256保存在data/source_manifest.json；处理文件的大小和SHA256、完整直方图、异常/重复样例及所有上述计数保存在dataset_statistics.json。数据与模型均不进入最终提交压缩包。
