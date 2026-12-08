# M00-Ans · 校园快递站派送与异常分流

[逐题答案索引](答案/索引.md) · [对应题目](../M00-Sub/题目/索引.md) · [实跑技术报告](work/05_report/technical_report.md)

按题号查解题思路、带注释的可运行示例、完整源码和实跑产物。数据由同级 `M00-Sub` 的题包定位，输出保存在 `M00-Ans/work/`。验证产物、模型与本地权重随工位保留。

## 运行

进入 `M00-Ans` 目录，使用已有的 `BaiQing3.10AI`。

| 命令 | 用途 |
|---|---|
| `python run.py 03` | 运行第 03 题 |
| `python run.py 01-10` | 依次运行一段题号 |
| `python run.py all` | 从数据准备跑到交付检查 |
| `python app.py replay --scheme A` | 直接回放主输入 |
| `python app.py live --scheme A` | 用最佳分类权重识别三张测试图 |

只跑某题时，先准备题目要求的前置产物。分类参考跑 3 轮，检测参考跑 12 轮。每次训练的数值可能随设备与执行条件有小幅变化。`work/06_team/team_log.md` 留有真实交接填写位置。
