# ZXGUI-Agent

面向 Android 真机的视觉 GUI Agent。模型根据屏幕截图、任务指令与执行历史选择下一步动作，测试框架通过 ADB 操作设备并保存逐步记录。

- [Agent 实现](agent.py) · [真机测试入口](run_tests.py) · [赛事开发指南](捧月2026决赛%20—%20选手开发指南.md)
- [10 条原始调试任务](tasks/tasks.json) · [扩展方法与生成命令](tasks/expanded/README.md) · [40 个模板和 80 条示例](tasks/expanded/CATALOG.md)

## 扩展任务集

从 10 条赛题样例出发，每条拆成 4 个可单独验收的目标，每个目标配置 6 组参数，共 **240 条候选指令**。其中开发集 160 条、留出集 80 条。这些数字表示用例设计规模，真机完成率需另行评测。

可以先固定同一个搜索词，比较哔哩哔哩中的四项操作。它们分别考察复合筛选、撤销单个条件、切换排序和区分作者。下面的命令只生成本地 JSON，无需手机、模型服务或第三方库。

```bash
python tasks/expanded/generate.py --template F01 F02 F03 F04 --variant football --annotated --out runs/filters.json
```

在[任务集使用说明](tasks/expanded/README.md)中可查看分组文件、前置条件、评测方法以及如何添加自定义素材。原始任务和扩展任务分开存放，`run_tests.py` 的默认输入保持不变。

## 轨迹采集与离线复核

[采集和复核指南](trajectory/README.md)涵盖逐步截图与动作记录、规则过滤、按模板抽检、离线 HTML 标注、首错分析和配对复测。下面的命令只创建本地计划并预览进度，不会连接手机或调用模型。

```bash
python -m trajectory plan runs/pilot --case-id F02_football
python -m trajectory collect runs/pilot v1
```
