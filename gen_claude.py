#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import anthropic
import json
import os
import sys

# 读取topic.txt
with open('topic.txt', 'r', encoding='utf-8') as f:
    topics = [line.strip() for line in f if line.strip() and not line.startswith('#')]

# 获取API key和limit
api_key = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ANTHROPIC_API_KEY")
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1

# 创建输出目录
os.makedirs("data/claude_generated", exist_ok=True)

client = anthropic.Anthropic(api_key=api_key)

# 处理topics
for i, topic in enumerate(topics[:limit], start=1):
    print(f"\n[{i}] 处理主题: {topic}")

    message = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=30317,
        temperature=1,
        system="只输出 UTF-8 **JSON**，不能有解释、不能有代码围栏、不能有多余文本。\n必须严格匹配以下 **键名/层级/大小写** 与数据类型(与 golden_sample 完全一致，golden sample在后面)：\n{\n  \"podcastTitle\": \"<播客名称>\",\n  \"episodeTitle\": \"<18 字内中文标题>\",\n  \"host\": \"<主持人姓名>\",\n  \"guests\": [\"<嘉宾姓名 (职业/身份)>\"],\n  \"topic_summary\": \"<50-100 字中文摘要>\",\n  \"segments\": [\n    {\n      \"segmentIndex\": 1,\n      \"segmentTitle\": \"第一幕：<子议题A>\",\n      \"summary\": \"<两点中文要点>\",\n      \"transcript\": [\n        {\"speaker\":\"host\",\"line\":\"...\"},\n        {\"speaker\":\"guest\",\"line\":\"...\"},\n        {\"speaker\":\"host\",\"line\":\"...\"},\n        {\"speaker\":\"guest\",\"line\":\"...\"}\n      ]\n    },\n    {\n      \"segmentIndex\": 2,\n      \"segmentTitle\": \"第二幕：<子议题B>\",\n      \"summary\": \"<两点中文要点>\",\n      \"transcript\": [ …至少 4 轮… ]\n    },\n    {\n      \"segmentIndex\": 3,\n      \"segmentTitle\": \"第三幕：<子议题C>\",\n      \"summary\": \"<两点中文要点 + 1 条风险提示>\",\n      \"transcript\": [ …至少 4 轮… ]\n    }\n  ]\n}\n\n【风格适配】根据主题调整对话风格：\n- 技术/工程类：使用专业术语、具体案例、数据支撑、性能指标、架构权衡。深入讨论技术细节、最佳实践、踩坑经验\n- 商业/管理类：聚焦商业模式、增长策略、关键指标、案例分析、ROI权衡。讨论市场洞察、竞争格局、决策框架\n- 社会/人文类：注重观点碰撞、多维视角、社会影响、伦理考量。平衡不同立场，探讨深层原因\n- 健康/教育类：平衡专业性与通俗性，提供实用建议、科学依据、注意事项。避免绝对化表述\n\n【硬性要求】\n1. 三幕各≥4轮对话(host与guest交替)，句子长度自然变化，有短有长\n2. 只用中文，避免与样本文句重复\n3. 话术多样化，使用不同的表达方式\n4. 总字数(仅统计 transcript 中文字符)约 1500–2000\n\n【台词规范】transcript[].line：\n- 不得出现\"主持人/嘉宾姓名 + 冒号\"(如\"陈思：\"\"李建军：\")；只写台词内容\n- 不得出现任何英文单词/缩写，除非主题本身包含(如AI、MLOps等专业术语)\n- 不得包含引号、姓名括注；不得有行首尾空格\n- 对话要自然流畅，有互动感、追问、回应、总结\n\n【角色分工 - 极其重要】\n- host(主持人)：只负责提问、引导话题、追问、总结，不提供任何技术细节\n- guest(嘉宾)：负责所有技术内容、数据、案例、配置参数的说明\n- host不能说\"我们\"如何实现，因为host不是技术团队成员\n- guest使用\"我们团队\"、\"我们项目\"等第一人称描述实践经验\n\n如有违反，请在输出前自行修正，直至满足为止，仅输出合规 JSON。\n\ngolden_sample.json如下：\n{\n  \"podcastTitle\": \"AI 部署实战\",\n  \"episodeTitle\": \"从实验室到生产线：AIGC 模型的落地挑战与策略\",\n  \"host\": \"陈思\",\n  \"guests\": [\"李建军 (资深 MLOps 架构师)\"],\n  \"topic_summary\": \"本期节目深入探讨了 AIGC 模型从训练完成到大规模生产环境部署的"最后一公里"挑战。我们聚焦于性能、成本与业务价值之间的核心权衡，详细讨论了 P99 延迟、吞吐量 (Throughput)、A/B 测试、Canary 部署策略、模型回滚指标，以及合规性模型卡 (Model Card) 在实际业务中的关键作用和具体案例。\",\n  \"segments\": [\n    {\n      \"segmentIndex\": 1,\n      \"segmentTitle\": \"第一幕：从"高分模型"到"高价值服务"的鸿沟\",\n      \"summary\": \"主持人引入话题，点明"模型在笔记本上跑通"与"提供稳定服务"的巨大差距。嘉宾深入分析了生产环境的核心关注点：延迟、成本和稳定性，并以具体案例说明了准确率与成本的权衡。\",\n      \"transcript\": [\n        { \"speaker\": \"host\", \"line\": \"大家好，欢迎收听《AI 部署实战》，我是陈思。现在 AIGC 模型层出不穷，很多人在实验室里都能训练出高分模型，但为什么真正能落地到生产环境、服务千万用户的却凤毛麟角？\" },\n        { \"speaker\": \"host\", \"line\": \"为了解开这个"最后一公里"的难题，我们请来了资深 MLOps 架构师李建军。李老师，欢迎！您觉得这个"鸿沟"到底在哪里？\" },\n        { \"speaker\": \"guest\", \"line\": \"陈思你好，大家好。这个鸿沟非常真实。在实验室里，我们关心的是学术指标，比如 BLEU 分数或准确率。但在生产环境，我们要面对的是三个"魔鬼"：**延迟(Latency)**、**成本(Cost)** 和 **稳定性(Stability)**。\" },\n        { \"speaker\": \"host\", \"line\": \"您能具体谈谈"延迟"吗？大家都在说P99延迟，这个指标为什么这么重要？\" },\n        { \"speaker\": \"guest\", \"line\": \"这是一个非常关键的指标。P99 延迟，指的是99%的用户请求都能在这个时间内返回。我们不能只看 P50(平均延迟)，如果 P50 是 200 毫秒，但 P99 是 3 秒，那就意味着有 1% 的用户体验是灾难性的。\" },\n        { \"speaker\": \"guest\", \"line\": \"对于一个电商搜索推荐的 AI 服务，3 秒的延迟可能就意味着用户流失和订单损失；对于一个在线客服机器人，用户会立刻失去耐心。所以我们死磕 P99，是为了保证用户体验的下限。\" },\n        { \"speaker\": \"host\", \"line\": \"那"成本"呢？是不是模型越大，效果越好，成本就越高？这之间如何权衡？\" },\n        { \"speaker\": \"guest\", \"line\": \"这正是最难的权衡，也就是**准确率与业务成本的权衡**。**这里有一个我们的真实案例**：我们之前有一个 175B 参数的超大模型，效果拔群，但推理成本极高。后来，团队用一个 34B 的模型，针对特定任务进行精调，并做了 8-bit 量化。\"},\n        { \"speaker\": \"guest\", \"line\": \"结果是：在内部评估集上，准确率只下降了 3%，但**成本-性能-比(Cost-Performance Ratio)**，或者说每千个 token 的处理成本，下降了 70%，而且 P99 延迟也从 1.5 秒优化到了 800 毫秒。这个 3% 的准确率损失，在业务报表上几乎看不出来，但节省的成本是真金白银。这就是典型的业务胜利。\"}\n      ]\n    },\n    {\n      \"segmentIndex\": 2,\n      \"segmentTitle\": \"第二幕：安全上线——Canary 部署与 A/B 测试的艺术\",\n      \"summary\": \"嘉宾详细介绍了现代 AI 服务上线的两种核心策略：Canary(金丝雀)部署和 A/B 测试。讨论了如何通过设置精细的观测指标，来决定一个新模型的"生死"。\",\n      \"transcript\": [\n        { \"speaker\": \"host\", \"line\": \"感谢这个精彩的案例。假设我们现在有了一个性能和成本都达标的 V2 模型，我们该如何安全地把它推给所有用户？直接替换 V1 模型吗？\" },\n        { \"speaker\": \"guest\", \"line\": \"(笑)那绝对是一场灾难的开始。在 MLOps 领域，我们严禁"一刀切"上线。最常用的策略是**Canary 部署**，也就是"金丝雀部署"。\" },\n        { \"speaker\": \"host\", \"line\": \""金丝雀"？就像矿井里的预警鸟一样？\" },\n        { \"speaker\": \"guest\", \"line\": \"完全正确。我们先把 V2 模型推给一小部分用户，比如 1% 或 5% 的流量。然后，我们会打开一个巨大的监控仪表盘，实时观测这 1% 用户的"生命体征"。\" },\n        { \"speaker\": \"host\", \"line\": \"这个"仪表盘"上都看哪些指标？仅仅是 P99 延迟吗？\" },\n        { \"speaker\": \"guest\", \"line\": \"延迟只是运维指标。我们更关心的是**业务指标**。比如，如果这是一个新闻推荐模型，我们会看 V2 组的"**文章点击率(CTR)**"和"**用户在页面停留时长**"，是否相比 V1 组(那 95% 的用户)有显著下降？\" },\n        { \"speaker\": \"guest\", \"line\": \"同时，我们会监控"**系统错误率(Error Rate)**"和"**模型输出格式错误率**"。如果 V2 模型的错误率从 0.1% 飙升到 0.5%，即使业务指标没掉，我们也会立刻暂停，这说明模型稳定性有问题。\" },\n        { \"speaker\": \"host\", \"line\": \"这听起来很像一个复杂的 A/B 测试。那它和传统的 A/B 测试有什么区别？\" },\n        { \"speaker\": \"guest\", \"line\": \"Canary 更侧重于"安全发布"，验证系统的稳定性；而 **A/B 测试** 更侧重于"业务决策"。比如，我们同时上线 V2(高准确率、高成本)和 V3(中准确率、低成本)两个模型，各给 10% 的流量，跑上两周。\"},\n        { \"speaker\": \"guest\", \"line\": \"两周后，我们来看数据：V2 带来的"**用户转化率**"提升了 2%，但 V3 带来的"**广告收入**"提升了 1%(因为它加载更快)。这时，产品经理和工程师就要坐在一起，基于这些**有依据的见地**，来权衡到底哪个模型对业务的长期价值更大。是多花成本要那 2% 的转化，还是接受 1% 的提升但省下大量成本？这就是科学决策。\" }\n      ]\n    },\n    {\n      \"segmentIndex\": 3,\n      \"segmentTitle\": \"第三幕：上线后的"长尾战争"：监控、回滚与合规\",\n      \"summary\": \"讨论了模型上线后的持续运维工作。嘉宾强调了"模型漂移"的风险，并介绍了基于SLA的自动回滚策略。最后，重点阐述了"模型卡"在AI治理和合规中的重要性。\",\n      \"transcript\": [\n        { \"speaker\": \"host\", \"line\": \"原来上线一个模型有这么多门道。那是不是上线成功、流量全切过去之后，我们就可以高枕无忧了？\" },\n        { \"speaker\": \"guest\", \"line\": \"恰恰相反，这只是"长尾战争"的开始。我们要面临一个持续的敌人，叫做"**模型漂移(Model Drift)**"。\" },\n        { \"speaker\": \"host\", \"line\": \""模型漂移"？是指模型自己变了吗？\" },\n        { \"speaker\": \"guest\", \"line\": \"不是模型变了，是世界变了。**举个行业样例**：一个用于检测金融欺诈的 AI 模型，它在 6 个月前训练时，学会了当时的欺诈模式。但现在的骗子发明了新花样，用户的行为模式也变了。如果模型不更新，它对新模式的"**漏报率(False Negative Rate)**"就会急剧上升，导致业务损失。\" },\n        { \"speaker\": \"guest\", \"line\": \"所以我们必须持续监控模型的预测分布和业务指标。一旦发现关键指标(比如漏报率)跌破了我们设定的**服务等级协议(SLA)**，比如连续 10 分钟漏报率高于 5%，就必须触发警报。\" },\n        { \"speaker\": \"host\", \"line\": \"触发警报后怎么办？人工介入吗？\" },\n        { \"speaker\": \"guest\", \"line\": \"理想状态下是**自动回滚策略(Automatic Rollback)**。如果监控到新模型 V2 的P99延迟突然飙升到 2 秒以上，或者**格式错误率超过 1%**，自动化运维系统会立刻执行回滚，在 60 秒内将流量切回 V1，同时向工程师报警。这保证了服务的连续性。\" },\n        { \"speaker\": \"host\", \"line\": \"最后，我们聊一个越来越重要的话题：合规。AIGC 的内容风险很高，我们如何管理？\" },\n        { \"speaker\": \"guest\", \"line\": \"这就是 **合规模型卡(Compliance Model Card)** 发挥作用的地方。它就像是 AI 模型的"出厂说明书"和"营养成分表"。\" },\n        { \"speaker\": \"guest\", \"line\": \"这份文档必须清晰地记录：这个模型是用什么数据训练的？(是否包含受版权保护的数据？)；它在**公平性基准测试(如 BOLD 或 BBQ)**上的表现如何？(是否存在对特定人群的偏见？)；它的预期用途是什么？以及，**严禁用于哪些领域**？(比如不能用于临床诊断)。\" },\n        { \"speaker\": \"host\", \"line\": \"所以，模型卡是 AI 治理和透明度的基石，也是对用户和监管的承诺。\" },\n        { \"speaker\": \"guest\", \"line\": \"完全正确。一个没有模型卡的 AIGC 服务，在未来的监管环境下是寸步难行的。它强制团队在开发阶段就思考伦理和风险，而不是事后补救。\" },\n        { \"speaker\": \"host\", \"line\": \"非常感谢李老师今天带来的硬核分享。从 P99 延迟到模型卡，我们深刻理解了 AI 落地背后复杂的工程、商业和伦理考量。感谢您的收听，我们下期再见！\" }\n      ]\n    }\n  ]\n}",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"当前主题：{topic}\n\n请生成符合要求的播客对话JSON。"
                    }
                ]
            }
        ],
        thinking={
            "type": "enabled",
            "budget_tokens": 17067
        }
    )

    # 提取JSON
    json_data = None
    for block in message.content:
        if hasattr(block, 'text'):
            try:
                json_data = json.loads(block.text)
                break
            except:
                pass

    if json_data:
        filename = f"claude_{i:03d}_{topic[:30].replace('/', '_')}.json"
        with open(f"data/claude_generated/{filename}", 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"  ✓ 已保存: {filename}")
    else:
        print(f"  ✗ 生成失败")

print(f"\n完成！共处理 {limit} 个主题")
