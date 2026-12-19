# Dynamic-Memory-Personality-Model
Research on dynamic memory weighting and personality simulation.
# Dynamic Memory Personality Model (DMPM)

动态记忆权重与人格模拟研究

## Introduction

An open-source research project exploring the relationship
between dynamic memory weighting, cognitive architecture,
and personality formation in artificial intelligence.

## 研究背景

本项目提出一个待验证的假设：

人格可能是记忆、经历、情绪和认知结构在动态权重
作用下形成的相对稳定的行为模式。

通过模拟记忆的形成、强化、衰减与重构，
探索人工智能能否表现出具有连续性和适应性的人格。

## 核心研究方向

- 动态记忆权重机制
- 长期记忆与短期记忆
- 人格形成与演化
- 情绪对记忆权重的影响
- 自我认知与认知结构
- 类人智能架构

## 数学模型

初始记忆衰减模型：

W(t) = W₀ × 2^(-t/H)

其中：

- W(t) 表示当前记忆权重
- W₀ 表示初始记忆权重
- t 表示经过的时间
- H 表示记忆半衰期

## 运行首版实验

需要 Python 3.10 或更高版本，仅用标准库。进入仓库根目录运行以下命令。全流程离线，使用虚构数据，无需账号、密钥或 GPU。

```sh
python -B -m dmpm
python -B -m unittest discover -s tests -v
python -B -m dmpm --seed 20261219 --runs 100 --json
```

第一条命令会给出两组演示值和四种模拟条件下的留出损失。第二条运行测试。第三条对 100 个连续整数种子分别拟合，输出 JSON 到标准输出。也可直接用浏览器打开 [index.html](index.html) 拖动时间与半衰期。

### 快慢记忆与提醒

网页原例中，第 7 天旧习惯的权重约为 0.510，新表态约为 0.088。下面的例子改用三次经历，比较同一天先看提示的两个预测。每次读出都从相同、冻结的历史开始。

```python
from dmpm.memory import Memory, predict

history = [
    Memory("old", day=-18, value=-1, slow_share=0.95, confidence=0.95),
    Memory("middle", day=-8, value=-1, slow_share=0.80, confidence=0.85),
    Memory("recent", day=0, value=1, slow_share=0.10),
]
neutral = predict(history, day=3)
cued = predict(history, day=3, cue="recent", multiplier=2.5)
print(neutral.probability, cued.probability)
print(dict(cued.weights))
```

`value` 在 −1 到 1 之间，正值支持先看提示，负值支持先自己做。设经过天数为 Δ，慢成分占比为 d，可信度为 q，情境匹配度为 k，提醒倍数为 r。快慢半衰期默认是 2 天和 45 天。

```text
w = q k r [(1 − d) 2^(−Δ/H_fast) + d 2^(−Δ/H_slow)]
m = Σ(w × value) / (1 + Σw)
P(先用提示) = sigmoid(baseline + gain × m)
```

`matches` 可按记忆编号传入匹配度。未指定时 k 为 1。只有命中提醒的事件改变 r，其余取 1。分母中的 1 让证据衰减后预测回到基线。重复编号、未来事件和未知提醒会报错。上例的两项预测约为 24.74% 和 44.60%。提醒倍数是手动设定的假设值，差值没有真人因果解释。

### 拟合个人半衰期值得吗

[独立的参数恢复实验](dmpm/simulation.py) 只模拟单事件对选择的作用，考察有限历史下能否区分个人差异。它不拟合上面多事件公式的全部参数。

1. 每次模拟生成 64 个开发对象，每人 24 条记录，合并选择共享半衰期。另生成 128 个测试对象，各用 24 条历史选个人半衰期。候选依次为无记忆、1.5、3、6、12 天。按平均自然对数损失选最小值，同分取排在前面的候选。
2. 方向 s 等概率取 ±1，间隔 t 均匀取 1、2、4、8、16 天。指数候选给出 `sigmoid(3s × 2^(−t/h))`，无记忆时恒取 0.5。
3. 参数锁定后，每个测试对象另用 48 条记录计分。先对每人取平均，再对人等权。错配对照只将个人参数循环移动一位，保持每个人的测试记录不变。个人增益等于共享损失减个人损失，正值表示个人预测更好。

以下是种子 20261219 至 20261318 的均值，损失越小越好。同一轮的各条件共用随机数序列。

| 条件 | 生成设定 | 共享损失 | 个人损失 | 错配损失 | 个人增益 | 增益为正 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| null | 无记忆 | 0.6931 | 0.7126 | 0.7127 | −0.0195 | 0/100 |
| shared | 所有人 3 天 | 0.5150 | 0.5379 | 0.5385 | −0.0229 | 0/100 |
| individual | 1.5 或 12 天，各半概率 | 0.5205 | 0.4853 | 0.5579 | +0.0352 | 100/100 |
| mismatch | 连续尺度、双曲衰减与回答噪声 | 0.5772 | 0.5980 | 0.6083 | −0.0208 | 0/100 |

最后一行仍用相同的指数候选拟合。生成时 h 在 1.5 至 12 天之间按对数均匀分布，概率为 `0.1 + 0.8 × sigmoid(3s / (1 + t/h))`。在这组设定里，存在个体差异也可能不值得单独拟合。三处变化同时发生，无法由这一行确定各因素的单独影响。模拟不含真人对话或商业模型调用，结果不能用来确认人格或意识机制。

### 协作与复核

建议从相同的基线提交建立各自的工作分支。每个 PR 写明基线、改动范围、复算命令、结果和限制。先针对本轮集成分支检查合并结果，再由维护者决定是否更新主分支。只提交可公开的代码和虚构样例。

[可选的本地 Codex 配置示例](examples/dmpm.config.toml) 不参与 Python 运行。若客户端支持，可核对后另存为个人 Codex 配置目录下的独立 `dmpm.config.toml`，通过 `codex --profile dmpm` 选择。不要覆盖已有配置。它只提供默认模型、推理档和并发上限，实际权限和调度以各账号为准。

## Development Roadmap

- [x] Phase 1 - 动态记忆权重计算
- [ ] Phase 2 - 多层记忆系统
- [ ] Phase 3 - 人格状态模拟
- [ ] Phase 4 - GPT 外部记忆系统
- [ ] Phase 5 - 人类行为对照实验
- [ ] Phase 6 - 探索新的认知架构

## Research Status

本项目处于早期探索阶段。

当前数学模型属于研究假设，
尚未证明意识的形成机制。

## Contributing

欢迎研究者、开发者和感兴趣的朋友
通过 Issues 和 Pull Requests 参与讨论与开发。

## License

MIT License
