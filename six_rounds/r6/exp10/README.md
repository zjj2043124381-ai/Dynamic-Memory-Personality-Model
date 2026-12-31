# Round 6 exp10

最终多智能体共同错误、撤回并发和最差代理压力测试。固定六代理提示模板、版本、30个来源、五级相关错误 rho 与五种调度交错，使用稳定 SHA-256 派生随机种子并保存 90,000 条完整 judge transcript。撤回协议覆盖 append-only、versioned provenance 和 cascade retraction。

运行 `python run_exp10.py`，测试使用 `python -m unittest -v test_exp10.py`。本包是合成协议夹具，状态为 `PARTIAL`，真实模型回执、真实并发存储、API计费、真人留出和人格因果证据继续为 `BLOCKED`。

