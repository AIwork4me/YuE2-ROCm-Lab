# Contributing　贡献指南

感谢你愿意改进 YuE2-ROCm-Lab。这个项目的价值在于“每一级都能被证明”，所以贡献的第一原则是：**不要让任何数字失去来源**。

## 开发环境

```bash
# 分析层（账本、矩阵、计划、表格）只依赖标准库，任何机器都能跑
python -m pytest -q

# 生成层（真实 GPU）在已验证的 ROCm 环境里运行；lab 不向该环境安装任何包
cp lab.example.toml lab.toml            # 填本机路径；lab.toml 已被 .gitignore 排除
python -m yue2_lab doctor
```

## 改动规则

1. **一次只改一个主题。** 新增或移动开关必须同步更新 `stages.STAGE_ENV` 与 `EXPECTED_ADJACENT_DIFF`；`check_ladder` 会在任何多余或缺失的差异上中止。
2. **验证器先于结论。** 新版本的“生效证据”要同时出现在三处：服务器身份（开关与权重）、响应（dispatch / 回放计数）、日志（遥测到达末尾）。只改配置名不改证据的改动不会被接受。
3. **保留失败。** OOM、截断、`unverified`、回退都写入 `attempts.jsonl`；不要删除失败回执来“清理”账本。
4. **账本契约不变。** `results.jsonl` 的字段、`source="live"`、provenance 常量以及配对规则与配套 `YuE2_Stage_Comparison.ipynb` 一致；U、预热、探针、消融永不混入。
5. **公开包零私有内容。** 代码与文档里不出现本机绝对路径、歌词行、token 序列、音频或密钥；`python -m yue2_lab export` 会在打包前扫描。Notebook 提交版清空输出。
6. **测试覆盖新增行为。** 至少覆盖：隐式开图、无实际融合、图回放旧输入、VAE 身份不一致、不同运行时混用、显存工具混用、重复键、零歌长、截断、部分配对、评分缺失、恢复与公开包扫描。

## Notebook

12 本 notebook 由 `src/yue2_lab/make_notebooks.py` 生成；改内容请改生成器，然后：

```bash
python -c "from yue2_lab import make_notebooks as m; m.build_all()"
python -m yue2_lab test-notebooks --suite <suite> --reuse     # 干净内核逐本执行；执行副本留在私有目录
```

## 提交

- 提交信息说明“改了哪个主题、证据是什么”。
- 不要提交 `lab.toml`、`runs/`、音频、权重或任何私有回执。
- 本项目当前仅在本机交付；未经维护者明确授权，不推送、不改写历史、不代发 PR。
