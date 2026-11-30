# Lab 3 LLM 风格微调

## 模型和训练

- 基座采用 LFM2-1.2B。问题套入单轮 ChatML 模板，推理从 assistant 前缀之后生成；训练拼接风格化答案和回合结束标记。模板已经包含特殊标记，分词时使用 `add_special_tokens=False`。见 [notebook 的模板和生成代码](../lab3/LLM_Finetuning.ipynb) 与 [Transformers 聊天模板文档](https://huggingface.co/docs/transformers/en/chat_templating)。
- 沿用作业的顺序，先在 leprechaun 数据上微调，再用 Yoda 数据继续更新同一份 rank-8 LoRA 权重。两阶段各重新创建 Lion 优化器，学习率默认 `1e-4`，各上限 200 次参数更新。基座参数冻结，优化器只接收可训练参数。LoRA 目标层为 attention 的 Q、K、V、O 投影和 MLP 的 gate、up、down 投影。
- 课程数据加载器按顺序把风格化答案与 Dolly 指令配对，使用不同的样本区间构建训练和测试加载器，批大小为 1。见 [create_dataloader](../mitdeeplearning/lab3.py)。
- 对 token 序列做一位偏移，计算下一 token 的交叉熵。助手回复边界取已格式化问题的字符长度，用 tokenizer 的字符偏移选中答案及其后的回合结尾。这样即使答案字面也出现在问题中，问题位置仍不会计入损失。训练最多使用前 512 个 token，截断后无有效监督目标的样本会跳过。

## 评估

- 用相同的三条探针比较原始评审提示词和新增的具体评分标准。后者关注倒装、措辞和文体一致性。OpenRouter 返回的 JSON 分数由 0–10 映射到 0–1。完整评估使用新增评分标准，比较测试问题生成的回答，以及从训练集中按问题配对抽样的原始和 Yoda 风格回答。
- 评估结果包括两种评审提示词的探针分数、三组风格分数的均值与标准差、分布图，以及最后一格打印的固定 Yoda 文本的下一 token 平均交叉熵。Opik 部分记录示例推理及其风格分。评审标准的实际效果需通过运行探针确认。

## 运行和复查

在项目根目录，用具有 PyTorch 和 GPU 支持的 Jupyter 环境运行。LFM2 官方示例要求 Transformers 4.55 或更高版本。见 [LFM2-1.2B 模型卡](https://huggingface.co/LiquidAI/LFM2-1.2B)。

```bash
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY && export OPENROUTER_API_KEY
printf '\n'
read -rsp 'Opik API key: ' OPIK_API_KEY && export OPIK_API_KEY
printf '\n'
read -rp 'Opik workspace: ' OPIK_WORKSPACE && export OPIK_WORKSPACE
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output-dir lab3 --output LLM_Finetuning.executed.ipynb lab3/LLM_Finetuning.ipynb
```

完整结果写入 `lab3/LLM_Finetuning.executed.ipynb`，评分、图表和最终交叉熵显示在对应单元格的输出中。也可用 `jupyter lab lab3/LLM_Finetuning.ipynb` 逐格运行，第 1 部分可单独训练。第 2 部分的在线评审读取 `OPENROUTER_API_KEY`，Opik 追踪读取 `OPIK_API_KEY` 或 `COMET_API_KEY`，默认项目为 `6S191_Lab3`。见 [Opik SDK 环境变量配置](https://www.comet.com/docs/opik/integrations/python-sdk)。

无需加载模型即可检查 notebook 结构和代码语法。命令需在含 `nbformat` 和 `IPython` 的环境中运行。

```bash
python - <<'PY'
import nbformat
from IPython.core.inputtransformer2 import TransformerManager

notebook = nbformat.read("lab3/LLM_Finetuning.ipynb", as_version=4)
nbformat.validate(notebook)
transformer = TransformerManager()
for index, cell in enumerate(notebook.cells, 1):
    assert "TODO" not in cell.source, index
    if cell.cell_type == "code":
        compile(transformer.transform_cell(cell.source), f"cell-{index}", "exec")
print("Lab 3 notebook validated.")
PY
```
