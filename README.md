# 基于检索增强生成的校园智能问答系统

学生可用自然语言查询校园事务，在回答中点开引用，核对对应的文档和条款。管理端支持文档上传、更新、删除、重建索引和问答追踪。

![系统架构](docs/figures/architecture.svg)

## 快速启动

建议使用 Python 3.11。在 Windows PowerShell 中进入项目根目录，按顺序执行以下命令。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_bge.py
.\.venv\Scripts\python.exe -X utf8 -m scripts.init_demo
Copy-Item .env.example .env
~~~

演示初始化使用三条虚构资料，自动构建索引并执行一次本地检索。已有知识库时会跳过初始化。首次下载模型需能访问 Hugging Face。要启用本地重排，另运行以下命令。

~~~powershell
.\.venv\Scripts\python.exe scripts/download_reranker.py
~~~

在本机 .env 文件内填写 DEEPSEEK_API_KEY，然后运行以下命令。

~~~powershell
.\start-campus.ps1
~~~

浏览器打开 http://127.0.0.1:7860 。可以试问“借书可以续借几次？”，点击数字引用查看证据。仅提供学生界面时使用 .\start-campus.ps1 --student。其他平台可用虚拟环境中的 python -X utf8 app/app.py 启动。

## 主要功能

- 解析 PDF、Word、Excel、Markdown 和 TXT，支持扫描页 OCR、表头还原、规则脱敏及父子分块。
- FastAPI 提供服务，LangChain 编排问答流程。本地 BGE 向量检索结合 TF-IDF、意图路由和追问改写，支持可选的 BGE 重排。
- 生成阶段使用 DeepSeek，支持流式输出、证据引用、澄清与拒答。可在问答设置中修改检索数量和重排选项。

[问答流程图](docs/figures/rag.svg) · [实验设计图](docs/figures/evaluation.svg) · [正式实验汇总](docs/experiments.md)

## 数据与评测

公开版包含应用代码、评测脚本、演示初始化和汇总结果。正式实验基于本地冻结的 52 篇文档和 61 道测试题，采用模型自动评分。原始校园材料、题库、逐题问答、学籍信息、模型权重和密钥均不随代码发布。演示语料不能复现报告中的数值。

本地安装向量模型后可运行 python -X utf8 -m eval.structured_web_check，在隔离目录测试 Excel 入库和四种分块模式。其它实验脚本可能依赖原始题库、冻结索引或历史输出。运行涉及生成的脚本前请核对调用范围和费用。

## 使用边界

服务默认只监听本机。管理模式供本地使用，请勿直接暴露到公网。生成请求会向模型服务发送问题、对话上下文和检索到的片段，可能产生费用。请使用获准共享的非敏感资料，规则脱敏无法覆盖所有情况。浏览器会保存近期会话，服务器会记录问答日志。
