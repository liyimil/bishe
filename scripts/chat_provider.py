"""按生成模型选择服务商，避免把密钥发送到其他服务。"""
import os
from openai import OpenAI


def chat_client(model: str):
    if model.startswith("deepseek-"):
        name, url = "DEEPSEEK_API_KEY", "https://api.deepseek.com"
    elif model.startswith("qwen"):
        name, url = "DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    else:
        raise ValueError(f"未配置生成模型 {model} 的服务商")
    key = os.getenv(name)
    if not key:
        raise RuntimeError(f"缺少 {name}，请检查 .env")
    return OpenAI(api_key=key, base_url=url)


def complete(client, **kwargs):
    if kwargs["model"].startswith("deepseek-"):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    return client.chat.completions.create(**kwargs)
