"""LangChain 编排入口。请求状态按调用隔离，网页与评测共用检索和提示模板。"""
import time
from scripts.structure import mask
from langchain_core.runnables import RunnableLambda, RunnableBranch
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def recall(x):
    hits = x["rag"]._rank(x["question"], x["top_k"], history=x["history"],
                          trace=x["trace"], mode=x["mode"], strict=x["strict"])
    x["trace"]["engine"] = "LangChain"
    return {**x, "hits":hits}


retrieval = RunnableLambda(recall, name="校园检索")


def build_answer(rag, complete, system_prompt, state, streaming, max_tokens):
    """每次请求捕获自己的索引快照和计时，避免跨会话污染。"""
    def capture(x):
        state.update(hits=x["hits"], retrieved=time.perf_counter())
        return x

    def context(x):
        parts = []
        for h in x["hits"]:
            tag = h.doc + (f"（{h.doc_no}）" if h.doc_no else "")
            if h.status == "失效":
                tag += "【已失效/被新版替代，仅供参考】"
            parts.append(f"【资料{h.index}】(来源: {tag})\n{h.text}")
        return dict(question=x["question"], history=(x.get("history") or [])[-6:],
                    evidence="\n\n".join(parts))

    prompt = ChatPromptTemplate.from_messages([
        ("system",system_prompt), MessagesPlaceholder("history"),
        ("human","【参考资料】\n{evidence}\n\n【学生问题】\n{question}")])

    def generate(value):
        roles = {"human":"user","ai":"assistant","system":"system"}
        messages = [dict(role=roles[m.type],content=mask(m.content)) for m in value.to_messages()]
        kwargs = dict(model=rag.chat_model, messages=messages, temperature=0.1,
                      max_tokens=max_tokens or rag.max_tokens)
        if streaming:
            stream = complete(rag.client,stream=True,**kwargs)
            for item in stream:
                if item.choices and item.choices[0].delta.content:
                    yield item.choices[0].delta.content
        else:
            yield complete(rag.client,**kwargs).choices[0].message.content.strip()

    branch = RunnableBranch(
        (lambda x: bool(x["trace"].get("direct")), lambda x: x["trace"]["direct"]),
        RunnableLambda(context) | prompt | RunnableLambda(generate))
    return retrieval | RunnableLambda(capture) | branch
