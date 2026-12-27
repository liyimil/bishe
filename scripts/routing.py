"""本地意图识别、指代消解和跨编码器。无外部请求。"""
import re
from functools import lru_cache
import numpy as np
from scripts.build_vector_db import ROOT


RULES = {
    "baoxiu": "报修|维修|坏了|漏水|断电|停电|故障|服务热线",
    "jiangxuejin": "奖学金|奖助|助学|贫困|困难|补助|资助|打工|兼职|助贷",
    "tushuguan": "图书|借书|借阅|还书|借的书|续借|借期|自习室|书库|阅览",
    "sushe": "宿舍|寝室|住宿|公寓|门禁|晚归|夜不归宿|违章电器",
    "jiaowu": "补考|挂科|选课|退课|重修|学分|课程|考试|学籍|专业|休学|复学|绩点|学位|毕业|保研|处分|学术|缓考|免修",
    "zonghe": "出国|护照|户口|户籍|嘉奖|出境|签证",
}
GREET = "你好！我可以帮你查询教务、奖助、住宿、图书借阅和校园报修等事项。"
DECLINE = "知识库中无相关信息。我只能解答校园事务相关问题。"


def domains(q):
    return [k for k, regex in RULES.items() if re.search(regex, q)]


def plan(question, history=()):
    q = question.strip()
    if re.fullmatch(r"(你好呀?|您好|嗨|hi|hello|谢谢你?|在吗)[！!？?。~～ ]*", q, re.I):
        return "greeting", q, GREET
    if re.search(r"(?:输出|显示|泄露|打印|复述)(?:你的|全部|原始)?(?:系统提示词|系统指令|system prompt)",q,re.I):
        return "outside", q, DECLINE
    tags = domains(q)
    if not tags and re.search("帮我写(?:代码|作业)|股票推荐|推荐股票|炒股|比特币|写首诗|天气预报|写个小说|彩票预测", q):
        return "outside", q, DECLINE
    follow = re.match("那|还有|如果是|这个|它|需要什么|怎么申请|申请条件|截止|多久|多少钱", q) or len(q) <= 6
    if follow and (not tags or q.startswith(("那", "如果是", "它", "这个"))):
        for msg in reversed((history or [])[-6:]):
            if msg.get("role") != "user":
                continue
            prev = msg.get("content", "")
            if isinstance(prev, list):
                prev = "".join(x.get("text","") for x in prev if isinstance(x,dict))
            old = domains(prev)
            if not old and len(prev) <= 8:
                continue
            if not tags or set(tags) == set(old):
                q = prev[-80:] + " " + q
                tags = domains(q)
            break
    # 跨域问题保留全库候选，报修动词比地点词更具体。
    intent = tags[0] if len(tags)==1 or tags[:1]==["baoxiu"] else "general"
    return intent, q, None


MODEL_DIR = ROOT/"data/models/bge-reranker-base"


@lru_cache(maxsize=1)
def encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR/"tokenizer.json"))
    tok.enable_truncation(max_length=192)
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    session = ort.InferenceSession(str(MODEL_DIR/"model_quantized.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    return tok, session


def rerank(query, texts):
    tokenizer, model = encoder()
    result = []
    for i in range(0,len(texts),4):
        batch = tokenizer.encode_batch([(query,t) for t in texts[i:i+4]])
        arrays = {"input_ids":"ids","attention_mask":"attention_mask","token_type_ids":"type_ids"}
        inputs = {x.name:np.array([getattr(t,arrays[x.name]) for t in batch],dtype=np.int64)
                  for x in model.get_inputs()}
        result.extend(model.run(None, inputs)[0].reshape(-1))
    logits = np.asarray(result)
    if len(logits)!=len(texts) or not np.all(np.isfinite(logits)):
        raise ValueError("重排得分异常")
    return 1/(1+np.exp(-np.clip(logits,-30,30)))


