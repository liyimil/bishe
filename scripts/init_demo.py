"""First-run offline demo. Never replace an existing corpus or store."""
from scripts.kb_manager import KBManager, RAW, STORE, CORPUS
from scripts.rag_pipeline import RAGPipeline

def main():
    if any(RAW.glob("*/*.txt")) or any(STORE.glob("*")) or (CORPUS / "chunks.jsonl").exists():
        raise SystemExit("已有知识库，跳过演示初始化。请从管理界面维护文档。")
    texts = {
        "tushuguan": ("演示图书借阅规则", "本规则仅供软件演示，不代表学校政策。学生凭校园卡可借阅五本书，借期为二十天，未到期可续借一次。"),
        "jiaowu": ("演示选课说明", "本说明仅供软件演示。选课期间可以在演示教务平台查看课程容量，退课后空余名额将在当日晚上八点更新。"),
        "jiangxuejin": ("演示奖学金申请办法", "本办法仅供软件演示。学生申请演示奖学金须向所在学院提交申请表及个人学习总结，由学院统一审核。"),
    }
    kb = KBManager()
    for domain, (title, body) in texts.items():
        folder = RAW / domain
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (title+".txt")).write_text(
            f"【标题】{title}\n【来源】虚构演示资料\n【域】{domain}\n\n{body}", "utf8")
    print(kb.rebuild_index())
    hit = RAGPipeline().retrieve("借书可以续借几次？", 1)[0]
    print(hit.doc, hit.text)

if __name__ == "__main__":
    main()
