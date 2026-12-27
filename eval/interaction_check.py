from eval.upgrade_smoke import fake,TestClient,create_app,QALogger,patch,TemporaryDirectory,Path,json
from playwright.sync_api import sync_playwright
from threading import Thread
import uvicorn,time,socket
def run():
    with TemporaryDirectory() as tmp,patch('scripts.rag_pipeline.chat_client',return_value=object()),patch('scripts.rag_pipeline.complete',side_effect=fake) as llm:
        app=create_app(True,QALogger(Path(tmp)/'qa',Path(tmp)/'op'))
        with TestClient(app) as c:
            def ask(q,h=[]):
                return json.loads(c.post('/api/ask',headers={'X-NUAA':'web'},json={'question':q,'history':h}).text.splitlines()[-1])
            q='课程学习和考核得按啥要求来？'
            a=ask(q)['answer']
            assert '请补充' in a and not llm.called
            assert ask('硕士生',[dict(role='user',content=q),dict(role='assistant',content=a)])['cited']
            assert q in llm.call_args.kwargs['messages'][-1]['content']
        sock=socket.socket()
        sock.bind(('127.0.0.1',0))
        srv=uvicorn.Server(uvicorn.Config(app,log_level='error'))
        thread=Thread(target=srv.run,kwargs={'sockets':[sock]},daemon=True);thread.start()
        with sync_playwright() as pw:
            b=pw.chromium.launch(channel='msedge')
            for width in (1280,390):
                page=b.new_page(viewport=dict(width=width,height=810))
                page.set_default_timeout(5000)
                page.goto('http://127.0.0.1:'+str(sock.getsockname()[1]))
                page.fill('#question','怎么借书');page.click('#send');page.click('.cite')
                assert page.locator('details[open]').count()==1
                page.fill('#question','怎么续借');page.evaluate("() => {window.fetch=(url,opts)=>new Promise((resolve,reject)=>opts.signal.addEventListener('abort',()=>reject(new DOMException('Aborted','AbortError'))));}")
                page.click('#send');page.click('#send');page.click('.retry')
                assert page.input_value('#question')=='怎么续借'
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                page.close()
            b.close()
        srv.should_exit=True;thread.join(3)
        print('PASS clarification, context, citation, stop and retry, desktop/mobile')
if __name__=='__main__':run()


