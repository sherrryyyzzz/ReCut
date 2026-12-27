from configs.local import ROOT,PORT
import logging
from logging.handlers import RotatingFileHandler
import sys
import threading
import urllib.request
import webbrowser

url=f"http://127.0.0.1:{PORT}/"
def active():
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+"api/projects",timeout=.7) as res:
            return res.status==200 and res.read(1)==b"["
    except Exception:return False

def launch():
    import time
    for _ in range(100):
        if active():
            webbrowser.open(url)
            return
        time.sleep(.2)

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,handlers=[RotatingFileHandler(
        ROOT/"logs"/"recut.log",maxBytes=1_000_000,backupCount=2,encoding="utf-8")])
    if active():
        if "--no-browser" not in sys.argv:webbrowser.open(url)
        sys.exit(0)
    import uvicorn
    print("ReCut   "+url+"    Ctrl+C to stop",flush=True)
    if "--no-browser" not in sys.argv:threading.Thread(target=launch,daemon=True).start()
    uvicorn.run("backend.app:app",host="127.0.0.1",port=PORT,access_log=False,log_level="warning")
