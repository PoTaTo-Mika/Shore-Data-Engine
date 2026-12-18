"""蜻蜓FM免费专辑爬虫（默认大规模扫荡）。

默认: 遍历多个分类的所有页 -> 逐个专辑 -> 下载全部免费节目，付费专辑自动跳过，已下载的文件跳过。
用法:
  python free_crawler.py --out /data/zry/hachimi/Chinese/qtfm          # 全量扫荡
  python free_crawler.py --pages 2 --limit 10 --max-albums 5           # 小规模试跑
  python free_crawler.py --channels 259433 284770 --limit 20           # 只爬指定专辑
"""
import argparse, hashlib, hmac, logging, os, re, time
from concurrent.futures import ThreadPoolExecutor
import requests

SECRET = "7l8CZ)SgZgM_bkrw"
# 播客 脱口秀 文化 历史 财经 科技 情感 生活 教育 娱乐
CATEGORIES = [3873, 3251, 3613, 531, 533, 535, 529, 3670, 537, 547]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./data/qtfm")
ap.add_argument("--pages", type=int, default=0, help="每个分类翻页数(每页12个专辑)，0=翻到没有为止")
ap.add_argument("--limit", type=int, default=0, help="每个专辑下载的集数，0=全部")
ap.add_argument("--workers", type=int, default=48)
ap.add_argument("--channels", type=int, nargs="*", help="只爬这些专辑ID，跳过分类扫描")
ap.add_argument("--max-albums", type=int, default=0, help="0=不限")
ap.add_argument("--categories", type=int, nargs="*", default=CATEGORIES)
args = ap.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
S = requests.Session()


def get(url, **kw):
    for i in range(3):
        try:
            r = S.get(url, timeout=20, **kw)
            r.raise_for_status()
            return r
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def discover():
    ids = {}
    for c in args.categories:
        p = 0
        while not args.pages or p < args.pages:
            p += 1
            r = get(f"https://i.qtfm.cn/capi/neo-channel-filter?category={c}&attrs=0&curpage={p}")
            chs = r.json().get("data", {}).get("channels", []) if r else []
            if not chs:
                break
            for ch in chs:
                ids.setdefault(ch["id"], ch["title"])
            time.sleep(0.3)
        logging.info("分类 %s 累计专辑 %d", c, len(ids))
    return ids


def safe(s):
    return re.sub(r"\s+", " ", re.sub(r'[\\/*?:"<>|]', "_", s)).strip()[:80]


def crawl_album(item):
    aid, _ = item
    r = get(f"https://i.qtfm.cn/capi/v3/channel/{aid}")
    if not r:
        return 0
    info = r.json().get("data", {})
    # 付费专辑跳过
    if info.get("purchase", {}).get("item_type", 0) != 0 or info.get("sale_props"):
        logging.info("跳过付费专辑 %s", info.get("title"))
        return 0
    title = safe(info.get("title", str(aid))) or str(aid)
    folder = os.path.join(args.out, f"{title}_{aid}")
    progs, page = [], 1
    while True:
        r = get(f"https://i.qtfm.cn/capi/channel/{aid}/programs/{info['v']}?curpage={page}&pagesize=100&order=asc")
        cur = r.json()["data"]["programs"] if r else []
        progs += cur
        if len(cur) < 100 or (args.limit and len(progs) >= args.limit):
            break
        page += 1
    if args.limit:
        progs = progs[: args.limit]
    os.makedirs(folder, exist_ok=True)
    n = 0
    for pg in progs:
        path = os.path.join(folder, f"{safe(pg['title'])}_{pg['id']}.m4a")
        if os.path.exists(path):
            n += 1
            continue
        pq = f"/audiostream/redirect/{aid}/{pg['id']}?access_token=&device_id=MOBILESITE&qingting_id={int(time.time()*1000)}"
        sign = hmac.new(SECRET.encode(), pq.encode(), hashlib.md5).hexdigest()
        try:
            rd = S.get(f"https://audio.qtfm.cn{pq}&sign={sign}", allow_redirects=False, timeout=20)
            if rd.status_code != 302:
                continue
            with S.get(rd.headers["Location"], stream=True, timeout=60) as a:
                a.raise_for_status()
                with open(path + ".part", "wb") as f:
                    for ch in a.iter_content(8192):
                        f.write(ch)
            os.rename(path + ".part", path)
            n += 1
        except Exception as e:
            logging.warning("失败 %s: %s", pg["title"], e)
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
        time.sleep(0.5)
    logging.info("[%s] %s: %d/%d", aid, title, n, len(progs))
    return n


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    albums = [(c, "") for c in args.channels] if args.channels else list(discover().items())
    if args.max_albums:
        albums = albums[: args.max_albums]
    logging.info("共 %d 个专辑", len(albums))
    with ThreadPoolExecutor(args.workers) as ex:
        total = sum(ex.map(crawl_album, albums))
    logging.info("完成，共 %d 个音频", total)
