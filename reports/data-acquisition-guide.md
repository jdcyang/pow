# 金融与优化数据获取实战手册（零基础可上手，2026-12-25 实测）

目标读者：没有任何数据接口使用经验。每条渠道给出：是否免费、需要什么凭证、
最小可运行代码（Python 直接复制执行）、速率限制与坑、数据质量注意事项。

## 0 准备

```bash
pip install requests pandas numpy
```

## 1 tushare 兼容代理（jiaoch.top）——美股日线首选【推荐】

**为什么首选**：美股 30+ 年日线、单次调用可拉全段、当前无频次问题、
覆盖 sina 缺失的 2005–2007 段。

```python
import requests, json, re

TOKEN = re.search(r"token=([0-9a-f]+)", open("/home/yang/potf/MCP.txt").read()).group(1)

def us_daily(ts_code, start, end, fields="trade_date,close,pre_close"):
    r = requests.post("https://jiaoch.top/", json={
        "api_name": "us_daily", "token": TOKEN,
        "params": {"ts_code": ts_code, "start_date": start, "end_date": end},
        "fields": fields}, timeout=120)
    d = r.json()
    assert d["code"] == 0, d.get("msg")
    return d["data"]["items"]   # 新→旧排序: [(date, close, pre_close), ...]

# 示例：拉 AAPL 1989–2017 全段（约 7300 行，单次调用）
rows = us_daily("AAPL", "19890101", "20171231")
print(len(rows), rows[-1], rows[0])
```

- **凭证**：`~/potf/MCP.txt`（代理 token，tushare 协议）。
- **注意**：价格为**不复权名义价**——拆股日有整数倍跳空，必须自行做
  拆股修正（见 §7）。`pre_close` 只是上一日名义收盘，不是复权因子。
- 同协议也支持 tushare 官方 `api.tushare.pro`（你的第一个 token，
  `us_daily` 为独立购买项、本账号限 1 次/小时；A 股 `daily` 等积分
  接口 120 分起、5000+ 分高频）。

## 2 新浪财经（sina）——免 token 的美/中行情

**特点**：免 token；美股日线全历史但**有系统性空洞**（2005-01~2007-03
全平台缺失）与单位跳变；A 股有明文复权因子。

```python
import requests, json

HDR = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"}

def sina_us_daily(sym):          # 例: "aapl"
    url = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/"
           f"var t=/US_MinKService.getDailyK?symbol={sym}&___qn=3")
    t = requests.get(url, headers=HDR, timeout=60).text
    return json.loads(t[t.find("([")+1: t.rfind(")")])  # [{d,o,h,l,c,v,a}]

def sina_rt(symbol):             # 实时: "gb_aapl" / "sh600519"
    r = requests.get(f"https://hq.sinajs.cn/list={symbol}",
                     headers=HDR, timeout=20)
    return r.content.decode("gbk")     # 注意 GBK 编码

def sina_cn_qfq(code):           # A 股前复权因子: "sh600519"
    r = requests.get(f"https://finance.sina.com.cn/realstock/company/{code}/qfq.js",
                     headers=HDR, timeout=20)
    return r.text                  # {"total":N,"data":[{"d","f":因子}]}
```

- **坑**：①美股价格**不复权**且有 2005–2007 空洞；②`Referer` 必须带
  （hq.sinajs.cn 否则 403）；③响应是 JSONP/GBK。
- 速率：1–2 req/s 安全，突发并发会返回空响应（指数退避即可）。

## 3 东方财富（eastmoney）——质量最好（原生复权）但易限流

```python
import requests

def em_kline(secid, klt=103, fqt=2, beg="19890101", end="20171231"):
    """secid: 市场.代码  NASDAQ=105 / NYSE=106 / NYSE American=107
       klt: 101日 102周 103月;  fqt: 0不复权 1前复权 2后复权"""
    url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
           f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2=f51,f52,f53,f54,f55,f56,f57,f58"
           f"&klt={klt}&fqt={fqt}&beg={beg}&end={end}")
    d = requests.get(url, headers={"User-Agent": "Mozilla/5.0",
                                   "Referer": "https://quote.eastmoney.com/"},
                     timeout=40).json()
    return [x.split(",") for x in d["data"]["klines"]]

# rows = em_kline("105.AAPL")   # 月线、后复权
```

- **坑**：突发并发会被 IP 级限流数小时（TLS 建立后空响应）——**必须
  串行 + 1.5s 间隔 + 指数退避**；`fqt=2`（后复权）价格不会出现负数，
  长跨度安全。

## 4 stooq——报价页可用，CSV 接口 bot 硬封

网页有 JS PoW 人机验证（SHA-256 前导零），可解；但 `/q/d/l/` CSV 端点
对 bot 硬封（verify 后仍 Access denied）。

```python
import re, hashlib, requests

def stooq_month_close(sym, y, m):
    """抓报价页一个月的最后一个收盘（浏览器 PoW 绕过）"""
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 Chrome/120.0"})
    r = s.get(f"https://stooq.com/q/d/?s={sym}&d1={y}{m:02d}01&d2={y}{m:02d}31")
    if "__verify" in r.text:
        mm = re.search(r'const c="([^"]+)",d=(\d+)', r.text)
        c, dd = mm.group(1), int(mm.group(2)); n = 0
        while not hashlib.sha256(f"{c}{n}".encode()).hexdigest().startswith("0"*dd):
            n += 1
        s.post("https://stooq.com/__verify", data={"c": c, "n": str(n)})
        r = s.get(f"https://stooq.com/q/d/?s={sym}&d1={y}{m:02d}01&d2={y}{m:02d}31")
    rows = re.findall(r'<td nowrap>(\d+) (\w+) (\d+)</td><td>[^<]*</td><td>[^<]*</td><td>[^<]*</td><td>([^<]*)</td>', r.text)
    rows = [(int(d), float(c)) for d, mon, _, c in rows if mon in
            ("Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec")]
    return rows[-1][1] if rows else None
```

## 5 Fama–French 数据库（学术基准数据，直接可下）

```bash
# 48 行业组合（月度，市值加权）
curl -LO "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/48_Industry_Portfolios_CSV.zip"
# 100 Size×BM 组合
curl -LO "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/100_Portfolios_10x10_CSV.zip"
# 三因子（含无风险利率 RF）
curl -LO "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
```

- 免凭证、稳定、CSV 带前言文本（解析时跳过非数字行）；
- 数值为**百分数**（÷100 得小数收益）；缺失值 -99.99/-999。

## 6 优化基准仓库（ClarabelBenchmarks）

```bash
git clone --depth 1 https://github.com/oxfordcontrol/ClarabelBenchmarks
# 子模块（MPC、OPF 数据）:
#   src/problem_sets/mpc/data_source  → goulart-paul/mpcBenchmarking
#   src/problem_sets/opf/pglib-opf    → power-grid-lib/pglib-opf
```

## 7 拆股/反向拆股修正（血泪教训，必须做）

免费源（sina / tushare 代理）给的都是**不复权名义价**，直接用会得到
灾难性假收益（AAPL 2014 拆 7 会显示 −97.9%）。实用做法：

1. **垃圾行清理**：单日"跳水-复位"往返行（|r1|,|r2|>50% 且
   |prev/next−1|<10%）直接删除。
2. **自动识别**：相邻日价比接近干净整数 {1.5,2,3,4,5,7}（正向拆）或
   其倒数 {1/2..1/5}（反向拆，容差 6%），按**文档化因子**回缩历史价。
3. **人工覆盖**：已知的文档拆股（如 AIG 2009-07 1:20 反向、
   AAPL 2000-06 2:1）写覆盖表。
4. **排除名单**：真实危机（2008–09）、分拆上市（ABT→AbbVie 2013、
   BAX→Baxalta 2015、MO→PMI 2008）——价格跳变是真实价值转移，
   不要"修正"。
5. 注意单位跳变（FISV 2010 的尺度永久变化）按拆股同法处理。
参考实现：`/home/yang/potf/paper_bench/gen/sp500_proxy_fill.py`
（`split_correct` + `OVERRIDES` + `EXCLUDE`）。

## 8 各源速查表

| 源 | 凭证 | 复权 | 覆盖 | 限流 | 推荐场景 |
|---|---|---|---|---|---|
| jiaoch.top 代理 | MCP.txt token | ❌（需 §7） | 美股 1989– | 宽松 | **美股日线首选** |
| tushare 官方 | tushare.txt | ❌（同协议） | 同上 | us_daily 1/h | 备用 |
| sina | 无 | ❌ | 美股 1984–（洞） | 1–2/s | A 股/实时/补洞前 |
| eastmoney | 无 | ✅ fqt=1/2 | 1989– | **易触发** | 高质量复权月线 |
| stooq | 无（PoW） | ✅（复权） | 长 | 严格（CSV 封） | 月度补洞 |
| Ken French | 无 | — | 1926– | 无 | 因子/行业/基准 |
| ClarabelBenchmarks | 无 | — | — | — | 优化基准题 |
| Yahoo/investing/macrotrends | — | — | — | **本网络 403** | 不可用 |
