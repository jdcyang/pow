# 新浪财经数据接口使用经验（2026-12-24 实测整理）

## 0. 结论速览

- **不需要账户 token**。以下接口都是新浪财经网页端的公开后端
  （JSONP/JS 格式），直接 HTTP GET 即可。
- 只需要两个请求头习惯：
  - `User-Agent: Mozilla/5.0`（建议）
  - `Referer: https://finance.sina.com.cn`（**hq.sinajs.cn 实时行情必需**，
    否则 403/空响应）
- 限流：无公开配额。约 1–2 req/s 是安全节奏；突发并发会返回空响应，
  需指数退避。响应为 GBK 编码（实时行情中文名需注意）。

## 1. 美股（本次项目主用）

### 1.1 日线（全历史，**不复权**）
```
https://stock.finance.sina.com.cn/usstock/api/jsonp.php/
  var t=/US_MinKService.getDailyK?symbol=aapl&___qn=3
```
- 返回：JSONP 包裹的数组，`[{"d","o","h","l","c","v","a"}]`，
  覆盖至 1984 年（AAPL），含至今全部交易日。
- **价格不复权**：拆股日会出现整数倍跳空（如 AAPL 2014-06-09
  1拆7：645.57 → 93.70）。需要自行做拆股修正
  （我们实现：相邻收盘价比值近似整数（容差 6%）时按整数比回缩历史价格；
  见 `gen/sp500_sina.py`）。
- 解析：`s[s.find("([")+1 : s.rfind(")")]` 后 `json.loads`。
- 已知数据空洞：**大量股票 2005-01 ~ 2007-02 系统性缺失**
  （AAPL、ABT、ADBE 等）。用 stooq 月度抓取补齐
  （见 `gen/sp500_holefill.py`）。

### 1.2 分钟 K（近两周）
```
.../US_MinKService.getMinK?symbol=aapl&type=5
```
`type` = 分钟周期（1/5/15/30/60）。`getWeeklyK` 不存在（404）。

### 1.3 实时行情
```
https://hq.sinajs.cn/list=gb_aapl        # 必须带 Referer
```
字段：名称(GBK), 现价, 涨跌幅%, 时间, 涨跌, 买, 卖, 最高, 最低,
52周高, 52周低, 成交量, 成交额, 市值, PE, 昨收, …
多股票逗号并列：`list=gb_aapl,gb_msft`。指数：`list=znb_DJI,znb_NASDAQ`。

## 2. A 股

### 2.1 日 K（混淆编码）
```
https://finance.sina.com.cn/realstock/company/sh600519/hisdata/klc_kl.js
```
返回 `var KLC_KL_sh600519="..."`（自定义混淆串），解码参考 akshare
的实现（`stock_zh_a_daily` 的 decode 函数）。

### 2.2 复权因子（**前复权/后复权**，JSON 明文）
```
https://finance.sina.com.cn/realstock/company/sh600519/qfq.js   # 前复权因子
https://finance.sina.com.cn/realstock/company/sh600519/hfq.js   # 后复权因子
```
返回 `{"total":N,"data":[{"d":日期, "f":因子}, ...]}`。
用原始价 × 因子即可得到复权价——A 股复权问题自行解决，干净可靠。

### 2.3 实时行情
```
https://hq.sinajs.cn/list=sh600519        # 必须带 Referer
```

## 3. 港股

- 实时：`https://hq.sinajs.cn/list=hk00700`（带 Referer）。
- 日 K：本文测试的 realstock 路径 404，未找到公开明文端点，
  建议用 eastmoney/tushare 替代。

## 4. 其他频道（未逐一实测，属同族）

| 频道 | 端点形式 | 状态 |
|---|---|---|
| 指数日 K | realstock/company/s_sh000001/hisdata/klc_kl.js | 未验证 |
| 外汇 | hq.sinajs.cn/list=fx_susdcny（实时） | 未验证 |
| 期货 | hq.sinajs.cn/list=hf_GC（COMEX 金） | 未验证 |
| 基金 | fund.eastmoney/finance.sina 系列 | 未验证 |
| F10 基本面 | f10.eastmoney / sina f10 系列 | 未验证 |

## 5. 与其他源对比（本机实测）

| 源 | token | 复权 | 覆盖 | 限流 | 备注 |
|---|---|---|---|---|---|
| **sina** | 不需要 | ❌（美股） | 1984–，有 05–07 洞 | 宽松（1–2 req/s OK） | 美股日线唯一全免费大批量渠道 |
| eastmoney | 不需要 | ✅ 前/后复权 | 1989–，无洞 | 易触发（突发→空响应数小时） | 质量最好，需串行慢速 |
| stooq | 不需要（报价页 PoW） | ✅ | 长 | 严格（CSV 端点 bot 硬封） | 网页 PoW 可解 |
| tushare | 需要 | ✅ | 长 | 账号分级（本账号 1 次/小时） | 高积分才可用 |
| Yahoo | — | — | — | 403（IP 级） | 本网络不可用 |

## 6. 本项目产物中的 sina 相关代码

- `gen/sp500_sina.py` — 503 只成分股日线下载 + 拆股修正 + 月度收益矩阵
- `gen/sp500_holefill.py` — stooq 月度抓取补齐 sina 的 2005–2007 空洞
- `gen/sp500_download.py` — eastmoney 后复权月线（备用，断点续传）
- `gen/stooq_dl.py` — stooq JS PoW 绕过（备用）
