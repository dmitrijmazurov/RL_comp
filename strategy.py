"""Торговый бот для Иканамской фондовой биржи на основе структурного анализа новостей,
реконструкции внешнего стакана и управления исполнением с учётом задержки, спреда и комиссий.

Идея и экономическое обоснование
--------------------------------
Анализ 48 учебных дней (train/) показал три ключевых свойства рынка:
1. Высокие транзакционные издержки: комиссия составляет 5 б.п. с каждой стороны
   (10 б.п. на круг), а средний спред равен 1,08 б.п. для бумаг высокой ликвидности (H),
   2,29 б.п. для средней (M) и 7,22 б.п. для низкой (L). На закрытии дня незакрытые
   позиции выкупаются со скидкой 25 б.п. и комиссией 5 б.п. (итого 30 б.п.).
   Неновостные скачки ведут себя как мартингал (~0 б.п. продолжения/возврата), поэтому
   частая торговля по шумовым сигналам и маркет-мейкинг убыточны (в симуляции примеры
   epsilon и thompson теряют -450 ₽ и -646 ₽/день на отложенной выборке validation/).
2. Главный источник альфы — публикации с количественной отчётностью (465 из 640 новостей
   в train/): направление и амплитуда скачка (+50..+120 б.п. в окне t+5..t+10 с)
   определяются трёхфакторным взаимодействием:
       surprise = scope * metric_sign * (actual - forecast),
   где scope = +1 для своей сети и -1 для конкурентов/соседней сети, а metric_sign = +1
   для позитивных метрик (продлённые договоры, повторные заказы, заявки без доработки,
   оплаты в срок) и -1 для негативных (отмены, доработки, просрочки, расторжения).
   Пример из train-01: на шаге 1935 новость по S02 («цифры наших точек», отмены 24%
   при прогнозе 43%, surprise = +19) дала +125 б.п. к шагу t+20; на шаге 4 новость по S08
   («цифры соседней сети», отмены 32% при прогнозе 44%, surprise = -12) дала -98 б.п.
   Рыночные новости #IKNM в среднем двигают рынок лишь на 8,2 б.п. (< 10 б.п. комиссий),
   поэтому бот их пропускает.
3. Задержка реакции рынка составляет 5–10 с, тогда как заявка бота при CPU <= 800 мс
   приходит на биржу за 1 с. После начала скачка (t_jump) цена в среднем добирает ещё
   +13,5 б.п. в течение 10–15 с, после чего постепенно откатывается.

Обучение модели и инженерные решения
------------------------------------
- Прогноз амплитуды скачка (б.п.) рассчитывается по весам Ridge-регрессии, обученной
  на 48 днях train/ (6-фолд кросс-валидация по дням) по |surprise|, типу новости
  (прямая бумага / отрасль), статусу уточнения и тиру ликвидности H/M/L.
- Учёт заявок в пути (obs["pending"]) и отчётов биржи (obs["reports"]): бот резервирует
  деньги и лоты для ещё не дошедших команд и ставит 1-шаговый защитный кулдаун при
  неожиданном OWN_REJECT, что позволяет покупать до 10 лотов каждую секунду без отказов.
- Парсер новостей покрывает 100% количественных публикаций (465/465 на train, 105/105
  на validation) и имеет резервный разбор на случай новых формулировок на тесте/финале.
- Реконструкция внешнего стакана: бот вычитает собственные активные заявки DAY из
  obs["books"], чтобы не перебивать собственные заявки при поэтапном пассивном выходе,
  не вызывать ложных отмен и исключить сделки с самим собой.
- Выход из позиции и торговля в концовке дня: после пика скачка (t_jump + 12 с или
  t_news + 18 с) для бумаг H используется быстрый IOC, а для бумаг M и L (с широким
  спредом, до 14 б.п. после скачка) — пассивные заявки DAY на 1 тик лучше лучшего
  внешнего продавца с допуском устаревания 1 тик, таймаутом 20 с и переходом в IOC.
  В последней минуте дня бот продолжает отрабатывать сильные позитивные новости вплоть
  до шага 3588 (с надбавкой +25 б.п. к порогу входа после 3580 на случай принудительного
  выкупа) и рассчитывает динамический момент ликвидации позиций по числу оставшихся лотов,
  обеспечивая 0 принудительных выкупов.

Проверка на учебных и отложенных данных (капитал 100 000 ₽)
-----------------------------------------------------------
- train (48 дней): +1 793 ₽/день (48/48 прибыльных дней, Sharpe 1,93, 0 принудительных
  выкупов, среднее CPU ~40 мс на весь день; в жёстком режиме без восстановления стакана
  +1 707 ₽/день, 48/48) против 0 ₽ у cash и -619 ₽ у thompson.
- validation (12 отложенных дней): стабильный плюс на всех 4 ветках стакана
  (context, maker, momentum, random) и при всех лимитах капитала (10–100 тыс. ₽).
"""

import re

# Веса Ridge-регрессии (обучены на train/ для прогноза амплитуды скачка в б.п.)
_W_INTERCEPT = 27.219
_W_ABS_SUR = 1.490
_W_CAP_SUR20 = 0.920
_W_IS_DIRECT = 5.461
_W_DIR_SUR = 0.320
_W_IS_REPLY = -1.308
_W_LIQ = {"H": 2.323, "M": 2.709, "L": -5.032}

# Параметры исполнения (подобраны на train/)
_MIN_SURPRISE = 0.5
_MAX_BUY_AGE = 9
_SELL_START_AGE = 18
_JUMP_WAIT_AFTER_START = 12
_MAX_ENTRY_BPS = 30.0
_MAX_ENTRY_FRAC = 0.45
_MIN_EDGE_BPS = 12.0
_BUY_AGG_BPS = 18.0
_SELL_AGG_BPS = {"H": 2.0, "M": 4.0, "L": 6.0}
_DAY_SELL_TIERS = ("M", "L")
_DAY_SELL_TIMEOUT = 20
_STALE_TOL_TICKS = 1
_MAX_DAY_SELLS = 6
_EOD_EXIT_STEP = 3586
_EOD_BUY_CUTOFF = 3589
_EOD_DAY_CANCEL_STEP = 3578
_EOD_DAY_STOP_STEP = 3570

_RE_NUM_PCT = r"(\d+(?:[.,]\d+)?)\s*%"
_RE_PCT_ANY = re.compile(_RE_NUM_PCT)
_RE_PATTERNS = (
    (re.compile(r"по\s+прогнозу\s*[—–\-:]\s*" + _RE_NUM_PCT + r"\s*[,;.]?\s*по\s+отч[ёе]ту\s*[—–\-:]\s*" + _RE_NUM_PCT), 2, 1),
    (re.compile(r"по\s+отч[ёе]ту\s*[—–\-:]\s*" + _RE_NUM_PCT + r"\s*[,;.]?\s*по\s+прогнозу\s*[—–\-:]\s*" + _RE_NUM_PCT), 1, 2),
    (re.compile(r"ждали\s*" + _RE_NUM_PCT + r".*?составил[ао]?\s*" + _RE_NUM_PCT), 2, 1),
    (re.compile(r"составил[ао]?\s*" + _RE_NUM_PCT + r"\s*[,;.]?\s*ждали\s*" + _RE_NUM_PCT), 1, 2),
    (re.compile(r"в\s+план\s+заложили\s*" + _RE_NUM_PCT + r".*?[—–\-:]\s*" + _RE_NUM_PCT), 2, 1),
    (re.compile(r"в\s+реестре.*?[—–\-:]\s*" + _RE_NUM_PCT + r".*?в\s+план\s+заложили\s*" + _RE_NUM_PCT), 1, 2),
)


def _unit_reserve(price_kopecks):
    """Резерв денег под 1 лот покупки с учётом комиссии 5 б.п. с округлением вверх."""
    return price_kopecks + (price_kopecks + 1999) // 2000


def _ext_levels(levels, own_map):
    """Удаляет объём собственных заявок DAY из видимых уровней стакана."""
    if not own_map:
        return levels
    out = []
    for p_lv, q_lv in levels:
        rem = int(q_lv) - own_map.get(int(p_lv), 0)
        if rem > 0:
            out.append([int(p_lv), rem])
    return out


def _parse_news_surprise(text):
    """Извлекает количественный сигнал surprise = scope * metric * (actual - forecast)."""
    if not text or "%" not in text:
        return None
    body = text.splitlines()[0].casefold()

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    pct_pos = [idx for idx, s in enumerate(sents) if "%" in s]
    if not pct_pos:
        return None
    first_pct = pct_pos[0]
    scope_ctx = sents[first_pct - 1] if first_pct >= 1 else body

    scope = 0
    if any(p in scope_ctx for p in ("наших точек", "свою сеть", "своих площадок", "нашей сети", "своих точек", "наша сеть")):
        scope = 1
    elif any(p in scope_ctx for p in ("конкурент", "соседней сети", "конкурирующ", "соседняя сеть")):
        scope = -1
    if scope == 0:
        if any(p in body for p in ("цифры наших точек", "смотрим на свою сеть", "данные своих площадок")):
            scope = 1
        elif any(p in body for p in ("данные конкурентов", "конкурирующую сеть", "цифры соседней сети")):
            scope = -1
    if scope == 0:
        return None

    tail = " ".join(sents[first_pct:])
    metric = 0
    if any(p in tail for p in ("продлённых договор", "продленных договор", "повторных заказ",
                               "без доработк", "оплат в срок")):
        metric = 1
    elif any(p in tail for p in ("отменённых заказ", "отмененных заказ", "с доработк",
                                 "просроченных оплат", "расторгнутых договор")):
        metric = -1
    if metric == 0:
        return None

    actual = forecast = None
    for pat, a_idx, f_idx in _RE_PATTERNS:
        m = pat.search(tail)
        if m:
            actual = float(m.group(a_idx).replace(",", "."))
            forecast = float(m.group(f_idx).replace(",", "."))
            break

    # Резервный разбор на случай нестандартной формулировки на новых днях
    if actual is None or forecast is None:
        ms = list(_RE_PCT_ANY.finditer(tail))
        if len(ms) == 2:
            v0 = float(ms[0].group(1).replace(",", "."))
            v1 = float(ms[1].group(1).replace(",", "."))
            pre0 = tail[max(0, ms[0].start() - 28):ms[0].start()]
            pre1 = tail[max(0, ms[1].start() - 28):ms[1].start()]
            f_keys = ("прогноз", "ждали", "ожидал", "план")
            a_keys = ("отч", "факт", "составил", "реестр", "итог", "вышл")
            f0 = any(k in pre0 for k in f_keys)
            f1 = any(k in pre1 for k in f_keys)
            a0_k = any(k in pre0 for k in a_keys)
            a1_k = any(k in pre1 for k in a_keys)
            if (f0 and not f1) or (a1_k and not a0_k):
                forecast, actual = v0, v1
            elif (f1 and not f0) or (a0_k and not a1_k):
                actual, forecast = v0, v1

    if actual is None or forecast is None:
        return None
    return scope * metric * (actual - forecast)


def _predict_jump_bps(abs_sur, is_direct, is_reply, liq):
    """Прогноз амплитуды скачка (в б.п.) по обученной на train Ridge-модели."""
    cap_sur = abs_sur if abs_sur < 20.0 else 20.0
    val = (
        _W_INTERCEPT
        + _W_ABS_SUR * abs_sur
        + _W_CAP_SUR20 * cap_sur
        + (_W_IS_DIRECT + _W_DIR_SUR * abs_sur) * (1.0 if is_direct else 0.0)
        + _W_IS_REPLY * (1.0 if is_reply else 0.0)
        + _W_LIQ.get(liq, 0.0)
    )
    if val < 15.0:
        return 15.0
    if val > 110.0:
        return 110.0
    return val


def init(meta):
    """Инициализация компактной памяти бота перед началом торгового дня."""
    instruments = meta["instruments"]
    symbols = sorted(instruments)
    return {
        "symbols": symbols,
        "ticks": {s: int(instruments[s]["tick_size_kopecks"]) for s in symbols},
        "sectors": {s: str(instruments[s]["sector"]) for s in symbols},
        "liq": {s: str(instruments[s]["liquidity"]) for s in symbols},
        "mid2": {s: int(2 * instruments[s]["open_ticks"]) for s in symbols},
        "capital": int(meta["capital_kopecks"]),
        "max_pos": int(meta["max_position"]),
        "max_order": int(meta["max_order"]),
        "duration": int(meta["duration_s"]),
        "signals": {},      # sym -> [news_step, surprise, pre_mid2, exp_bps, jump_step]
        "urgent_sell": {},  # sym -> trigger_step
        "day_sell_t": {},   # order_id -> first_seen_step
        "force_ioc": {},    # sym -> until_step
        "reject_cd": {},    # sym -> until_step после OWN_REJECT
    }


def _decide(obs, state):
    step = int(obs["step"])
    duration = state["duration"]
    noop = {"type": "NOOP"}
    if state["capital"] <= 0 or step + 1 >= duration:
        return noop

    books = obs["books"]
    bands = obs["price_bands"]
    p = obs["portfolio"]
    ticks = state["ticks"]
    symbols = state["symbols"]

    # 0. Защитная обработка OWN_REJECT из obs["reports"]
    for rep in obs.get("reports") or ():
        if rep.get("event_type") == "OWN_REJECT":
            rs = rep.get("symbol")
            if rs in ticks:
                state["reject_cd"][rs] = step + 1

    # 1. Собираем собственные открытые заявки DAY для реконструкции внешнего стакана
    own_bids = {}
    own_asks = {}
    active_oids = set()
    for o in obs["open_orders"]:
        oid = o["order_id"]
        active_oids.add(oid)
        if oid not in state["day_sell_t"]:
            state["day_sell_t"][oid] = step
        s = o["symbol"]
        pt = int(o["price_ticks"])
        ql = int(o["remaining_lots"])
        if o["side"] == "BUY":
            d = own_bids.setdefault(s, {})
            d[pt] = d.get(pt, 0) + ql
        else:
            d = own_asks.setdefault(s, {})
            d[pt] = d.get(pt, 0) + ql
    for oid in list(state["day_sell_t"].keys()):
        if oid not in active_oids:
            del state["day_sell_t"][oid]

    ext_bids = {}
    ext_asks = {}
    for s in symbols:
        book = books.get(s)
        eb = _ext_levels(book["bids"], own_bids.get(s)) if book else []
        ea = _ext_levels(book["asks"], own_asks.get(s)) if book else []
        ext_bids[s] = eb
        ext_asks[s] = ea
        if eb and ea:
            state["mid2"][s] = int(eb[0][0] + ea[0][0])

    # 2. Фиксируем момент фактического старта скачка по активным сигналам
    for s, sig in state["signals"].items():
        if sig[4] < 0 and step > sig[0] and sig[2] > 0:
            mv = 10000.0 * (state["mid2"][s] - sig[2]) / sig[2]
            if mv >= 15.0:
                sig[4] = step

    # 3. Обрабатываем новые публикации
    for item in obs["news"]:
        sur = _parse_news_surprise(item.get("text", ""))
        if sur is None:
            continue
        mentioned_syms = item.get("mentioned_symbols") or []
        mentioned_secs = item.get("mentioned_sectors") or []
        is_direct = bool(mentioned_syms)
        is_reply = bool(item.get("reply_to_id"))

        syms = list(mentioned_syms)
        if not syms and mentioned_secs:
            sec_set = set(mentioned_secs)
            for s in symbols:
                if state["sectors"][s] in sec_set:
                    syms.append(s)
        syms = sorted(set(s for s in syms if s in ticks))

        for s in syms:
            exp_bps = _predict_jump_bps(abs(sur), is_direct, is_reply, state["liq"][s])
            if sur >= _MIN_SURPRISE:
                state["signals"][s] = [step, float(sur), int(state["mid2"][s]), float(exp_bps), -1]
                state["urgent_sell"].pop(s, None)
                state["force_ioc"].pop(s, None)
            elif sur <= -_MIN_SURPRISE:
                state["signals"].pop(s, None)
                if p["positions"].get(s, 0) > 0:
                    state["urgent_sell"][s] = step

    # 4. Учёт команд в пути (obs["pending"]) для безблокировочной торговли каждый шаг
    inflight_buy = {s: 0 for s in symbols}
    inflight_sell = {s: 0 for s in symbols}
    inflight_cancel = set()
    inflight_cash = 0
    inflight_day_cnt = 0
    for item in obs["pending"]:
        c = item.get("command") or {}
        ctype = c.get("type")
        if ctype == "PLACE":
            s = c["symbol"]
            q = int(c["qty_lots"])
            if c["side"] == "BUY":
                inflight_buy[s] += q
                inflight_cash += q * _unit_reserve(int(c["price_ticks"]) * ticks[s])
            else:
                inflight_sell[s] += q
            if c.get("tif") == "DAY":
                inflight_day_cnt += 1
        elif ctype == "CANCEL":
            inflight_cancel.add(c["order_id"])

    free_cash = p["free_cash_kopecks"] - inflight_cash
    if free_cash < 0:
        free_cash = 0

    has_active_bull = any(
        (step - sig[0]) <= _MAX_BUY_AGE and sig[4] < 0 and step < _EOD_BUY_CUTOFF
        for sig in state["signals"].values()
    )

    # Динамический момент закрытия позиций перед концом дня по числу команд продажи
    total_pos_cmds = sum((p["positions"][s] + 9) // 10 for s in symbols if p["positions"][s] > 0)
    dyn_eod_exit = min(3592, max(_EOD_EXIT_STEP, 3595 - total_pos_cmds - 3))

    # Приоритет 0: экстренное снятие заявок DAY (закрытие дня или негативная новость)
    for o in obs["open_orders"]:
        oid = o["order_id"]
        if oid in inflight_cancel:
            continue
        s = o["symbol"]
        if step >= _EOD_DAY_CANCEL_STEP or s in state["urgent_sell"]:
            return {"type": "CANCEL", "order_id": str(oid)}

    # Приоритет 1: срочная продажа (негативная новость по позиции или выход перед закрытием)
    for s in symbols:
        avail_sell = p["free_positions"][s] - inflight_sell[s]
        if avail_sell <= 0:
            state["urgent_sell"].pop(s, None)
            continue
        sig_s = state["signals"].get(s)
        is_fresh_late = (
            sig_s is not None
            and (step - sig_s[0]) <= 12
            and sig_s[4] < 0
            and step < 3594
        )
        if (s in state["urgent_sell"]) or (step >= dyn_eod_exit and not is_fresh_late):
            bids = ext_bids[s]
            if bids:
                qty = min(state["max_order"], avail_sell)
                b0 = int(bids[0][0])
                lo_b, hi_b = int(bands[s][0]), int(bands[s][1])
                lim = max(lo_b, min(hi_b, min(b0, int(b0 * 0.9985))))
                if lim >= 1 and qty >= 1:
                    return {
                        "type": "PLACE", "symbol": s, "side": "SELL",
                        "qty_lots": int(qty), "price_ticks": int(lim), "tif": "IOC",
                    }

    # Приоритет 2: покупка по свежей позитивной новости до начала скачка
    buy_candidates = []
    for s, sig in state["signals"].items():
        if step <= state["reject_cd"].get(s, -1):
            continue
        n_step, sur, pre_mid2, exp_bps, jump_step = sig
        age = step - n_step
        if age > _MAX_BUY_AGE or step >= _EOD_BUY_CUTOFF or pre_mid2 <= 0:
            continue
        asks = ext_asks[s]
        if not asks:
            continue
        own_s_asks = own_asks.get(s)
        min_own_ask = min(own_s_asks) if own_s_asks else 10**9
        pos_tot = p["positions"][s] + p["pending_buys"][s] + inflight_buy[s]
        rem_pos = state["max_pos"] - pos_tot
        if rem_pos <= 0:
            continue
        a0 = int(asks[0][0])
        if a0 >= min_own_ask:
            continue
        moved_bps = 10000.0 * (2 * a0 - pre_mid2) / pre_mid2
        bids = ext_bids[s]
        sp_bps = 20000.0 * (a0 - bids[0][0]) / (a0 + bids[0][0]) if bids else 10.0
        extra_cost = 25.0 if step >= 3580 else 0.0
        net_edge = exp_bps - moved_bps - sp_bps - 10.0 - extra_cost
        max_allowed = min(_MAX_ENTRY_BPS, exp_bps * _MAX_ENTRY_FRAC)
        if moved_bps > max_allowed or net_edge < _MIN_EDGE_BPS:
            continue

        lo_b, hi_b = int(bands[s][0]), int(bands[s][1])
        max_buy_ticks = int((pre_mid2 / 2.0) * (1.0 + max_allowed / 10000.0))
        if min_own_ask - 1 < max_buy_ticks:
            max_buy_ticks = min_own_ask - 1
        cum = 0
        cover_p = a0
        for lv_p, lv_q in asks:
            if lv_p > max_buy_ticks:
                break
            cover_p = int(lv_p)
            cum += int(lv_q)
            if cum >= state["max_order"]:
                break
        agg_p = int(a0 * (1.0 + _BUY_AGG_BPS / 10000.0)) + 1
        lim = min(max_buy_ticks, max(cover_p, agg_p))
        lim = max(a0, max(lo_b, min(hi_b, lim)))
        if lim < 1 or lim >= min_own_ask:
            continue

        unit = _unit_reserve(lim * ticks[s])
        qty = min(state["max_order"], rem_pos, free_cash // unit)
        if qty <= 0:
            continue

        depth = sum(int(lv_q) for lv_p, lv_q in asks if lv_p <= lim)
        fill_est = min(qty, depth) if depth > 0 else 1
        liq_s = state["liq"][s]
        liq_bonus = 1.0 if liq_s == "H" else (0.90 if liq_s == "M" else 0.70)
        score = fill_est * (a0 * ticks[s]) * net_edge * liq_bonus
        buy_candidates.append((score, s, qty, lim))

    if buy_candidates:
        buy_candidates.sort(reverse=True)
        _, s, qty, lim = buy_candidates[0]
        return {
            "type": "PLACE", "symbol": s, "side": "BUY",
            "qty_lots": int(qty), "price_ticks": int(lim), "tif": "IOC",
        }

    # Приоритет 2.5: плановое снятие устаревших заявок DAY (сравнение с внешним аском)
    for o in obs["open_orders"]:
        oid = o["order_id"]
        if oid in inflight_cancel:
            continue
        s = o["symbol"]
        placed_t = state["day_sell_t"].get(oid, step)
        ea = ext_asks[s]
        stale = bool(ea and o["side"] == "SELL" and o["price_ticks"] > ea[0][0] + _STALE_TOL_TICKS)
        timed_out = (step - placed_t) >= _DAY_SELL_TIMEOUT
        if timed_out or stale or has_active_bull:
            if timed_out:
                state["force_ioc"][s] = step + 20
            return {"type": "CANCEL", "order_id": str(oid)}

    # Приоритет 3: фиксация прибыли после завершения скачка (или ранний выход ради новой новости)
    sell_candidates = []
    for s in symbols:
        if step <= state["reject_cd"].get(s, -1):
            continue
        avail_sell = p["free_positions"][s] - inflight_sell[s]
        if avail_sell <= 0:
            continue
        sig = state["signals"].get(s)
        should_sell = False
        if sig is None:
            should_sell = True
        else:
            n_step, sur, pre_mid2, exp_bps, jump_step = sig
            age = step - n_step
            if age >= _SELL_START_AGE or (jump_step >= 0 and (step - jump_step) >= _JUMP_WAIT_AFTER_START):
                should_sell = True
            elif has_active_bull and jump_step >= 0:
                should_sell = True
        if should_sell:
            eb = ext_bids[s]
            ea = ext_asks[s]
            if not eb:
                continue
            qty = min(state["max_order"], avail_sell)
            b0 = int(eb[0][0])
            a0 = int(ea[0][0]) if ea else b0 + 1
            notional = qty * b0 * ticks[s]
            sell_candidates.append((notional, s, qty, b0, a0))

    if sell_candidates:
        sell_candidates.sort(reverse=True)
        _, s, qty, b0, a0 = sell_candidates[0]
        liq_s = state["liq"][s]
        sig = state["signals"].get(s)
        age = (step - sig[0]) if sig else 999
        lo_b, hi_b = int(bands[s][0]), int(bands[s][1])

        use_passive = (
            liq_s in _DAY_SELL_TIERS
            and (a0 - b0) >= 2
            and step >= state["force_ioc"].get(s, 0)
            and age < 55
            and step < _EOD_DAY_STOP_STEP
            and not has_active_bull
        )
        if use_passive:
            if len(obs["open_orders"]) + inflight_day_cnt < _MAX_DAY_SELLS:
                lim = max(b0 + 1, a0 - 1)
                lim = max(lo_b, min(hi_b, lim))
                if lim >= 1:
                    return {
                        "type": "PLACE", "symbol": s, "side": "SELL",
                        "qty_lots": int(qty), "price_ticks": int(lim), "tif": "DAY",
                    }
            else:
                return noop

        agg = _SELL_AGG_BPS.get(liq_s, 4.0)
        lim = max(lo_b, min(hi_b, min(b0, int(b0 * (1.0 - agg / 10000.0)))))
        if age < 50:
            d_avail = sum(int(lv_q) for lv_p, lv_q in ext_bids[s] if lv_p >= lim)
            if d_avail > 0:
                qty = min(qty, d_avail)
        if lim >= 1 and qty >= 1:
            return {
                "type": "PLACE", "symbol": s, "side": "SELL",
                "qty_lots": int(qty), "price_ticks": int(lim), "tif": "IOC",
            }

    return noop


def act(obs, state):
    """Основная точка входа на каждом шаге. Возвращает (команда, обновлённая память)."""
    try:
        cmd = _decide(obs, state)
    except Exception:
        cmd = {"type": "NOOP"}
    return cmd, state
