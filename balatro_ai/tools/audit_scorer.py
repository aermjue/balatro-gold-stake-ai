"""Offline scorer.py auditor comparing predicted exp score against actual live trace chip deltas."""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import re
import time
from collections import Counter
from typing import List, Optional, Tuple

_RNG_JOKERS = {"j_misprint", "j_bloodstone", "j_space", "j_8_ball", "j_loyalty_card"}

_SCORE_CHECK_RE = re.compile(
    r"^\[A(\d+) R(\d+) ([^\]]+)\]\s+SCORE_CHECK\s+hand=(.+?)\s+det=(\d+)\s+min=(-?\d+)\s+exp=(-?\d+)\s+max=(-?\d+)\s+actual=(-?\d+)\s*$"
)
_PLAY_RE = re.compile(
    r"\[A(\d+) R(\d+) ([^\]]+)\] H=(\d+) D=(\d+) chips=(\d+)/(\d+) -> play cards=(\[[^\]]*\]) \(([^)]+)\)"
)
_FN_TS_RE = re.compile(r"(\d{8})_(\d{6})")


def _parse_since_cutoff(since: Optional[str]) -> Optional[Tuple[float, bool]]:
    """Parse --since value into (cutoff_epoch_seconds, is_relative_duration)."""
    if not since:
        return None
    s = since.strip()
    if not s:
        return None
    m_rel = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([hdHD])", s)
    if m_rel:
        val = float(m_rel.group(1))
        unit = m_rel.group(2).lower()
        secs = val * (3600.0 if unit == "h" else 86400.0)
        return time.time() - secs, True
    m_date = re.fullmatch(r"(\d{4})-?(\d{2})-?(\d{2})(?:[T_ ](\d{2}):?(\d{2}):?(\d{2}))?", s)
    if m_date:
        y, mo, d = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
        hh = int(m_date.group(4) or 0)
        mm = int(m_date.group(5) or 0)
        ss = int(m_date.group(6) or 0)
        dt = datetime.datetime(y, mo, d, hh, mm, ss)
        return dt.timestamp(), False
    raise ValueError(f"Invalid --since value {since!r}: expected YYYYMMDD or <N>h/<N>d")


def _file_matches_since(path: str, cutoff_ts: float, is_relative: bool) -> bool:
    if not is_relative:
        m_fn = _FN_TS_RE.search(os.path.basename(path))
        if m_fn:
            dt = datetime.datetime.strptime(f"{m_fn.group(1)}_{m_fn.group(2)}", "%Y%m%d_%H%M%S")
            return dt.timestamp() >= cutoff_ts
    try:
        return os.path.getmtime(path) >= cutoff_ts
    except OSError:
        return False


def _update_owned_and_lucky(ln: str, cur_owned: List[str], has_lucky: bool) -> Tuple[List[str], bool]:
    om = re.search(r"Owned=(\[[^\]]*\])", ln)
    if om:
        cur_owned = re.findall(r"'(j_\w+)", om.group(1))
    pk = re.search(r"PACK\] cards=(\[[^\]]*\]) -> pack_select \([^)]*\bidx=(\d+)", ln)
    if pk:
        pack_keys = re.findall(r"\('([^']+)'", pk.group(1))
        p_idx = int(pk.group(2))
        if 1 <= p_idx <= len(pack_keys):
            picked = pack_keys[p_idx - 1]
            if picked.startswith("j_"):
                cur_owned.append(picked)
            if "c_magician" in picked or "m_lucky" in picked:
                has_lucky = True
    if "USE_CONS" in ln and ("The Magician" in ln or "c_magician" in ln):
        has_lucky = True
    if "buy_and_use" in ln and ("The Magician" in ln or "c_magician" in ln):
        has_lucky = True
    return cur_owned, has_lucky


def audit_traces(
    trace_dir: str = "balatro_ai/logs/traces",
    threshold: float = 0.01,
    since: Optional[str] = None,
) -> Tuple[int, List[tuple]]:
    traces = sorted(glob.glob(os.path.join(trace_dir, "*.log")))
    parsed_since = _parse_since_cutoff(since)
    if parsed_since is not None:
        cutoff_ts, is_relative = parsed_since
        traces = [tp for tp in traces if _file_matches_since(tp, cutoff_ts, is_relative)]

    mismatches: List[tuple] = []
    total_checked = 0

    for tp in traces:
        try:
            txt = open(tp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = txt.splitlines()
        cur_owned: List[str] = []
        has_lucky = False
        has_score_check = any(" SCORE_CHECK " in ln for ln in lines)

        if has_score_check:
            last_cards_s = ""
            last_reason = ""
            for ln in lines:
                cur_owned, has_lucky = _update_owned_and_lucky(ln, cur_owned, has_lucky)
                pm = _PLAY_RE.match(ln)
                if pm:
                    last_cards_s = pm.group(8)
                    last_reason = pm.group(9)
                    continue
                sm = _SCORE_CHECK_RE.match(ln)
                if not sm:
                    continue
                ante, rnd, blind = int(sm.group(1)), int(sm.group(2)), sm.group(3).strip()
                hand_name = sm.group(4).strip()
                det = int(sm.group(5))
                min_p = int(sm.group(6))
                exp_p = int(sm.group(7))
                max_p = int(sm.group(8))
                actual = int(sm.group(9))
                if det != 1:
                    last_cards_s = ""
                    last_reason = ""
                    continue
                total_checked += 1
                if abs(actual - min_p) > max(2, min_p * threshold):
                    ratio = actual / max(1, min_p)
                    cards_s = last_cards_s or f"[{hand_name}]"
                    reason = last_reason or f"SCORE_CHECK hand={hand_name} min={min_p} exp={exp_p} max={max_p}"
                    mismatches.append((os.path.basename(tp), f"A{ante} R{rnd} {blind}", min_p, actual, ratio, list(cur_owned), cards_s, reason))
                last_cards_s = ""
                last_reason = ""
            continue

        for i, ln in enumerate(lines):
            cur_owned, has_lucky = _update_owned_and_lucky(ln, cur_owned, has_lucky)
            pm = _PLAY_RE.match(ln)
            if not pm:
                continue
            ante, rnd, blind = int(pm.group(1)), int(pm.group(2)), pm.group(3).strip()
            c_before, tgt = int(pm.group(6)), int(pm.group(7))
            cards_s, reason = pm.group(8), pm.group(9)
            em = re.search(r"exp=(\d+)/(\d+)", reason)
            if not em:
                continue
            pred = int(em.group(1))
            actual_after = None
            for j in range(i + 1, min(len(lines), i + 4)):
                nm = re.match(rf"\[A{ante} R{rnd} {re.escape(blind)}\] H=\d+ D=\d+ chips=(\d+)/{tgt}", lines[j])
                if nm:
                    actual_after = int(nm.group(1))
                    break
                if "USE_CONS" in lines[j]:
                    continue
                break
            if actual_after is None:
                continue
            if has_lucky or any(k in _RNG_JOKERS for k in cur_owned):
                continue
            actual = actual_after - c_before
            total_checked += 1
            if abs(actual - pred) > max(2, pred * threshold):
                ratio = actual / max(1, pred)
                mismatches.append((os.path.basename(tp), f"A{ante} R{rnd} {blind}", pred, actual, ratio, list(cur_owned), cards_s, reason))
    return total_checked, mismatches


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit deterministic scorer.py predictions against live trace logs.")
    ap.add_argument("--dir", default="balatro_ai/logs/traces", help="Directory containing trace .log files")
    ap.add_argument("--threshold", type=float, default=0.01, help="Relative mismatch threshold (default 0.01)")
    ap.add_argument("--since", default=None, help="Filter trace files by YYYYMMDD or relative duration (e.g. 24h, 7d)")
    ap.add_argument("--limit", type=int, default=20, help="Max recent mismatches to print")
    args = ap.parse_args()

    total_checked, mismatches = audit_traces(args.dir, args.threshold, since=args.since)
    exact = total_checked - len(mismatches)
    acc = (100.0 * exact / total_checked) if total_checked else 100.0
    print(f"Checked deterministic plays: {total_checked} | Match (<={args.threshold*100:.1f}%): {exact} ({acc:.2f}%) | Mismatches: {len(mismatches)}")

    by_blind = Counter(" ".join(m[1].split()[2:]) for m in mismatches)
    by_joker = Counter()
    for m in mismatches:
        for jk in set(m[5]):
            by_joker[jk] += 1
    if mismatches:
        print("By Blind:", by_blind.most_common(12))
        print("By Joker:", by_joker.most_common(12))
        print(f"\nRecent {min(args.limit, len(mismatches))} mismatches:")
        for m in mismatches[-args.limit:]:
            print(f"  {m[0]} | {m[1]} | pred={m[2]} actual={m[3]} ({m[4]:.3f}x) | jokers={m[5]} | {m[6]}")


if __name__ == "__main__":
    main()
