"""Request-scoped speculation detail from Basalt's XSLOT and DONE frames."""

from __future__ import annotations

from serve.engine.console import parse_xslot


# ConsoleStats::SlotTally::kPositions. Native does not report per-method counts.
_MAX_POSITIONS = 16


class DraftPositions:
    """Pair slot 0's owned XSLOT snapshot with this request's final DONE."""

    def __init__(self):
        self.started = False
        self.snapshot = None

    def feed(self, line: str) -> None:
        parsed = parse_xslot(line)
        if parsed is None or parsed[0] != 0:
            return
        row = parsed[1]
        windows, tokens, histogram = row["windows"], row["tokens"], row["accept"]
        if windows == tokens == 0 and not histogram:
            # Native emits this marker at request start. Never attach counts
            # from a previously emitted frame to the next request.
            self.started = True
            self.snapshot = None
            return
        if not self.started or windows <= 0 or tokens < 0 or len(histogram) > _MAX_POSITIONS:
            return
        if any(len(counts) != 2 or not 0 <= counts[0] <= counts[1] <= windows or counts[1] == 0 for counts in histogram):
            return
        if any(a_prev < a or o_prev < o for (a_prev, o_prev), (a, o) in zip(histogram, histogram[1:])):
            return
        if self.snapshot is not None and (windows < self.snapshot["windows"] or tokens < self.snapshot["tokens"]):
            return
        self.snapshot = row

    def update(self, timings: dict) -> None:
        """Add measured aggregate/window details, and positions only if the final frame matches."""
        offered = timings.get("draft_n")
        accepted = timings.get("draft_n_accepted")
        if type(offered) is not int or type(accepted) is not int or offered <= 0 or not 0 <= accepted <= offered:
            return
        timings["draft_n_rejected"] = offered - accepted
        timings["draft_metric_scope"] = "aggregate"
        windows = timings.get("draft_verif_steps")
        if type(windows) is not int or windows <= 0:
            return
        # DONE counts *all* decode windows, including windows that did not draft.
        timings.update(draft_decode_windows=windows, draft_proposed_per_window=offered / windows,
                       draft_accepted_per_window=accepted / windows)
        snap = self.snapshot
        if not snap or snap["windows"] != windows or snap["tokens"] != timings.get("predicted_n"):
            return
        histogram = snap["accept"]
        seen_a = sum(pair[0] for pair in histogram)
        seen_o = sum(pair[1] for pair in histogram)
        cap = len(histogram) == _MAX_POSITIONS
        if (not histogram or seen_a > accepted or seen_o > offered or accepted - seen_a > offered - seen_o
                or (not cap and (seen_a, seen_o) != (accepted, offered))):
            return
        timings["draft_position_counts"] = [{"accepted": a, "offered": o} for a, o in histogram]
        timings["draft_acc_per_pos"] = [a / o for a, o in histogram]
        if seen_o < offered:
            timings["draft_positions_truncated"] = True
