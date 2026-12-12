"""状态机穷举测试：6×6 全部 (当前, 目标) 组合逐一判定。"""

import unittest

from kbta.tickets.state_machine import (
    OPEN_STATUSES,
    TRANSITIONS,
    TicketStatus as S,
    check_transition,
    parse_status,
)

# 期望的合法流转（与 docs/architecture.md 第 5 节一致）
EXPECTED_ALLOWED = {
    (S.NEW, S.IN_PROGRESS), (S.NEW, S.ESCALATED),
    (S.IN_PROGRESS, S.PENDING_INFO), (S.IN_PROGRESS, S.RESOLVED), (S.IN_PROGRESS, S.ESCALATED),
    (S.PENDING_INFO, S.IN_PROGRESS), (S.PENDING_INFO, S.RESOLVED), (S.PENDING_INFO, S.ESCALATED),
    (S.RESOLVED, S.CLOSED), (S.RESOLVED, S.IN_PROGRESS), (S.RESOLVED, S.ESCALATED),
    (S.ESCALATED, S.IN_PROGRESS), (S.ESCALATED, S.RESOLVED),
}


class StateMachineTest(unittest.TestCase):
    def test_every_pair(self):
        for current in S:
            for target in S:
                with self.subTest(current=current, target=target):
                    result = check_transition(current, target)
                    self.assertEqual(result.allowed, (current, target) in EXPECTED_ALLOWED)
                    self.assertTrue(result.reason)

    def test_main_line_is_legal(self):
        line = [S.NEW, S.IN_PROGRESS, S.PENDING_INFO, S.RESOLVED, S.CLOSED]
        # 主线中「待补充」后经「处理中」或直接「已解决」
        for a, b in zip(line, line[1:]):
            self.assertTrue(check_transition(a, b).allowed, (a, b))

    def test_any_open_status_can_escalate(self):
        for status in OPEN_STATUSES - {S.ESCALATED}:
            self.assertTrue(check_transition(status, S.ESCALATED).allowed, status)

    def test_closed_is_terminal(self):
        self.assertEqual(TRANSITIONS[S.CLOSED], frozenset())
        reason = check_transition(S.CLOSED, S.IN_PROGRESS).reason
        self.assertIn("终态", reason)

    def test_rejection_reason_lists_allowed_targets(self):
        reason = check_transition(S.NEW, S.RESOLVED).reason
        self.assertIn("新建", reason)
        self.assertIn("已解决", reason)
        self.assertIn("处理中、已升级", reason)

    def test_parse_status(self):
        self.assertIs(parse_status("in_progress"), S.IN_PROGRESS)
        self.assertIs(parse_status(" 待补充 "), S.PENDING_INFO)
        with self.assertRaises(ValueError):
            parse_status("done")


if __name__ == "__main__":
    unittest.main()
