import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from app.conversation import respond


class FollowUpTests(unittest.TestCase):
    def test_order_number_and_retry_keep_original_intent(self):
        matcher = Mock()
        matcher.predict.return_value = ("track_order", "Track an order", 0.94)
        session_id = str(uuid4())
        respond(session_id, "Track my order", matcher)
        with patch("app.conversation.lookup_order", return_value=None) as lookup:
            for answer in ("one moment", "ORD-9999"):
                _, intent, confidence = respond(session_id, answer, matcher)
                self.assertEqual((intent, confidence), ("track_order", 0.94))
            lookup.assert_called_once_with("ORD-9999")
        matcher.predict.assert_called_once_with("Track my order")

    def test_corrected_order_number_keeps_intent_until_success(self):
        matcher = Mock()
        matcher.predict.side_effect = [("track_order", "Track", .93), ("greet", "Hello", .91)]
        sid = str(uuid4())
        order = dict(order_id="ORD-1003", product="Pen", status="Shipped", order_date="2026-01-10")
        with patch("app.conversation.lookup_order", side_effect=[None, order]):
            respond(sid, "Track ORD-9999", matcher)
            reply, intent, score = respond(sid, "1003", matcher)
        self.assertIn("Shipped", reply)
        self.assertEqual((intent, score), ("track_order", .93))
        self.assertEqual(respond(sid, "Hi", matcher)[0], "Hello")

    def test_email_retry_is_separate_from_other_sessions(self):
        matcher = Mock()
        matcher.predict.side_effect = [("recover_password", "Help", .94), ("greet", "Hi", .92)]
        sid = str(uuid4())
        respond(sid, "Forgot my password", matcher)
        with patch("app.conversation.lookup_account", side_effect=[None, {"name":"Demo"}]) as lookup:
            respond(sid, "wrong@example.test", matcher)
            self.assertEqual(respond(str(uuid4()), "Hello", matcher)[0], "Hi")
            reply, intent, score = respond(sid, "RIGHT@example.test", matcher)
            lookup.assert_called_with("right@example.test")
        self.assertEqual((intent, score), ("recover_password", .94))
        self.assertNotIn("has been sent", reply)

    def test_start_over_clears_a_pending_follow_up(self):
        matcher = Mock()
        matcher.predict.side_effect = [("track_refund", "Refund", .94), ("greet", "Hi", .9)]
        sid = str(uuid4())
        respond(sid, "Refund status", matcher)
        respond(sid, "Start over", matcher)
        self.assertEqual(respond(sid, "Hi", matcher)[0], "Hi")

    def test_cancellation_requires_support_and_does_not_change_the_order(self):
        matcher = Mock()
        matcher.predict.return_value = ("cancel_order", "Cancel", .9)
        order = {"product": "Pen", "status": "Processing"}
        with patch("app.conversation.lookup_order", return_value=order):
            reply, _, _ = respond(str(uuid4()), "Cancel ORD-1003", matcher)
        self.assertIn("contact our support team", reply)
        self.assertNotIn("CONFIRM", reply)
        self.assertEqual(order["status"], "Processing")
