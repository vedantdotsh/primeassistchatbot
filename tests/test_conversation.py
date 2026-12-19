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
